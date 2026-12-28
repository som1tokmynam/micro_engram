"""NemoChonk (Mistral 5 preview) in plain PyTorch, for LoRA training on a frozen base.

Written from the two serving implementations (vLLM fork Mistral5-NemoChonk-Preview,
vllm/models/mistral/mistral_large5/nvidia/; llama.cpp src/models/nemochonk.cpp). One row is a
packed sequence of documents: `tokens` [T] and `pos` [T] (position inside its document,
0 = document start). Nothing crosses a document boundary: the GDP conv and state restart, the
attention mask and the indexer stay inside the document. The attention layers use no RoPE
(position only enters through the GDP mixers), so `pos` is only used to find documents.

Wide residual: the hidden state is 3 streams [T, 3, D]. Every branch reads
`norm(sum_k sigmoid(read_logit_k) X_k)` and writes
`X_k <- (1 - max_forget * sigmoid(-retention_logit_k)) X_k + 2 sigmoid(write_logit_k) U`.

Blocks (see config.py): a mixer (GDP or sparse MQA), then optionally a dense MLP or the latent
"shortcut" MoE. The MoE's routed branch reads the streams BEFORE the mixer writes (its own
read + norm), the shared expert reads after, like any FFN.

Every base weight is frozen. Trunk linears are `Linear` (bf16, LoRA-capable); routed experts are
packed MXFP4 (quant.py), never unpacked as a whole.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import BlockSpec, NemoChonkConfig
from .gdp import causal_conv_silu, doc_starts_from_positions, gdp
from .quant import mxfp4_linear


def _frozen(*shape, dtype=torch.bfloat16):
    return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)


class Linear(nn.Module):
    """Frozen bias-free linear with an optional LoRA adapter (A, B in fp32)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight = _frozen(out_features, in_features)
        self.lora_A = self.lora_B = None
        self.lora_scale = 0.0
        self.lora_dropout = 0.0

    def add_lora(self, r: int, alpha: float, dropout: float = 0.0, rslora: bool = False):
        dev = self.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # rsLoRA (PEFT use_rslora): alpha / sqrt(r), so the update's size does not shrink with r
        self.lora_scale, self.lora_dropout = (alpha / math.sqrt(r) if rslora else alpha / r), dropout

    def forward(self, x):
        y = F.linear(x, self.weight)
        if self.lora_A is not None:
            h = F.dropout(x, self.lora_dropout, self.training) if self.lora_dropout else x
            y = y + F.linear(F.linear(h, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.lora_scale
        return y

    def merged_weight(self) -> torch.Tensor:
        w = self.weight.float()
        if self.lora_A is not None:
            w = w + (self.lora_B.float() @ self.lora_A.float()) * self.lora_scale
        return w.to(self.weight.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight, self.eps = _frozen(dim), eps

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(x.dtype)


class LayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight, self.bias, self.eps = _frozen(dim), _frozen(dim), eps

    def forward(self, x):
        return F.layer_norm(x.float(), (x.shape[-1],), self.weight.float(), self.bias.float(), self.eps).to(x.dtype)


class WideRead(nn.Module):
    def __init__(self, n_streams: int):
        super().__init__()
        self.read_logit = _frozen(n_streams, dtype=torch.float32)

    def read(self, streams):  # [T, S, D] -> [T, D], mixed in fp32, rounded like vLLM's kernel
        return torch.einsum("s,tsd->td", torch.sigmoid(self.read_logit.float()), streams.float()).to(streams.dtype)


class WideConnection(WideRead):
    def __init__(self, n_streams: int, max_forget: float):
        super().__init__(n_streams)
        self.write_logit = _frozen(n_streams, dtype=torch.float32)
        self.retention_logit = _frozen(n_streams, dtype=torch.float32)
        self.max_forget = max_forget

    def write(self, streams, update):
        keep = 1 - self.max_forget * torch.sigmoid(-self.retention_logit.float())
        write = 2 * torch.sigmoid(self.write_logit.float())
        out = streams.float() * keep[:, None] + update.float().unsqueeze(1) * write[:, None]
        return out.to(streams.dtype)


def clamped_relu2(x, clamp: float):
    """relu(c * tanh(x / c))^2, tanh in fp32 and rounded to x's dtype first (vLLM's rounding point).
    bf16 on CUDA: one fused Triton kernel each way (kernels.py, same rounding points)."""
    from .kernels import clamped_relu2_fused, fused_available
    if fused_available(x):
        return clamped_relu2_fused(x, clamp)
    return clamped_relu2_eager(x, clamp)


def clamped_relu2_eager(x, clamp: float):
    c = (clamp * torch.tanh(x.float() / clamp)).to(x.dtype)
    return torch.relu(c).square()


class DenseFFN(nn.Module):
    def __init__(self, dim: int, hidden: int, clamp: float):
        super().__init__()
        self.w1, self.w2, self.clamp = Linear(dim, hidden), Linear(hidden, dim), clamp

    def forward(self, x):
        return self.w2(clamped_relu2(self.w1(x), self.clamp))


class GDPMixer(nn.Module):
    """Gated DeltaProduct mixer. Weight layouts are the checkpoint's: wk/k_conv1d rows are
    (head, update, k_dim), wv/v_conv1d rows (head, update, v_dim), w_beta rows (head, update)."""

    def __init__(self, cfg: NemoChonkConfig):
        super().__init__()
        H, K, V, R, D = cfg.gdp_heads, cfg.gdp_qk_dim, cfg.gdp_v_dim, cfg.gdp_householder, cfg.dim
        self.H, self.K, self.V, self.R = H, K, V, R
        self.wq, self.wk, self.wv = Linear(D, H * K), Linear(D, H * R * K), Linear(D, H * R * V)
        self.wo_gate, self.w_decay, self.w_beta = Linear(D, H * V), Linear(D, H), Linear(D, H * R)
        self.wo = Linear(H * V, D)
        self.q_conv1d = _frozen(H * K, cfg.gdp_conv)
        self.k_conv1d = _frozen(H * R * K, cfg.gdp_conv)
        self.v_conv1d = _frozen(H * R * V, cfg.gdp_conv)
        self.A_log = _frozen(H, dtype=torch.float32)
        self.dt_bias = _frozen(H, dtype=torch.float32)
        self.o_norm = _frozen(H * V)
        self.eps, self.lower_bound = cfg.norm_eps, cfg.gdp_decay_lower_bound
        self.impl = "auto"

    def forward(self, x, pos, cu_seqlens):
        T, H, K, V, R = x.shape[0], self.H, self.K, self.V, self.R
        q = causal_conv_silu(self.wq(x), self.q_conv1d, pos).view(T, H, K)
        k = causal_conv_silu(self.wk(x), self.k_conv1d, pos).view(T, H, R, K)
        v = causal_conv_silu(self.wv(x), self.v_conv1d, pos).view(T, H, R, V)
        g = -self.A_log.float().exp() * F.softplus(self.w_decay(x).float() + self.dt_bias.float())
        if self.lower_bound is not None:
            g = g.clamp_min(self.lower_bound)
        beta = torch.sigmoid(self.w_beta(x).float()).view(T, H, R)
        o = gdp(q, k, v, g, beta, cu_seqlens, self.impl).to(x.dtype)  # [T, H, V]
        # RMSNormGated(norm_before_gate=False, group = one head): norm(o * silu(gate)) * w
        y = o.float() * F.silu(self.wo_gate(x).float()).view(T, H, V)
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        y = (y.reshape(T, H * V) * self.o_norm.float()).to(x.dtype)
        return self.wo(y)


class Indexer(nn.Module):
    """DSA lightning indexer (frozen, no gradient): score(t, s) = sum_h w_th relu(q_th . k_s),
    w = weights_proj(x) / sqrt(head_dim * heads)."""

    def __init__(self, cfg: NemoChonkConfig):
        super().__init__()
        D, Hi, Di = cfg.dim, cfg.index_n_heads, cfg.index_head_dim
        self.Hi, self.Di = Hi, Di
        self.q_input_norm = LayerNorm(D, cfg.index_norm_eps)
        self.wq_b, self.wk, self.weights_proj = Linear(D, Hi * Di), Linear(D, Di), Linear(D, Hi)
        self.k_norm = LayerNorm(Di, cfg.index_norm_eps)

    @torch.no_grad()
    def select(self, x, allowed, top_k: int, chunk: int = 1024):
        """Boolean [T, T]: the top_k highest-scoring allowed keys of every query."""
        T = x.shape[0]
        q = self.wq_b(self.q_input_norm(x)).view(T, self.Hi, self.Di).float()
        k = self.k_norm(self.wk(x)).float()
        w = self.weights_proj(x).float() * (self.Di * self.Hi) ** -0.5
        keep = torch.zeros(T, T, dtype=torch.bool, device=x.device)
        for a in range(0, T, chunk):
            b = min(a + chunk, T)
            s = torch.einsum("thd,sd->ths", q[a:b], k).relu_()
            s = torch.einsum("ths,th->ts", s, w[a:b])
            s.masked_fill_(~allowed[a:b], float("-inf"))
            # stable: on equal scores (all heads' ReLU = 0 gives exact ties) the earlier key
            # wins, so a document selects the same keys alone or packed with others
            idx = s.sort(dim=-1, descending=True, stable=True).indices[:, :top_k]
            keep[a:b].scatter_(1, idx, True)
        return keep & allowed


class SparseMQA(nn.Module):
    def __init__(self, cfg: NemoChonkConfig):
        super().__init__()
        D, Hq, hd = cfg.dim, cfg.n_heads, cfg.head_dim
        self.Hq, self.hd, self.top_k = Hq, hd, cfg.index_topk
        self.wq, self.wk, self.wv, self.wo = Linear(D, Hq * hd), Linear(D, hd), Linear(D, hd), Linear(Hq * hd, D)
        self.indexer = Indexer(cfg)

    def forward(self, x, pos, doc):
        T = x.shape[0]
        q = self.wq(x).view(T, self.Hq, self.hd).transpose(0, 1)[None]   # [1, Hq, T, hd]
        k = self.wk(x).view(1, 1, T, self.hd)
        v = self.wv(x).view(1, 1, T, self.hd)
        single_doc = bool((doc == 0).all())
        if single_doc and T <= self.top_k:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            idx = torch.arange(T, device=x.device)
            allowed = (doc[:, None] == doc[None, :]) & (idx[None, :] <= idx[:, None])
            if int(pos.max()) + 1 > self.top_k:  # some query sees more than top_k keys
                allowed = self.indexer.select(x, allowed, self.top_k)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, enable_gqa=True)
        return self.wo(o[0].transpose(0, 1).reshape(T, self.Hq * self.hd))


EXPERT_LORA = ("lora_A1", "lora_B1", "lora_A2", "lora_B2")


def lora_delta(x, A, B, scale):
    """(x A^T) B^T * scale, A/B cast to x's dtype; 2-D (one expert) or batched [G, ...] (a tile group).
    The same order as Linear.forward's LoRA term."""
    return torch.matmul(torch.matmul(x, A.to(x.dtype).transpose(-1, -2)), B.to(x.dtype).transpose(-1, -2)) * scale


class RoutedExperts(nn.Module):
    """512 frozen MXFP4 experts in the latent space (768 -> 4096 -> 768, clamped ReLU^2), optionally with
    one LoRA per expert on w1 and w2 (lora_A1 [E, r, L], lora_B1 [E, H, r], lora_A2 [E, r, H],
    lora_B2 [E, L, r], fp32)."""

    def __init__(self, cfg: NemoChonkConfig):
        super().__init__()
        E, L, Hx = cfg.n_experts, cfg.latent_dim, cfg.expert_hidden
        self.w1_packed = _frozen(E, Hx, L // 2, dtype=torch.uint8)
        self.w1_scale = _frozen(E, Hx, L // 32, dtype=torch.uint8)
        self.w2_packed = _frozen(E, L, Hx // 2, dtype=torch.uint8)
        self.w2_scale = _frozen(E, L, Hx // 32, dtype=torch.uint8)
        self.clamp = cfg.clamp
        self.ep = None  # experts.EPContext when sharded for training: this module then holds only its experts
        self.lora_A1 = self.lora_B1 = self.lora_A2 = self.lora_B2 = None
        self.lora_scale = 0.0
        self.lora_r = 0
        self.merge_aware = False  # the packed weights already hold MXFP4(W + LoRA) (ShardedNemoChonk.enable_merge_aware)

    def add_lora(self, r: int, alpha: float, rslora: bool = False):
        E, Hx, L2 = self.w1_packed.shape
        L = L2 * 2
        dev = self.w1_packed.device
        self.lora_r = r
        self.lora_scale = alpha / math.sqrt(r) if rslora else alpha / r
        self.lora_A1 = nn.Parameter(torch.empty(E, r, L, device=dev))
        self.lora_B1 = nn.Parameter(torch.zeros(E, Hx, r, device=dev))
        self.lora_A2 = nn.Parameter(torch.empty(E, r, Hx, device=dev))
        self.lora_B2 = nn.Parameter(torch.zeros(E, L, r, device=dev))
        if dev.type != "meta":
            with torch.no_grad():  # kaiming_uniform_(a=sqrt(5)) per expert: bound 1 / sqrt(fan_in)
                self.lora_A1.uniform_(-L ** -0.5, L ** -0.5)
                self.lora_A2.uniform_(-Hx ** -0.5, Hx ** -0.5)

    def has_lora(self):
        return self.lora_A1 is not None

    def lora_tensors(self):
        return (self.lora_A1, self.lora_B1, self.lora_A2, self.lora_B2, self.lora_scale,
                self.merge_aware) if self.has_lora() else None

    def forward(self, x, ids, weights):
        """x [T, L], ids [T, k], weights [T, k] fp32 -> [T, L]."""
        if self.ep is not None:
            from .experts import routed_experts_ep
            return routed_experts_ep(self, x, ids, weights)
        lora = self.has_lora() and not self.merge_aware
        T, k = ids.shape
        flat = ids.flatten()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.w1_packed.shape[0]).tolist()
        out = torch.zeros(T, x.shape[1], dtype=torch.float32, device=x.device)
        wflat = weights.flatten()
        start = 0
        for e, n in enumerate(counts):
            if n == 0:
                continue
            sel = order[start:start + n]
            start += n
            tok = sel // k
            xe = x[tok]
            pre = mxfp4_linear(xe, self.w1_packed[e], self.w1_scale[e])
            if lora:
                pre = pre + lora_delta(xe, self.lora_A1[e], self.lora_B1[e], self.lora_scale)
            h = clamped_relu2(pre, self.clamp)
            y = mxfp4_linear(h, self.w2_packed[e], self.w2_scale[e])
            if lora:
                y = y + lora_delta(h, self.lora_A2[e], self.lora_B2[e], self.lora_scale)
            out = out.index_add(0, tok, y.float() * wflat[sel, None])
        return out.to(x.dtype)


class Block(nn.Module):
    def __init__(self, cfg: NemoChonkConfig, spec: BlockSpec):
        super().__init__()
        self.spec, D, eps = spec, cfg.dim, cfg.norm_eps
        self.attention_norm = RMSNorm(D, eps)
        self.attention_connection = WideConnection(cfg.n_streams, cfg.max_forget)
        self.attention = GDPMixer(cfg) if spec.mixer == "gdp" else SparseMQA(cfg)
        if spec.ffn:
            self.ffn_norm = RMSNorm(D, eps)
            self.ffn_connection = WideConnection(cfg.n_streams, cfg.max_forget)
        if spec.ffn == "dense":
            self.ffn = DenseFFN(D, cfg.hidden_dim, cfg.clamp)
        elif spec.ffn == "moe":
            self.shortcut_moe_reader = WideRead(cfg.n_streams)
            self.shortcut_moe_pre_norm = RMSNorm(D, eps)
            self.gate = _frozen(cfg.n_experts, D, dtype=torch.float32)  # router runs in fp32 (vLLM GateLinear)
            self.router_biases = _frozen(cfg.n_experts, dtype=torch.float32)
            self.routed_expert_down_proj = Linear(D, cfg.latent_dim)
            self.routed_expert_norm = RMSNorm(cfg.latent_dim, eps)
            self.routed_expert_up_proj = Linear(cfg.latent_dim, D)
            self.experts = RoutedExperts(cfg)
            self.shared_experts = DenseFFN(D, cfg.expert_hidden, cfg.clamp)
            self.top_k, self.routed_scale, self.bias_space = cfg.top_k, cfg.routed_scale, cfg.router_bias_space

    def route(self, x):
        logits = F.linear(x.float(), self.gate.float())
        scores = torch.sigmoid(logits)
        bias = self.router_biases.float()
        keys = (logits if self.bias_space == "logit" else scores) + bias
        ids = keys.topk(self.top_k, dim=-1).indices
        w = scores.gather(1, ids)
        return ids, w / w.sum(-1, keepdim=True) * self.routed_scale

    def forward(self, streams, pos, cu_seqlens, doc):
        x = self.attention_norm(self.attention_connection.read(streams))
        if self.spec.ffn == "moe":
            shortcut = self.shortcut_moe_pre_norm(self.shortcut_moe_reader.read(streams))
        u = self.attention(x, pos, cu_seqlens) if self.spec.mixer == "gdp" else self.attention(x, pos, doc)
        streams = self.attention_connection.write(streams, u)
        if not self.spec.ffn:
            return streams
        h = self.ffn_norm(self.ffn_connection.read(streams))
        if self.spec.ffn == "dense":
            u = self.ffn(h)
        else:
            ids, w = self.route(shortcut)
            routed = self.experts(self.routed_expert_down_proj(shortcut), ids, w)
            u = self.routed_expert_up_proj(self.routed_expert_norm(routed)) + self.shared_experts(h)
        return self.ffn_connection.write(streams, u)


class NemoChonk(nn.Module):
    def __init__(self, cfg: NemoChonkConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = _frozen(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList(Block(cfg, spec) for spec in cfg.blocks)
        self.wide_residual_readout = WideRead(cfg.n_streams)
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.output = None if cfg.tied_embeddings else _frozen(cfg.vocab_size, cfg.dim)
        self.gradient_checkpointing = False

    def hidden(self, tokens, pos):
        """tokens, pos [T] -> final normed hidden state [T, D]."""
        cu = doc_starts_from_positions(pos)
        doc = torch.cumsum((pos == 0).int(), 0) - 1
        x = F.embedding(tokens, self.tok_embeddings)
        streams = x.unsqueeze(1).expand(-1, self.cfg.n_streams, -1).contiguous()
        for layer in self.layers:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                streams = checkpoint(layer, streams, pos, cu, doc, use_reentrant=False)
            else:
                streams = layer(streams, pos, cu, doc)
        return self.norm(self.wide_residual_readout.read(streams))

    def head_weight(self):
        return self.tok_embeddings if self.output is None else self.output

    def forward(self, tokens, pos):
        """Full fp32 logits [T, V] (evaluation / tests; training uses a chunked loss)."""
        return F.linear(self.hidden(tokens, pos).float(), self.head_weight().float())
