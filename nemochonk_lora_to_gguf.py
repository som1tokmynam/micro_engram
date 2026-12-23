"""
A NemoChonk adapter (micro_engram.nemochonk.train) -> a llama.cpp LoRA GGUF, for serving the ORIGINAL
MXFP4 model unmerged (expert LoRA exact: nothing goes through the MXFP4 grid):

    python nemochonk_lora_to_gguf.py --llama-cpp ~/LLM/Backends/llama.cpp \\
        --base /mnt/.../NemoChonk-Nano-95B-A7B-Preview --adapter /mnt/.../checkpoint-N --outfile lora.gguf
    llama-server -m NemoChonk-Q8_0-or-MXFP4.gguf --lora lora.gguf ...

Stock llama.cpp, no patch: its NemoChonk graph runs the routed experts through build_moe_ffn ->
build_lora_mm_id, which applies per-expert LoRA (3-D lora_a / lora_b, validated in llama-adapter.cpp).
Tensor names and the GDP row reordering (wk / wv / w_beta) come from llama.cpp's own NemoChonk converter
class (the same names and order as the base GGUF), as convert_lora_to_gguf.py does for HF models.
Trunk and expert scales differ (alpha / r or alpha / sqrt(r) per group): each is folded into B and the
adapter's alpha is 0, so llama.cpp applies B A x as is (scale 1, or --lora-scaled's).

Expert adapters are written as Q8_0 with the rank zero-padded to a multiple of 32 (--expert-outtype). As
BF16 / F16 at rank 16 they miss every fast CUDA path for MUL_MAT_ID (MMF wants rows % 32 == 0 and
columns % 64 == 0): each of the 4 products per MoE layer then synchronizes with the CPU, sorts the expert
ids there and multiplies one expert at a time, and CUDA graphs are off for the whole model
(ggml-cuda/mm.cu, ggml_cuda_mul_mat_id_needs_sync). Q8_0 takes the MMVQ / MMQ kernels, like the MXFP4
experts. Same VRAM as BF16 unpadded (2 x the rank, half the bytes).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--llama-cpp", required=True, help="llama.cpp checkout (its conversion/ and gguf-py/ are used)")
    ap.add_argument("--base", required=True, help="the release folder (params.json, consolidated*.safetensors)")
    ap.add_argument("--adapter", required=True, help="checkpoint-N folder or the run's output_dir")
    ap.add_argument("--outfile", required=True)
    ap.add_argument("--outtype", choices=("f16", "bf16", "f32"), default="f16")
    ap.add_argument("--expert-outtype", choices=("q8_0", "same"), default="q8_0",
                    help="q8_0: fast on CUDA (see above); same: --outtype, unpadded (exact with f32, slow)")
    args = ap.parse_args()

    lc = Path(args.llama_cpp).expanduser()
    sys.path.insert(0, str(lc / "gguf-py"))
    sys.path.insert(0, str(lc))
    import gguf
    from conversion.nemochonk import NemoChonkModel
    from convert_lora_to_gguf import LoraTorchTensor
    from safetensors.torch import load_file

    adapter = Path(args.adapter)
    ac = json.load(open(adapter / "adapter_config.json"))
    if ac.get("format") != "micro_engram.nemochonk.lora":
        raise SystemExit(f"{adapter}: not a micro_engram.nemochonk adapter")
    if ac.get("expert_merge_aware"):
        raise SystemExit(f"{adapter}: trained with expert_merge_aware, so its experts only match when merged and rounded "
                         "to MXFP4 (llama.cpp's --lora adds them unrounded). Use merge_lora.py, then convert_hf_to_gguf.py.")
    rs = ac.get("rslora", False)
    trunk_scale = ac["alpha"] / (math.sqrt(ac["r"]) if rs else ac["r"])
    expert_scale = (ac["expert_alpha"] / (math.sqrt(ac["expert_r"]) if rs else ac["expert_r"])
                    if ac.get("expert_r") else 0.0)
    sd = load_file(str(adapter / "adapter_model.safetensors"))
    print(f"adapter: r={ac['r']} (scale {trunk_scale:.4g})"
          + (f", experts r={ac['expert_r']} (scale {expert_scale:.4g})" if ac.get("expert_r") else "")
          + f"; {sum(t.numel() for t in sd.values()) / 1e9:.2f}B params")
    out_np = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32}[args.outtype]
    qtype = {"f16": gguf.GGMLQuantizationType.F16, "bf16": gguf.GGMLQuantizationType.BF16,
             "f32": gguf.GGMLQuantizationType.F32}[args.outtype]
    T = gguf.MODEL_TENSOR

    class Adapter(NemoChonkModel):
        model_arch = NemoChonkModel.model_arch
        def index_tensors(self, remote_hf_model_id=None):
            return {}  # the base weights are not needed: only names and layouts

        def set_vocab(self):
            pass

        def set_type(self):
            self.gguf_writer.add_type(gguf.GGUFType.ADAPTER)
            self.gguf_writer.add_string(gguf.Keys.Adapter.TYPE, "lora")

        def set_gguf_parameters(self):
            self.gguf_writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, 0.0)  # scales are folded into B

        def generate_extra_tensors(self):
            return ()

        def _put(self, name, t):
            t = t.detach().to(out_np).contiguous()
            arr = t.view(torch.uint16).numpy() if out_np == torch.bfloat16 else t.numpy()
            self.gguf_writer.add_tensor(name, arr, raw_dtype=qtype)

        def _put_expert(self, name, t):
            if args.expert_outtype == "same":
                return self._put(name, t)
            q8 = gguf.GGMLQuantizationType.Q8_0
            self.gguf_writer.add_tensor(name, gguf.quants.quantize(t.contiguous().numpy(), q8), raw_dtype=q8)

        def prepare_tensors(self):
            n = 0
            for k in sorted(sd):
                if not k.endswith(".lora_A") or ".experts." in k:
                    continue
                mod = k[: -len(".lora_A")]
                _, b, rest = mod.split(".", 2)
                path = ("ffn." + rest if rest.startswith("ffn.") else rest) + ".weight"
                lt = LoraTorchTensor(sd[k].float(), sd[mod + ".lora_B"].float() * trunk_scale)
                for dest, data in NemoChonkModel.modify_tensors(self, lt, f"layers.{b}.{path}", int(b)):
                    a, bb = data.get_lora_A_B()
                    self._put(dest + ".lora_a", a)
                    self._put(dest + ".lora_b", bb)
                    n += 1
            ne = 0
            for k in sorted(sd):
                if not k.endswith(".experts.lora_A1"):
                    continue
                b = int(k.split(".")[1])
                pre = k[: -len("lora_A1")]
                for kind, A, B in ((T.FFN_UP_EXP, sd[pre + "lora_A1"], sd[pre + "lora_B1"]),
                                   (T.FFN_DOWN_EXP, sd[pre + "lora_A2"], sd[pre + "lora_B2"])):
                    dest = self.format_tensor_name(kind, b)
                    A, B = A.float(), B.float() * expert_scale
                    pad = -A.shape[1] % 32 if args.expert_outtype == "q8_0" else 0
                    if pad:  # zero rows of A / columns of B: the same product
                        A = torch.nn.functional.pad(A, (0, 0, 0, pad))
                        B = torch.nn.functional.pad(B, (0, pad))
                    self._put_expert(dest + ".lora_a", A)  # [E, r, in]  -> ne {in, r, E}
                    self._put_expert(dest + ".lora_b", B)  # [E, out, r] -> ne {r, out, E}
                    ne += 1
            print(f"{n} trunk tensors ({args.outtype}) and {ne} expert stacks "
                  f"({args.outtype if args.expert_outtype == 'same' else 'q8_0, rank padded to a multiple of 32'}) written")

    m = Adapter(Path(args.base), gguf.LlamaFileType.MOSTLY_F16, Path(args.outfile))
    m.write()
    print(f"wrote {args.outfile}")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
