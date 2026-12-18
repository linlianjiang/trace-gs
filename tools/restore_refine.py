"""Run GSFixer/Reconstruction/train.py (GSFixer's sparse-view restore-refine loop) with
  1. GSFixer's reference-image uint8 bug fixed at runtime: in gsfixer/cogvideo/inference.py (GSFixer.repair) the two
     reference frames are in [-1, 1] but are converted with (x * 255).astype(np.uint8), so negative values wrap around and
     DINOv2 / VGGT see corrupted references; here they are converted with ((x + 1) * 127.5).clip(0, 255).round(), and
  2. optionally a TRACE-GS student LoRA (env TRACEGS_LORA=<lora_ema.safetensors>) injected into GSFixer's restorer exactly
     as in training: peft LoRA r=32 alpha=32 on attn1/attn_cross {to_q,to_k,to_v,to_out.0} of all 42 blocks, fp32
     adapters on the bf16 base transformer, unmerged. Without TRACEGS_LORA this is plain GSFixer (bug-fixed).
The GSFixer repository itself is not modified. Used by datagen (on-policy 3DGS snapshots, no LoRA) and by evaluation.
Usage: [TRACEGS_LORA=...] python tools/restore_refine.py <GSFixer train.py arguments...>
"""
import importlib
import os
import runpy
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracegs import paths  # noqa: E402

RECON = paths.RECON
LORA_TARGET = r"transformer_blocks\.\d+\.(attn1|attn_cross)\.(to_q|to_k|to_v|to_out\.0)"
sys.path.insert(0, RECON)
os.chdir(RECON)

importlib.import_module("gsfixer.cogvideo")
path = f"{RECON}/gsfixer/cogvideo/inference.py"
fixed = open(path).read()
for v in ("first_image", "last_image"):
    old = f"{v} = ({v} * 255).astype(np.uint8)"
    assert fixed.count(old) == 1, f"pattern not found exactly once: {old}"
    fixed = fixed.replace(old, f"{v} = (({v} + 1) * 127.5).clip(0, 255).round().astype(np.uint8)  # TRACE-GS fix")
mod = types.ModuleType("gsfixer.cogvideo.inference")
mod.__file__ = path
mod.__package__ = "gsfixer.cogvideo"
sys.modules["gsfixer.cogvideo.inference"] = mod
exec(compile(fixed, path, "exec"), mod.__dict__)
print("[restore_refine] reference-image uint8 conversion fixed in GSFixer.repair", flush=True)

LORA = os.environ.get("TRACEGS_LORA", "")
if LORA:
    _orig_setup = mod.GSFixer.setup_diffusion

    def setup_diffusion(self, opts):
        _orig_setup(self, opts)                      # builds the bf16 pipeline (+ cpu-offload hooks)
        import torch
        from peft import LoraConfig, inject_adapter_in_model
        from peft.tuners.lora import LoraLayer
        from safetensors.torch import load_file
        tf = self.pipeline.transformer
        inject_adapter_in_model(LoraConfig(r=32, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_TARGET),
                                tf, adapter_name="student")
        n_layers = sum(isinstance(m, LoraLayer) for m in tf.modules())
        sd = load_file(LORA)
        own = {k.replace(".student.", "."): p for k, p in tf.named_parameters() if ".student." in k}
        assert n_layers == 336 and set(own) == set(sd), (n_layers, len(own), len(sd))
        with torch.no_grad():
            for k, p in own.items():
                p.data = sd[k].float().to(p.device)  # fp32 adapters, as in training
        nb = sum(float(v.float().norm()) for k, v in sd.items() if "lora_B" in k)
        print(f"[restore_refine] TRACE-GS LoRA loaded: {LORA} ({n_layers} layers, "
              f"{sum(v.numel() for v in sd.values())} params, sum|B|={nb:.4f})", flush=True)

    mod.GSFixer.setup_diffusion = setup_diffusion
else:
    print("[restore_refine] no LoRA: plain GSFixer restorer", flush=True)

sys.argv = [f"{RECON}/train.py"] + sys.argv[1:]
runpy.run_path(f"{RECON}/train.py", run_name="__main__")
