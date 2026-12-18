"""TRACE-GS core: frozen restoration backbone theta, LoRA adapters, retrieval tap, v-prediction math.

- backbone theta = the restoration transformer (CogVideoX-5B-I2V DiT with reference cross-attention), bf16, frozen,
  gradient checkpointing on
- LoRA r=32, alpha=32, dropout 0, B=0 init, on attn1/attn_cross {to_q,to_k,to_v,to_out.0} of all 42 blocks
  (336 layers, 66,060,288 params = 42x16x32x3072), kept in fp32
- model input = cat([z_t, c], dim=2) with c = VAE latent (x0.7) of the rendered clip (Rs for student, Rd for teacher)
- prediction is CogVideoX v-prediction; scheduler: scaled_linear, zero-terminal-SNR, trailing, DDIM eta=0
"""
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

from . import paths

REST = paths.RESTORATION
EX = f"{REST}/examples/gsfixer"
for _p in (EX, REST, f"{REST}/vggt"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CK = paths.GSFIXER_CKPT
BASE = f"{CK}/CogVideoX-5b-I2V"
POOL = paths.DATA
CACHE = paths.CACHE

NEG = ("The video is not of a high quality, it has a low resolution. Watermark present in each frame. "
       "The background is solid. Strange body and strange trajectory. Distortion. ")
REFINE = (". The video is of high quality, and the view is very clear. High quality, masterpiece, best quality, "
          "highres, ultra-detailed, fantastic.")
H, W, NF, LF = 480, 720, 49, 13
SCALE = 0.7                                   # vae.config.scaling_factor
LORA_TARGET = r"transformer_blocks\.\d+\.(attn1|attn_cross)\.(to_q|to_k|to_v|to_out\.0)"
N_LORA_LAYERS, N_LORA_PARAMS = 336, 66_060_288
DT = torch.bfloat16


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


# ----------------------------------------------------------------------------------------------- scheduler math
class Sched:
    """alpha_bar table of the CogVideoX DDIM scheduler; t < 0 means clean (alpha_bar = 1, set_alpha_to_one)."""

    def __init__(self, device="cuda"):
        from diffusers import DDIMScheduler
        s = DDIMScheduler.from_pretrained(BASE, subfolder="scheduler")
        assert s.config.prediction_type == "v_prediction" and s.config.rescale_betas_zero_snr
        self.abar = torch.cat([s.alphas_cumprod.double(), torch.ones(1, dtype=torch.float64)]).to(device)  # [-1] -> 1
        self.deploy = [-1] + list(range(19, 1000, 20))          # t_0 = clean, t_1..t_50 = 19..999 (trailing, 50 steps)
        assert len(self.deploy) == 51

    def a(self, t):                                              # t: LongTensor [B] (may contain -1)
        return self.abar[t].float().view(-1, 1, 1, 1, 1)

    def add_noise(self, x0, eps, t):
        a = self.a(t)
        return a.sqrt() * x0 + (1 - a).sqrt() * eps

    def v_target(self, x0, eps, t):
        a = self.a(t)
        return a.sqrt() * eps - (1 - a).sqrt() * x0

    def ddim_jump(self, z, v, t, tp):
        """T_i: DDIM (eta=0) v-form update from t to tp on an arbitrary grid (fp32)."""
        a, ap = self.a(t), self.a(tp)
        x0 = a.sqrt() * z - (1 - a).sqrt() * v
        e = a.sqrt() * v + (1 - a).sqrt() * z
        return ap.sqrt() * x0 + (1 - ap).sqrt() * e

    def resample_grid(self, gen, n=10):
        """N=10 rollout grid resampled from the 50-step deployment schedule (paper Alg.1 l.4; rule = design A5):
        index j_N = 50 (t=999, pure noise), j_0 = 0 (clean), j_i = 5i + U{-2..2}. Returns [t'_0, ..., t'_N]."""
        assert n == 10
        j = [0] + [5 * i + int(torch.randint(-2, 3, (1,), generator=gen)) for i in range(1, n)] + [50]
        assert all(b > a for a, b in zip(j, j[1:]))
        return [self.deploy[x] for x in j]


# ----------------------------------------------------------------------------------------------- transformer + LoRA
class Tap:
    """Captures F = the block-42 reference cross-attention response before to_out.0 (paper Eq. 19-20)."""
    on = False
    F = None


def load_transformer(device="cuda", grad_ckpt=True):
    from crosstransformer3d import CogVideoXCrossTransformer3DModel
    tf = CogVideoXCrossTransformer3DModel.from_pretrained(f"{CK}/GSFixer", torch_dtype=DT).to(device)
    tf.requires_grad_(False)
    tf.eval()                                                    # no dropout anywhere; LoRA dropout is 0 as well
    if grad_ckpt:
        tf.enable_gradient_checkpointing()

    def pre_hook(mod, args):
        if Tap.on:
            Tap.F = args[0]
    tf.transformer_blocks[41].attn_cross.to_out[0].register_forward_pre_hook(pre_hook)
    return tf


def add_adapters(tf, names):
    from peft import LoraConfig, inject_adapter_in_model
    cfg = LoraConfig(r=32, lora_alpha=32, lora_dropout=0.0, init_lora_weights=True, target_modules=LORA_TARGET)
    for n in names:
        inject_adapter_in_model(cfg, tf, adapter_name=n)
    for n, p in tf.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()                              # fp32 adapters (bf16 loses lr-1e-5 updates)
    from peft.tuners.lora import LoraLayer
    layers = [m for m in tf.modules() if isinstance(m, LoraLayer)]
    assert len(layers) == N_LORA_LAYERS, len(layers)
    for n in names:
        cnt = sum(p.numel() for k, p in tf.named_parameters() if f".{n}." in k)
        assert cnt == N_LORA_PARAMS, (n, cnt)
    tf._lora_layers = layers
    return layers


def use_adapter(tf, name, trainable):
    """Activate one adapter in every LoRA layer and set requires_grad: only `name`, and only if trainable."""
    for m in tf._lora_layers:
        m.set_adapter(name)
    for k, p in tf.named_parameters():
        if "lora_" in k:
            p.requires_grad_(trainable and f".{name}." in k)


def adapter_params(tf, name):
    return [p for k, p in tf.named_parameters() if f".{name}." in k]


def adapter_state(tf, name):
    """{adapter-name-free key: fp32 tensor} e.g. transformer_blocks.0.attn1.to_q.lora_A.weight"""
    return {k.replace(f".{name}.", "."): p.detach().float().cpu().clone()
            for k, p in tf.named_parameters() if f".{name}." in k}


def load_adapter_state(tf, name, sd):
    own = {k.replace(f".{name}.", "."): p for k, p in tf.named_parameters() if f".{name}." in k}
    assert set(own) == set(sd), (len(own), len(sd))
    with torch.no_grad():
        for k, p in own.items():
            p.copy_(sd[k].to(p.device, p.dtype))


_ROPE = {}


def rope(device="cuda"):
    """(cos, sin) each [17550, 64]; identical to pipeline._prepare_rotary_positional_embeddings(480, 720, 13)."""
    if device not in _ROPE:
        from diffusers.models.embeddings import get_3d_rotary_pos_embed
        from diffusers.pipelines.cogvideo.pipeline_cogvideox import get_resize_crop_region_for_grid
        gh, gw = H // 16, W // 16                                # 30, 45
        crops = get_resize_crop_region_for_grid((gh, gw), 720 // 16, 480 // 16)
        cos, sin = get_3d_rotary_pos_embed(embed_dim=64, crops_coords=crops, grid_size=(gh, gw),
                                           temporal_size=LF, use_real=True)
        _ROPE[device] = (cos.to(device), sin.to(device))
    return _ROPE[device]


def vel(tf, z, t, c, text, dino, vggt, want_F=False):
    """v_{theta,phi}(z_t, t, R): z, c [B,13,16,60,90] bf16; t [B] long; text [B,226,4096]; dino [2B,925,1024];
    vggt [2B,925,2048]. Returns v [B,13,16,60,90] (bf16) and F [B,17550,3072] if want_F."""
    Tap.on, Tap.F = want_F, None
    v = tf(hidden_states=torch.cat([z, c], dim=2), encoder_hidden_states=text, timestep=t,
           cross_latents={"dino_latents": dino, "vggt_latents": vggt}, image_rotary_emb=rope(z.device.type),
           return_dict=False)[0]
    Tap.on = False                                               # backward recompute must not overwrite the capture
    return v, Tap.F


def token_norm(Fm, eps=1e-6):
    Fm = Fm.float()
    return Fm / (Fm.norm(dim=-1, keepdim=True) + eps)            # paper Eq. 21, per video token over channels


def mse(a, b):
    return F.mse_loss(a.float(), b.float())


# ----------------------------------------------------------------------------------------------- conditioning encoders
def to_m11(x):                                                   # uint8 [..., H, W, 3] numpy -> float [-1, 1] [..., 3, H, W]
    return torch.from_numpy(np.ascontiguousarray(x)).float().movedim(-1, -3) / 127.5 - 1


class Encoders:
    """VAE, T5, BLIP-2, DINOv2, VGGT exactly as the restorer's own inference (with the correct, non-uint8 reference path)."""

    def __init__(self, device="cuda", text=True, refs=True):
        from diffusers import AutoencoderKLCogVideoX
        self.dev = device
        self.vae = AutoencoderKLCogVideoX.from_pretrained(BASE, subfolder="vae").to(DT).to(device).eval()
        if text:
            from transformers import AutoProcessor, Blip2ForConditionalGeneration, T5EncoderModel, T5Tokenizer
            self.tok = T5Tokenizer.from_pretrained(BASE, subfolder="tokenizer")
            self.t5 = T5EncoderModel.from_pretrained(BASE, subfolder="text_encoder", torch_dtype=DT).to(device).eval()
            self.proc = AutoProcessor.from_pretrained(f"{CK}/blip2-opt-2.7b")
            self.blip = Blip2ForConditionalGeneration.from_pretrained(f"{CK}/blip2-opt-2.7b",
                                                                      torch_dtype=torch.float16).to(device).eval()
        if refs:
            from transformers import AutoModel
            from vggt.models.vggt import VGGT
            self.dino = AutoModel.from_pretrained(f"{CK}/dinov2-with-registers-large").eval().to(device)
            self.vggt = VGGT()
            self.vggt.load_state_dict(torch.load(f"{CK}/VGGT-1B/model.pt"))
            self.vggt = self.vggt.eval().to(device)

    @torch.no_grad()
    def encode_video(self, frames_u8):
        """uint8 [49, 480, 720, 3] -> latent [13, 16, 60, 90] bf16 (prepare_control_latents: mode() x 0.7)."""
        x = to_m11(frames_u8).permute(1, 0, 2, 3)[None].to(self.dev, DT)       # [1, 3, 49, H, W]
        lat = self.vae.encode(x)[0].mode() * SCALE                              # [1, 16, 13, 60, 90]
        return lat.permute(0, 2, 1, 3, 4)[0].contiguous()

    @torch.no_grad()
    def decode_video(self, lat):
        """latent [13, 16, 60, 90] -> uint8 [49, 480, 720, 3] (pipeline.decode_latents + postprocess)."""
        x = self.vae.decode(lat[None].permute(0, 2, 1, 3, 4).to(DT) / SCALE).sample  # [1, 3, 49, H, W]
        x = ((x[0].float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
        return x.permute(1, 2, 3, 0).cpu().numpy()

    @torch.no_grad()
    def caption(self, pil):
        inp = self.proc(images=pil, return_tensors="pt").to(self.dev, torch.float16)
        return self.proc.batch_decode(self.blip.generate(**inp), skip_special_tokens=True)[0].strip() + REFINE

    @torch.no_grad()
    def t5_embed(self, text):
        ids = self.tok([text], padding="max_length", max_length=226, truncation=True, add_special_tokens=True,
                       return_tensors="pt").input_ids.to(self.dev)
        return self.t5(ids)[0].to(DT)[0]                                         # [226, 4096]

    @torch.no_grad()
    def ref_feats(self, pil0, pil1):
        from vggt.utils.load_fn import load_and_preprocess_images_
        vimg = load_and_preprocess_images_([pil0, pil1]).to(self.dev)
        dino = self.dino(vimg).last_hidden_state[:, 5:, :].to(DT)                  # [2, 925, 1024]
        out_list, psi = self.vggt.aggregator.forward(vimg.unsqueeze(0))
        vggt = out_list[-1][:, :, psi:, :].squeeze(0).to(DT)                       # [2, 925, 2048]
        return dino, vggt
