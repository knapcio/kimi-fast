#!/usr/bin/env python3
"""Generate Python reference fixtures (patches + FP32 & BF16 projected embeddings) for:
  1. Single images (t == 1) using upstream Kimi-K3.1-Pro preprocessing & encoder.
  2. A 4-frame video clip (t == 4, init_pos_emb_time=4, merge_type=sd2_tpool) using
     upstream Learnable2DInterpPosEmbDivided_fixed, Rope2DPosEmbRepeated, and tpool_patch_merger.

Usage:
  /path/to/vision/venv/bin/python vision_v1/gen_ref_embeddings.py \
      --vision-dir /Users/zbizbi/Projects/sparks/diagnostics/kimi-fast-20261209/vision \
      --out-dir /tmp/vision_ref
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def encode_clip_ref(
    w: dict[str, torch.Tensor],
    dt: torch.dtype,
    ns: dict,
    patches: np.ndarray,
    grid: tuple[int, int, int],
    vt_eps: float,
    proj_eps: float,
) -> torch.Tensor:
    """Reference MoonViT-3D + patchmergerv2 forward supporting t in [1..4] via upstream helpers."""
    HID, QKV, HEADS, HD, LAYERS = 1024, 1536, 12, 128, 27
    t, gh, gw = grid
    assert 1 <= t <= 4 and gh % 2 == 0 and gw % 2 == 0
    L = t * gh * gw

    with torch.inference_mode():
        x = torch.from_numpy(patches).to(dt).reshape(L, 3 * 14 * 14)
        x = x @ w["vision_tower.patch_embed.proj.weight"].reshape(HID, -1).T

        # Upstream Learnable2DInterpPosEmbDivided_fixed (bilinear + 1D sin-cos time when t > 1)
        pos_mod = ns["Learnable2DInterpPosEmbDivided_fixed"](
            height=64, width=64, num_frames=4, dim=HID, interpolation_mode="bilinear"
        )
        pos_mod.weight.data.copy_(w["vision_tower.patch_embed.pos_emb.weight"])
        pos_mod.weight.data = pos_mod.weight.data.to(dt)
        x = pos_mod(x, [[t, gh, gw]])

        # Upstream Rope2DPosEmbRepeated: repeats 2D (gh, gw) RoPE across t frames
        rope_mod = ns["Rope2DPosEmbRepeated"](dim=HD, max_height=512, max_width=512, theta_base=10000)
        freqs_cis = rope_mod.get_freqs_cis([[t, gh, gw]], device=x.device)
        cos = freqs_cis.real.float()
        sin = freqs_cis.imag.float()

        def apply_rope(u: torch.Tensor) -> torch.Tensor:
            uf = u.float().view(*u.shape[:-1], HD // 2, 2)
            a, b = uf[..., 0], uf[..., 1]
            c, s = cos[:, None, :], sin[:, None, :]
            return torch.stack([a * c - b * s, a * s + b * c], dim=-1).flatten(-2).to(u.dtype)

        def rms_norm(u: torch.Tensor, wt: torch.Tensor, eps: float) -> torch.Tensor:
            uf = u.float()
            y = uf * torch.rsqrt(uf.pow(2).mean(-1, keepdim=True) + eps)
            return (y * wt.float()).to(u.dtype)

        for i in range(LAYERS):
            b = f"vision_tower.encoder.blocks.{i}."
            h = rms_norm(x, w[b + "norm0.weight"], vt_eps)
            qkv = (h @ w[b + "wqkv.weight"].T).view(L, 3, HEADS, HD)
            q, k, v = qkv.unbind(1)
            q, k = apply_rope(q), apply_rope(k)
            o = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None], scale=HD ** -0.5
            )
            o = o[0].transpose(0, 1).reshape(L, QKV)
            x = x + o @ w[b + "wo.weight"].T
            h = rms_norm(x, w[b + "norm1.weight"], vt_eps)
            h = F.gelu(h @ w[b + "mlp.fc0.weight"].T, approximate="tanh")
            x = x + h @ w[b + "mlp.fc1.weight"].T

        x = rms_norm(x, w["vision_tower.encoder.final_layernorm.weight"], vt_eps)
        # Upstream sd2_tpool: temporal mean over t + 2x2 spatial concat -> [N, 4096]
        merged = ns["tpool_patch_merger"](x, [[t, gh, gw]], merge_kernel_size=(2, 2))[0].reshape(-1, 4 * HID)
        y = F.gelu(merged @ w["mm_projector.proj.0.weight"].T)
        y = y @ w["mm_projector.proj.2.weight"].T
        return rms_norm(y, w["mm_projector.post_norm.weight"], proj_eps)


def make_4frame_clip_patches(vision_dir: Path, frame_names: list[str], gh: int, gw: int) -> np.ndarray:
    """Build a 4-frame clip [4 * gh * gw, 3, 14, 14] FP32 in [-1, 1] from 4 distinct test images."""
    assert len(frame_names) == 4 and gh % 2 == 0 and gw % 2 == 0
    hp, wp = gh * 14, gw * 14
    frames: list[np.ndarray] = []
    for fname in frame_names:
        img = Image.open(vision_dir / "testimg" / fname).convert("RGB").resize((wp, hp), Image.Resampling.BICUBIC)
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - 0.5) * 2.0  # [hp, wp, 3]
        # Patchify row-major [gh, gw, 3, 14, 14]
        p = arr.reshape(gh, 14, gw, 14, 3).transpose(0, 2, 4, 1, 3).reshape(gh * gw, 3, 14, 14)
        frames.append(p)
    return np.ascontiguousarray(np.concatenate(frames, axis=0), dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision-dir", type=Path, required=True,
                    help="Path to diagnostics/kimi-fast-20261209/vision")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--vt-eps", type=float, default=float(torch.finfo(torch.float32).eps),
                    help="Vision tower RMSNorm eps (default: 2^-23 = finfo(float32).eps)")
    ap.add_argument("--images", nargs="+",
                    default=["colors_rgb_900x300.png", "alpha_text_800x300.png", "grid3x3_840x840.png"])
    ap.add_argument("--clip-frames", nargs=4,
                    default=["colors_rgb_900x300.png", "alpha_text_800x300.png",
                             "multi_a_red_400x400.png", "multi_b_blue_400x400.png"])
    ap.add_argument("--clip-gh", type=int, default=16)
    ap.add_argument("--clip-gw", type=int, default=24)
    ap.add_argument("--skip-images", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(args.vision_dir))
    import crosscheck_upstream as cu  # type: ignore
    import ref_encoder as re_  # type: ignore

    torch.set_num_threads(args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ns = cu.upstream_namespace()
    wdir = str(args.vision_dir / "download")
    m_fp32 = re_.VisionRef(wdir, dtype=torch.float32, vt_norm_eps=args.vt_eps)
    m_bf16 = re_.VisionRef(wdir, dtype=torch.bfloat16, vt_norm_eps=args.vt_eps)

    cli_cases: list[str] = []
    if not args.skip_images:
        for fname in args.images:
            img_path = args.vision_dir / "testimg" / fname
            tag = img_path.stem
            px, grid, n_tok, (orig_w, orig_h) = cu.upstream_preprocess(ns, str(img_path))
            t, gh, gw = grid
            assert t == 1 and (gh // 2) * (gw // 2) == n_tok
            out_fp32 = encode_clip_ref(m_fp32.w, torch.float32, ns, px, grid, args.vt_eps, 1e-5).float().numpy()
            out_bf16 = encode_clip_ref(m_bf16.w, torch.bfloat16, ns, px, grid, args.vt_eps, 1e-5).float().numpy()
            diff = np.linalg.norm(out_bf16 - out_fp32) / np.linalg.norm(out_fp32)

            p_px = args.out_dir / f"{tag}_patches.bin"
            p_32 = args.out_dir / f"{tag}_ref_fp32.bin"
            p_16 = args.out_dir / f"{tag}_ref_bf16.bin"
            np.ascontiguousarray(px, dtype=np.float32).tofile(p_px)
            np.ascontiguousarray(out_fp32, dtype=np.float32).tofile(p_32)
            np.ascontiguousarray(out_bf16, dtype=np.float32).tofile(p_16)

            print(f"[gen_ref] {fname} ({orig_w}x{orig_h}) -> grid=1x{gh}x{gw} L={gh*gw} N={n_tok} "
                  f"py_bf16_vs_fp32 rel_l2={diff:.4e}")
            cli_cases.append(f"--case {tag}:{p_px}:{p_32}:{p_16}:{gh}:{gw}")

    # 4-frame video clip parity case (t = 4, init_pos_emb_time = 4, sd2_tpool)
    c_gh, c_gw = args.clip_gh, args.clip_gw
    clip_px = make_4frame_clip_patches(args.vision_dir, list(args.clip_frames), c_gh, c_gw)
    clip_grid = (4, c_gh, c_gw)
    clip_32 = encode_clip_ref(m_fp32.w, torch.float32, ns, clip_px, clip_grid, args.vt_eps, 1e-5).float().numpy()
    clip_16 = encode_clip_ref(m_bf16.w, torch.bfloat16, ns, clip_px, clip_grid, args.vt_eps, 1e-5).float().numpy()
    clip_diff = np.linalg.norm(clip_16 - clip_32) / np.linalg.norm(clip_32)
    clip_tag = f"clip4_{c_gh}x{c_gw}"
    p_cpx = args.out_dir / f"{clip_tag}_patches.bin"
    p_c32 = args.out_dir / f"{clip_tag}_ref_fp32.bin"
    p_c16 = args.out_dir / f"{clip_tag}_ref_bf16.bin"
    clip_px.tofile(p_cpx)
    np.ascontiguousarray(clip_32, dtype=np.float32).tofile(p_c32)
    np.ascontiguousarray(clip_16, dtype=np.float32).tofile(p_c16)
    print(f"[gen_ref] {clip_tag} (4 frames) -> grid=4x{c_gh}x{c_gw} L={4*c_gh*c_gw} N={(c_gh//2)*(c_gw//2)} "
          f"py_bf16_vs_fp32 rel_l2={clip_diff:.4e}")
    cli_cases.append(f"--clip-case {clip_tag}:{p_cpx}:{p_c32}:{p_c16}:4:{c_gh}:{c_gw}")

    print("\nRun on GPU:")
    print(f"  ./vision_v1/test_vision_parity --pack <vision.kimi> --vt-eps {args.vt_eps:.10g} \\\n    " +
          " \\\n    ".join(cli_cases))


if __name__ == "__main__":
    main()
