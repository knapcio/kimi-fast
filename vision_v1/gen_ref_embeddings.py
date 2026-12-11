#!/usr/bin/env python3
"""Generate 3-image Python reference fixtures (patches + FP32 & BF16 projected embeddings)
using the upstream Kimi-K3.1-Pro vision processor (`media_utils.py` / `kimi_k3_vision_processing.py`
via `crosscheck_upstream.py` and `ref_encoder.py`) for `vision_v1/test_vision_parity`.

Usage:
  /path/to/vision/venv/bin/python vision_v1/gen_ref_embeddings.py \
      --vision-dir /Users/zbizbi/Projects/sparks/diagnostics/kimi-fast-20261209/vision \
      --out-dir /tmp/vision_ref
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision-dir", type=Path, required=True,
                    help="Path to diagnostics/kimi-fast-20261209/vision")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--vt-eps", type=float, default=float(torch.finfo(torch.float32).eps),
                    help="Vision tower RMSNorm eps (default: 2^-23 = finfo(float32).eps, matching PyTorch nn.RMSNorm)")
    ap.add_argument("--images", nargs="+",
                    default=["colors_rgb_900x300.png", "alpha_text_800x300.png", "grid3x3_840x840.png"])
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
    for fname in args.images:
        img_path = args.vision_dir / "testimg" / fname
        tag = img_path.stem
        # Exact upstream preprocessing (`media_utils.py` + `kimi_k3_vision_processing.py` logic)
        px, grid, n_tok, (orig_w, orig_h) = cu.upstream_preprocess(ns, str(img_path))
        t, gh, gw = grid
        assert t == 1 and (gh // 2) * (gw // 2) == n_tok
        out_fp32 = m_fp32.encode_patches(px, grid).float().numpy()
        out_bf16 = m_bf16.encode_patches(px, grid).float().numpy()
        diff = np.linalg.norm(out_bf16 - out_fp32) / np.linalg.norm(out_fp32)

        p_px = args.out_dir / f"{tag}_patches.bin"
        p_32 = args.out_dir / f"{tag}_ref_fp32.bin"
        p_16 = args.out_dir / f"{tag}_ref_bf16.bin"
        np.ascontiguousarray(px, dtype=np.float32).tofile(p_px)
        np.ascontiguousarray(out_fp32, dtype=np.float32).tofile(p_32)
        np.ascontiguousarray(out_bf16, dtype=np.float32).tofile(p_16)

        print(f"[gen_ref] {fname} ({orig_w}x{orig_h}) -> grid={gh}x{gw} L={gh*gw} N={n_tok} "
              f"py_bf16_vs_fp32 rel_l2={diff:.4e}")
        cli_cases.append(f"--case {tag}:{p_px}:{p_32}:{p_16}:{gh}:{gw}")

    print("\nRun on GPU:")
    print(f"  ./vision_v1/test_vision_parity --pack <vision.kimi> --vt-eps {args.vt_eps:.10g} \\\n    " + " \\\n    ".join(cli_cases))


if __name__ == "__main__":
    main()
