"""Compare attention probability rounding on the grid fixture or captured CUDA inputs."""
import argparse
from functools import partial
from pathlib import Path
import struct
import sys
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F


def tiled_attention(q, k, v, *, scale, round_p):
    # Model the 64-key online maximum and FP32 denominator in the vision kernel.
    # Host matmuls use FP32 accumulation. Only the P operand's rounding varies.
    q, k, v = q.float(), k.float(), v.float()
    row_max = torch.full_like(q[..., :1], -torch.inf)
    denom = torch.zeros_like(row_max)
    acc = torch.zeros_like(q)
    for start in range(0, k.size(-2), 64):
        tile = slice(start, start + 64)
        scores = (q @ k[..., tile, :].transpose(-1, -2)) * scale
        new_max = row_max.maximum(scores.amax(dim=-1, keepdim=True))
        alpha = (row_max - new_max).exp()
        probs = (scores - new_max).exp()
        denom = denom * alpha + probs.sum(dim=-1, keepdim=True)
        if round_p:
            probs = probs.bfloat16().float()
        acc = acc * alpha + probs @ v[..., tile, :]
        row_max = new_max
    return (acc / denom).bfloat16()


def row_metrics(label, got, ref):
    if got.shape != ref.shape or not np.isfinite(got).all() or not np.isfinite(ref).all():
        raise ValueError(f"{label}: incompatible shapes or nonfinite embeddings")
    norms = np.linalg.norm(got, axis=1) * np.linalg.norm(ref, axis=1)
    if (norms == 0).any():
        raise ValueError(f"{label}: cosine undefined for a zero-norm row")
    cosine = np.einsum("ij,ij->i", got, ref) / norms
    rel_l2 = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    if not np.isfinite(cosine).all() or not np.isfinite(rel_l2):
        raise ValueError(f"{label}: nonfinite metrics")
    return cosine, rel_l2


def report(label, got, ref):
    cosine, rel_l2 = row_metrics(label, got, ref)
    worst = np.argsort(cosine, kind="stable")[:5]
    print(f"{label} rel_l2={rel_l2:.6f} "
          f"rows_cos_below_0.98={(cosine < 0.98).sum()} "
          + " ".join(f"row[{r}]={cosine[r]:.6f}" for r in worst), flush=True)


def replay(path):
    heads, dim, layers, text_width = 12, 128, 27, 7168
    with path.open("rb") as f:
        if f.read(8) != b"VATTN001":
            raise ValueError("unrecognized attention capture")
        frames, gh, gw, row = struct.unpack("<4I", f.read(16))
        if not (1 <= frames <= 4 and 2 <= gh <= 512 and 2 <= gw <= 512
                and gh % 2 == gw % 2 == 0 and row < gh * gw // 4):
            raise ValueError("invalid captured grid or row")
        length = frames * gh * gw
        y, x = divmod(row, gw // 2)
        patches = [t * gh * gw + (2 * y + dy) * gw + 2 * x + dx
                   for t in range(frames) for dy in range(2) for dx in range(2)]
        payload = layers * 2 * (length + len(patches)) * heads * dim * 2
        f.seek(24 + text_width * (2 + 4) + payload)
        if f.read(9) != b"VERIFIED":
            raise ValueError("incomplete capture or forward verification failed")
        f.seek(24)

        def read_bf16(shape):
            words = np.fromfile(f, dtype="<u2", count=int(np.prod(shape)))
            data = torch.from_numpy(words.view(np.int16)).view(torch.bfloat16).reshape(shape)
            if not torch.isfinite(data).all():
                raise ValueError("nonfinite captured attention tensor")
            return data

        def rms(a, b):
            return (a.double() - b.double()).square().mean(dim=(0, 1, 3)).sqrt()

        embedding = read_bf16((1, text_width)).double().numpy()
        ref = np.fromfile(f, dtype="<f4", count=text_width).astype(np.float64).reshape(1, text_width)
        cosine, rel_l2 = row_metrics("captured row vs BF16 fixture", embedding, ref)
        print(f"captured row={row} (y={y},x={x}) cos_BF16={cosine[0]:.7f} rel_l2={rel_l2:.6g}")

        for layer in range(layers):
            k = read_bf16((1, heads, length, dim))
            v = read_bf16((1, heads, length, dim))
            # Each selected patch stores one query and its CUDA output across all heads.
            pairs = read_bf16((len(patches), 2, heads, dim))
            q, cuda = (item.transpose(0, 1).unsqueeze(0) for item in pairs.unbind(1))
            scale = dim ** -0.5
            sdpa = F.scaled_dot_product_attention(q, k, v, scale=scale)
            p32 = tiled_attention(q, k, v, scale=scale, round_p=False)
            p16 = tiled_attention(q, k, v, scale=scale, round_p=True)
            errors = torch.stack([rms(cuda, sdpa), rms(cuda, p32), rms(cuda, p16), rms(p16, p32)])
            if not torch.isfinite(errors).all():
                raise ValueError(f"nonfinite replay at layer {layer}")
            for patch_id, (native, fp32, bf16, delta) in zip(patches, errors.T.tolist()):
                print(f"row={row} patch={patch_id} layer={layer} rms_cuda_vs_sdpa={native:.6g} "
                      f"rms_cuda_vs_fp32p={fp32:.6g} rms_cuda_vs_bf16p={bf16:.6g} "
                      f"rms_bf16p_vs_fp32p={delta:.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--vision-dir", type=Path, help="run the grid fixture experiment")
    mode.add_argument("--replay", type=Path, help="replay a --capture-attention file on CPU")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.replay is not None:
        replay(args.replay)
        return
    sys.path.insert(0, str(args.vision_dir))
    from ref_encoder import VisionRef

    prefix = args.vision_dir / "out" / "ref" / "grid3x3_840x840"
    patches = np.fromfile(f"{prefix}_patches.bin", "<f4").reshape(3600, 588)
    fixture = np.fromfile(f"{prefix}_ref_bf16.bin", "<f4").reshape(900, 7168).astype(np.float64)
    if not np.isfinite(patches).all() or not np.isfinite(fixture).all():
        raise ValueError("nonfinite grid patches or BF16 fixture")
    model = VisionRef(str(args.vision_dir / "download"), torch.bfloat16, vt_norm_eps=2**-23)

    def run():
        return model.encode_patches(patches, (1, 60, 60)).float().numpy().astype(np.float64)

    original = run()
    if not np.array_equal(original.view(np.uint64), fixture.view(np.uint64)):
        raise ValueError("unmodified BF16 reference does not reproduce the fixture")
    print("Unmodified BF16 reference matches the fixture exactly", flush=True)

    with patch.object(F, "scaled_dot_product_attention", partial(tiled_attention, round_p=False)):
        fp32_p = run()
    report("FP32 P vs BF16 fixture", fp32_p, fixture)
    with patch.object(F, "scaled_dot_product_attention", partial(tiled_attention, round_p=True)):
        bf16_p = run()
    report("BF16 P vs BF16 fixture", bf16_p, fixture)
    report("BF16 P vs FP32 P", bf16_p, fp32_p)


if __name__ == "__main__":
    main()
