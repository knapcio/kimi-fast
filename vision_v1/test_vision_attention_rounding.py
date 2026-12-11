"""Diagnose BF16 vision parity on CPU.

--vision-dir DIR --replay CAP traces a verified GPU row and runs grid order controls.
--vision-dir DIR --clip runs the pool, merge and attention controls on the four-frame fixture.
--replay CAP alone needs only PyTorch and NumPy.
"""
import argparse
from functools import partial
from pathlib import Path
import struct
import sys
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F


def tiled_attention(q, k, v, *, scale, round_p, mma_order=False):
    # Model the 64-key online maximum and FP32 denominator in the vision kernel.
    # Host matmuls use FP32 accumulation. At fixed order only P rounding varies.
    q, k, v = q.float(), k.float(), v.float()
    row_max = torch.full_like(q[..., :1], -torch.inf)
    denom = torch.zeros_like(row_max)
    acc = torch.zeros_like(q)
    for start in range(0, k.size(-2), 64):
        tile = slice(start, start + 64)
        kt = k[..., tile, :].transpose(-1, -2)
        if mma_order:
            # Eight depth-16 QK updates. CPU matmul approximates the internal
            # reduction of one MMA instruction, which is hardware dependent.
            scores = q[..., :16] @ kt[..., :16, :]
            for d in range(16, q.size(-1), 16):
                scores += q[..., d:d + 16] @ kt[..., d:d + 16, :]
            scores *= scale
        else:
            scores = (q @ kt) * scale
        new_max = row_max.maximum(scores.amax(dim=-1, keepdim=True))
        alpha = (row_max - new_max).exp()
        probs = (scores - new_max).exp()
        if mma_order:
            # Each of four lanes owns two columns of each eight-column
            # fragment. Sum two fragments at a time, then the shuffle tree.
            pairs = F.pad(probs, (0, 64 - probs.size(-1))).unflatten(-1, (8, 4, 2)).sum(-1)
            lanes = pairs[..., 0, :] + pairs[..., 1, :]
            for i in (2, 4, 6):
                lanes += pairs[..., i, :] + pairs[..., i + 1, :]
            total = (lanes[..., 0] + lanes[..., 1]) + (lanes[..., 2] + lanes[..., 3])
            denom = torch.addcmul(total.unsqueeze(-1), denom, alpha)
        else:
            denom = denom * alpha + probs.sum(dim=-1, keepdim=True)
        if round_p:
            probs = probs.bfloat16().float()
        vt = v[..., tile, :]
        if mma_order:
            acc *= alpha
            for d in range(0, probs.size(-1), 16):
                acc += probs[..., d:d + 16] @ vt[..., d:d + 16, :]
        else:
            acc = acc * alpha + probs @ vt
        row_max = new_max
    if mma_order:
        return (acc * denom.reciprocal()).bfloat16()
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


def report(label, got, ref, row):
    cosine, rel_l2 = row_metrics(label, got, ref)
    worst = np.argsort(cosine, kind="stable")[:5]
    print(f"{label} rel_l2={rel_l2:.6f} "
          f"focus[{row}]={cosine[row]:.6f} rows_cos_below_0.98={(cosine < 0.98).sum()} "
          + " ".join(f"row[{r}]={cosine[r]:.6f}(norm={np.linalg.norm(ref[r]):.4f})" for r in worst), flush=True)


class CapturedRow(NamedTuple):
    grid: tuple
    row: int
    patches: list
    attention: list
    embedding: np.ndarray
    ref: np.ndarray
    last_qkv: tuple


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

        attention = []
        for layer in range(layers):
            k = read_bf16((1, heads, length, dim))
            v = read_bf16((1, heads, length, dim))
            # Each selected patch stores one query and its CUDA output across all heads.
            pairs = read_bf16((len(patches), 2, heads, dim))
            q, cuda = (item.transpose(0, 1).unsqueeze(0) for item in pairs.unbind(1))
            scale = dim ** -0.5
            sdpa = F.scaled_dot_product_attention(q, k, v, scale=scale)
            attention.append((pairs[:, 1].flatten(1).clone(), sdpa[0].transpose(0, 1).flatten(1)))
            p32 = tiled_attention(q, k, v, scale=scale, round_p=False)
            p16 = tiled_attention(q, k, v, scale=scale, round_p=True)
            ordered = tiled_attention(q, k, v, scale=scale, round_p=True, mma_order=True)
            errors = torch.stack([rms(cuda, sdpa), rms(cuda, p32), rms(cuda, p16),
                                  rms(p16, p32), rms(cuda, ordered), rms(ordered, p16)])
            if not torch.isfinite(errors).all():
                raise ValueError(f"nonfinite replay at layer {layer}")
            for patch_id, (native, fp32, bf16, delta, grouped, order_delta) in zip(patches, errors.T.tolist()):
                print(f"row={row} patch={patch_id} layer={layer} rms_cuda_vs_sdpa={native:.6g} "
                      f"rms_cuda_vs_fp32p={fp32:.6g} rms_cuda_vs_bf16p={bf16:.6g} "
                      f"rms_bf16p_vs_fp32p={delta:.6g} rms_cuda_vs_mma_order={grouped:.6g} "
                      f"rms_order_only={order_delta:.6g}")
        return CapturedRow((frames, gh, gw), row, patches, attention, embedding, ref, (q, k, v))


def compare_last_qkv(q, k, v, capture, scale):
    # Evaluate all interventions with the same FP32 softmax and reductions.
    # Only the source of the operands changes.
    def probabilities(query, key):
        return ((query @ key.transpose(-1, -2)) * scale).softmax(-1)

    rq, rk, rv = q[:, :, capture.patches].float(), k.float(), v.float()
    cq, ck, cv = (u.float() for u in capture.last_qkv)
    rp, cp = probabilities(rq, rk), probabilities(cq, ck)
    native = rp @ rv

    def rms(p, value):
        return ((p @ value - native).square().mean(-1).sqrt())[0]

    all_delta = rms(cp, cv)
    q_delta = rms(probabilities(cq, rk), rv)
    k_delta = rms(probabilities(rq, ck), rv)
    v_delta = rms(rp, cv)
    for i, patch_id in enumerate(capture.patches):
        h = all_delta[:, i].argmax().item()
        key = rp[0, h, i].argmax().item()
        print(f"last block patch={patch_id} largest RMS head={h} ref_top_key={key} "
              f"p_ref={rp[0,h,i,key]:.5f} p_cuda_inputs={cp[0,h,i,key]:.5f} "
              f"rms_all={all_delta[h,i]:.5f} q_only={q_delta[h,i]:.5f} "
              f"k_only={k_delta[h,i]:.5f} v_only={v_delta[h,i]:.5f}")


def kernel_position(table, grid, ids):
    frames, gh, gw = grid
    index = torch.as_tensor(ids)
    spatial = index % (gh * gw)
    sy = ((spatial // gw + 0.5) * (64 / gh) - 0.5).clamp(0, 63)
    sx = ((spatial % gw + 0.5) * (64 / gw) - 0.5).clamp(0, 63)
    fy, fx = sy.frac(), sx.frac()
    interp = torch.zeros(len(ids), table.size(-1))
    for dy in (0, 1):
        for dx in (0, 1):
            weight = (fy if dy else 1 - fy) * (fx if dx else 1 - fx)
            corner = table[(sy.long() + dy).clamp_max(63), (sx.long() + dx).clamp_max(63)]
            interp = torch.addcmul(interp, weight[:, None], corner.float())
    pos = interp.bfloat16()
    if frames > 1:
        omega = (10000. ** (-torch.arange(512).double() / 512)).float()
        angles = (index // (gh * gw))[:, None] * omega
        pos = pos + torch.cat((angles.sin(), angles.cos()), dim=-1).bfloat16()
    return pos


def check_position(model, ns, grid, ids):
    table = model.w["vision_tower.patch_embed.pos_emb.weight"]
    pos = kernel_position(table, grid, ids)
    native = ns["Learnable2DInterpPosEmbDivided_fixed"](64, 64, 4, 1024, "bilinear")
    native.weight.data = table
    expected = native.get_pos_embeds([grid])[ids]
    print(f"position mismatched elements={(expected != pos).sum().item()}/{pos.numel()} "
          f"max_abs={(expected.float() - pos.float()).abs().max().item():.6g}")
    return pos


def check_temporal_merge(native_merge, x, grids, merge_kernel_size):
    expected = native_merge(x, grids, merge_kernel_size)
    (frames, gh, gw), = grids
    token = torch.arange(gh * gw // 4)
    top_left = (token // (gw // 2)) * (2 * gw) + (token % (gw // 2)) * 2
    spatial = top_left[:, None] + torch.tensor([0, 1, gw, gw + 1])
    total = x[spatial].float()
    for frame in range(1, frames):
        total += x[frame * gh * gw + spatial].float()
    pooled = (total / frames).bfloat16()
    print(f"temporal pool and merge mismatched elements={(pooled != expected[0]).sum().item()}/{pooled.numel()}")
    return expected


def project_captured_row(model, ns, patches, capture, reference_out):
    from ref_encoder import rms_norm

    # Only attention connects distinct patches. Its saved outputs suffice to
    # propagate the selected residual streams through the rest of the model.
    def linear(x, weight):
        return (x.float() @ weight.float().T).bfloat16()

    w = model.w
    ids = capture.patches
    pos = check_position(model, ns, capture.grid, ids)
    x = linear(torch.from_numpy(patches[ids]).bfloat16(), w["vision_tower.patch_embed.proj.weight"].reshape(1024, -1))
    x = x + pos
    blocks = zip(capture.attention, reference_out, strict=True)
    for layer, ((cuda, sdpa), native) in enumerate(blocks):
        # Hold the attention output of every other block fixed for the last-block intervention.
        last_only = cuda if layer == len(capture.attention) - 1 else native
        out = torch.stack((native, cuda, sdpa, last_only))
        b = f"vision_tower.encoder.blocks.{layer}."
        x = x + linear(out, w[b + "wo.weight"])
        h = rms_norm(x, w[b + "norm1.weight"], model.vt_eps)
        h = F.gelu(linear(h, w[b + "mlp.fc0.weight"]), approximate="tanh")
        x = x + linear(h, w[b + "mlp.fc1.weight"])
    x = rms_norm(x, w["vision_tower.encoder.final_layernorm.weight"], model.vt_eps)
    frames = capture.grid[0]
    x = x.unflatten(1, (frames, 4)).float()
    total = x[:, 0].clone()
    for frame in range(1, frames):
        total += x[:, frame]
    pooled = (total / frames).bfloat16()
    variants = list(pooled.unbind())
    labels = ["reference attention", "CUDA attention", "SDPA on CUDA QKV", "only last block from CUDA"]
    for quadrant in range(4):
        mixed = pooled[0].clone()
        mixed[quadrant] = pooled[1, quadrant]
        variants.append(mixed)
        labels.append(f"only quadrant {quadrant} from CUDA")
    merged = torch.stack(variants).flatten(1)
    h = F.gelu(linear(merged, w["mm_projector.proj.0.weight"]))
    out = rms_norm(linear(h, w["mm_projector.proj.2.weight"]), w["mm_projector.post_norm.weight"], model.proj_eps)
    for label, y in zip(labels, out.double().numpy()):
        gpu_cos, _ = row_metrics(label, y[None], capture.embedding)
        ref_cos, _ = row_metrics(label, y[None], capture.ref)
        print(f"{label}: cos_CUDA={gpu_cos[0]:.7f} cos_BF16={ref_cos[0]:.7f}")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision-dir", type=Path, help="directory containing the reference model and fixtures")
    parser.add_argument("--replay", type=Path, help="replay a --capture-attention file on CPU")
    parser.add_argument("--clip", action="store_true", help="use the four-frame fixture")
    args = parser.parse_args()
    if not (args.replay or args.vision_dir) or (args.clip and not args.vision_dir):
        parser.error("supply --vision-dir or --replay; --clip requires --vision-dir")
    torch.set_num_threads(4)
    capture = replay(args.replay) if args.replay else None
    if not args.vision_dir:
        return
    sys.path.insert(0, str(args.vision_dir))
    import ref_encoder
    from crosscheck_upstream import upstream_namespace
    from gen_ref_embeddings import encode_clip_ref

    name, grid, row = ("clip4_16x24", (4, 16, 24), 45) if args.clip else ("grid3x3_840x840", (1, 60, 60), 701)
    prefix = args.vision_dir / "out" / "ref" / name
    patches = np.fromfile(f"{prefix}_patches.bin", "<f4").reshape(np.prod(grid), 588)
    fixture = np.fromfile(f"{prefix}_ref_bf16.bin", "<f4").reshape(grid[1] * grid[2] // 4, 7168).astype(np.float64)
    if not np.isfinite(patches).all() or not np.isfinite(fixture).all():
        raise ValueError("nonfinite patches or BF16 fixture")
    model = ref_encoder.VisionRef(str(args.vision_dir / "download"), torch.bfloat16, vt_norm_eps=2**-23)
    ns = upstream_namespace()

    def run():
        if args.clip:
            output = encode_clip_ref(model.w, model.dtype, ns, patches, grid, model.vt_eps, model.proj_eps)
        else:
            output = model.encode_patches(patches, grid)
        return output.float().numpy().astype(np.float64)

    native_sdpa = F.scaled_dot_product_attention
    reference_out = []
    if capture:
        row = capture.row
        if capture.grid != grid or not np.array_equal(fixture[row:row + 1], capture.ref):
            raise ValueError("capture and selected fixture differ")

    def record_attention(q, k, v, *, scale):
        out = native_sdpa(q, k, v, scale=scale)
        reference_out.append(out[0, :, capture.patches].transpose(0, 1).flatten(1))
        if len(reference_out) == len(capture.attention):
            compare_last_qkv(q, k, v, capture, scale)
        return out

    if args.clip:
        check_position(model, ns, grid, torch.arange(np.prod(grid)))
    with patch.dict(ns, tpool_patch_merger=partial(check_temporal_merge, ns["tpool_patch_merger"])), \
            patch.object(F, "scaled_dot_product_attention", record_attention if capture else native_sdpa):
        original = run()
    if not np.array_equal(original.view(np.uint64), fixture.view(np.uint64)):
        raise ValueError("unmodified BF16 reference does not reproduce the fixture")
    print("Unmodified BF16 reference matches the fixture exactly", flush=True)

    if capture:
        project_captured_row(model, ns, patches, capture, reference_out)

    if not args.clip:
        # Upstream constructs the same 2-D rotation with torch.polar. Keep the
        # native BF16 tower and SDPA unchanged to isolate this FP32 rounding seed.
        _, gh, gw = grid
        cis = ns["Rope2DPosEmbRepeated"](128, 512, 512).get_freqs_cis([grid], device="cpu")
        cos, sin = ref_encoder.rope_cos_sin(gh, gw)
        delta = max((cos - cis.real).abs().max().item(), (sin - cis.imag).abs().max().item())
        with patch.object(ref_encoder, "rope_cos_sin", return_value=(cis.real, cis.imag)):
            report(f"Polar RoPE (max table delta {delta:.3g}) vs fixture", run(), fixture, row)

    def reversed_keys(q, k, v, *, scale):
        return native_sdpa(q, k.flip([-2]), v.flip([-2]), scale=scale)

    with patch.object(F, "scaled_dot_product_attention", reversed_keys):
        report("Native BF16 reversed K/V vs fixture", run(), fixture, row)
    with patch.object(F, "scaled_dot_product_attention", partial(tiled_attention, round_p=False)):
        fp32_p = run()
    report("FP32 P vs BF16 fixture", fp32_p, fixture, row)
    with patch.object(F, "scaled_dot_product_attention", partial(tiled_attention, round_p=True)):
        bf16_p = run()
    report("BF16 P vs BF16 fixture", bf16_p, fixture, row)
    report("BF16 P vs FP32 P", bf16_p, fp32_p, row)


if __name__ == "__main__":
    main()
