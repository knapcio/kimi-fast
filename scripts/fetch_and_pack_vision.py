#!/usr/bin/env python3
"""Fetch ONLY the vision tower + projector tensors of upstream moonshotai/Kimi-K3.1-Pro@80aff651
and pack them into a pack_v6 SEC_VISION binary file (with full fail-closed XXH64 checksums).

Only the two safetensors shards containing `vision_tower.*` and `mm_projector.*` (~853 MiB total,
168 BF16 tensors = 447,358,976 params) are downloaded — never the ~1 TB text model shards.

Usage:
  # Fetch from HuggingFace at pinned revision 80aff651 and pack to vision.kimi:
  python3 scripts/fetch_and_pack_vision.py --out vision.kimi --cache-dir /tmp/kimi_vision_dl

  # Pack from an existing local directory containing model-00095/00096-of-000096.safetensors:
  python3 scripts/fetch_and_pack_vision.py --local-dir /path/to/download --out vision.kimi
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import urllib.parse
import urllib.request
import tempfile
from pathlib import Path

# Pinned upstream repo and revision (Kimi-K3.1-Pro)
DEFAULT_REPO = "moonshotai/Kimi-K3.1-Pro"
DEFAULT_REV = "80aff651"
INDEX_FILENAME = "model.safetensors.index.json"

# PackV6 binary constants (must match pack_v6/kimi_pack_v6.h)
PACK_V6_MAGIC = 0x36564B50494D494B  # "KIMIPKV6"
PACK_V6_VERSION = 6
PACK_V6_PRECISION_CONTRACT = 0x4B335031  # "K3P1"
PACK_V6_HEADER_BYTES = 4096
PACK_V6_DIRECT_ALIGN = 4096
PACK_V6_HUGEPAGE_ALIGN = 2 * 1024 * 1024
PACK_V6_TENSOR_ALIGN = 256
PACK_V6_FLAG_HAS_VISION = 1 << 9
SEC_VISION = 6
DTYPE_BF16 = 1
LAYOUT_ROW_MAJOR = 0
LAYER_VISION = 0xFFFFFFFD
KIMI_NUM_LAYERS = 93
KIMI_EXPERT_STRIDE_FULL = 1056768
KIMI_EXPERT_SCALES_FULL = 24576

# Vision architecture constants (config.json)
HID, QKV, MLP, LAYERS, TEXT = 1024, 1536, 4096, 27, 7168


def expected_vision_tensors() -> list[tuple[str, tuple[int, ...]]]:
    """Canonical ordered list of all 168 BF16 tensors in vision_tower + mm_projector."""
    specs: list[tuple[str, tuple[int, ...]]] = [
        ("vision_tower.patch_embed.proj.weight", (HID, 3, 14, 14)),
        ("vision_tower.patch_embed.pos_emb.weight", (64, 64, HID)),
    ]
    for i in range(LAYERS):
        b = f"vision_tower.encoder.blocks.{i}."
        specs.extend([
            (b + "norm0.weight", (HID,)),
            (b + "norm1.weight", (HID,)),
            (b + "wqkv.weight", (3 * QKV, HID)),
            (b + "wo.weight", (HID, QKV)),
            (b + "mlp.fc0.weight", (MLP, HID)),
            (b + "mlp.fc1.weight", (HID, MLP)),
        ])
    specs.extend([
        ("vision_tower.encoder.final_layernorm.weight", (HID,)),
        ("mm_projector.proj.0.weight", (4 * HID, 4 * HID)),
        ("mm_projector.proj.2.weight", (TEXT, 4 * HID)),
        ("mm_projector.post_norm.weight", (TEXT,)),
    ])
    assert len(specs) == 168
    return specs


# ----------------------------------------------------------------------------
# Exact XXH64 implementation matching pack_v6/kimi_packer_v6.cpp (seed=0)
# Uses `xxhash` C extension when installed; pure-Python fallback otherwise.
# ----------------------------------------------------------------------------
_P1 = 0x9E3779B185EBCA87
_P2 = 0xC2B2AE3D27D4EB4F
_P3 = 0x165667B19E3779F9
_P4 = 0x85EBCA77C2B2AE63
_P5 = 0x27D4EB2F165667C5
_M64 = 0xFFFFFFFFFFFFFFFF


def _rotl64(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & _M64


def _xxh64_round(acc: int, inp: int) -> int:
    acc = (acc + inp * _P2) & _M64
    acc = _rotl64(acc, 31)
    return (acc * _P1) & _M64


def _xxh64_merge(acc: int, val: int) -> int:
    val = _xxh64_round(0, val)
    acc ^= val
    return (acc * _P1 + _P4) & _M64


class PureXXH64:
    """Streaming pure-Python XXH64 identical to pack_v6::XXH64Stream."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed & _M64
        self.v1 = (seed + _P1 + _P2) & _M64
        self.v2 = (seed + _P2) & _M64
        self.v3 = seed & _M64
        self.v4 = (seed - _P1) & _M64
        self.total = 0
        self.buf = bytearray()

    def update(self, data: bytes | memoryview) -> None:
        mv = memoryview(data).cast("B")
        n = len(mv)
        if n == 0:
            return
        self.total += n
        pos = 0
        if self.buf:
            need = 32 - len(self.buf)
            if n < need:
                self.buf.extend(mv)
                return
            self.buf.extend(mv[:need])
            a, b, c, d = struct.unpack_from("<QQQQ", self.buf, 0)
            self.v1 = _xxh64_round(self.v1, a)
            self.v2 = _xxh64_round(self.v2, b)
            self.v3 = _xxh64_round(self.v3, c)
            self.v4 = _xxh64_round(self.v4, d)
            self.buf.clear()
            pos = need
        end = n - ((n - pos) & 31)
        if pos < end:
            v1, v2, v3, v4 = self.v1, self.v2, self.v3, self.v4
            for a, b, c, d in struct.iter_unpack("<QQQQ", mv[pos:end]):
                v1 = ((_rotl64((v1 + a * _P2) & _M64, 31)) * _P1) & _M64
                v2 = ((_rotl64((v2 + b * _P2) & _M64, 31)) * _P1) & _M64
                v3 = ((_rotl64((v3 + c * _P2) & _M64, 31)) * _P1) & _M64
                v4 = ((_rotl64((v4 + d * _P2) & _M64, 31)) * _P1) & _M64
            self.v1, self.v2, self.v3, self.v4 = v1, v2, v3, v4
            pos = end
        if pos < n:
            self.buf.extend(mv[pos:])

    def intdigest(self) -> int:
        if self.total >= 32:
            h = (_rotl64(self.v1, 1) + _rotl64(self.v2, 7) +
                 _rotl64(self.v3, 12) + _rotl64(self.v4, 18)) & _M64
            h = _xxh64_merge(h, self.v1)
            h = _xxh64_merge(h, self.v2)
            h = _xxh64_merge(h, self.v3)
            h = _xxh64_merge(h, self.v4)
        else:
            h = (self.seed + _P5) & _M64
        h = (h + self.total) & _M64
        rem = bytes(self.buf)
        i, n = 0, len(rem)
        while i + 8 <= n:
            k1 = _xxh64_round(0, struct.unpack_from("<Q", rem, i)[0])
            h ^= k1
            h = (_rotl64(h, 27) * _P1 + _P4) & _M64
            i += 8
        if i + 4 <= n:
            h ^= (struct.unpack_from("<I", rem, i)[0] * _P1) & _M64
            h = (_rotl64(h, 23) * _P2 + _P3) & _M64
            i += 4
        while i < n:
            h ^= (rem[i] * _P5) & _M64
            h = (_rotl64(h, 11) * _P1) & _M64
            i += 1
        h ^= h >> 33
        h = (h * _P2) & _M64
        h ^= h >> 29
        h = (h * _P3) & _M64
        h ^= h >> 32
        return h


def make_xxh64(seed: int = 0):
    try:
        import xxhash  # type: ignore
        return xxhash.xxh64(seed=seed)
    except ImportError:
        return PureXXH64(seed=seed)


def xxh64_bytes(data: bytes | memoryview, seed: int = 0) -> int:
    h = make_xxh64(seed)
    h.update(data)
    return h.intdigest()


# ----------------------------------------------------------------------------
# HuggingFace selective fetch (ONLY index + vision/projector safetensors)
# ----------------------------------------------------------------------------
def _hf_url(repo: str, rev: str, filename: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{rev}/{filename}"


class _SameOriginAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header when following a redirect to a different origin (e.g. CDN/S3)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_p = urllib.parse.urlsplit(req.full_url)
        new_p = urllib.parse.urlsplit(new_req.full_url)
        if (old_p.scheme, old_p.hostname, old_p.port) != (new_p.scheme, new_p.hostname, new_p.port):
            new_req.remove_header("Authorization")
            new_req.headers.pop("Authorization", None)
            new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


_SAFE_OPENER = urllib.request.build_opener(_SameOriginAuthRedirectHandler())


def _safe_rel_path(base_dir: Path, rel: str) -> Path:
    """Resolve `rel` inside `base_dir` and reject absolute paths or path traversal."""
    if not rel or Path(rel).is_absolute():
        raise RuntimeError(f"unsafe shard path: {rel!r}")
    base_res = base_dir.resolve()
    cand = (base_res / rel).resolve()
    try:
        cand.relative_to(base_res)
    except ValueError as exc:
        raise RuntimeError(f"shard path escapes base directory: {rel!r}") from exc
    return cand


def _fetch_hf_tree_digests(repo: str, rev: str, token: str | None) -> dict[str, str]:
    """Query HF tree API for expected LFS sha256 (or git oid) digests of files at `repo@rev`."""
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}"
    req = urllib.request.Request(url, headers={"User-Agent": "kimi-fast-vision-fetch/1.0"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    digests: dict[str, str] = {}
    with _SAFE_OPENER.open(req, timeout=60) as resp:
        entries = json.loads(resp.read().decode("utf-8"))
    for ent in entries:
        path = ent.get("path")
        lfs = ent.get("lfs")
        if path and isinstance(lfs, dict) and lfs.get("oid"):
            digests[path] = str(lfs["oid"]).lower()
    return digests


def _download_file(url: str, dst: Path, token: str | None = None, verify_sha256: str | None = None) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        if verify_sha256:
            h = hashlib.sha256()
            with open(dst, "rb") as f:
                for chunk in iter(lambda: f.read(4 << 20), b""):
                    h.update(chunk)
            if h.hexdigest().lower() == verify_sha256.lower():
                print(f"[fetch] cached & verified: {dst.name} ({dst.stat().st_size / (1<<20):.1f} MiB)")
                return dst
            print(f"[fetch] sha256 mismatch on cached {dst.name}, re-downloading")
        else:
            print(f"[fetch] using cached: {dst.name} ({dst.stat().st_size / (1<<20):.1f} MiB)")
            return dst

    req = urllib.request.Request(url, headers={"User-Agent": "kimi-fast-vision-fetch/1.0"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".part", dir=dst.parent)
    tmp = Path(tmp_name)
    print(f"[fetch] downloading {url} -> {dst}")
    h = hashlib.sha256() if verify_sha256 else None
    total = 0
    try:
        with _SAFE_OPENER.open(req, timeout=120) as resp, os.fdopen(fd, "wb") as out:
            clen = resp.headers.get("Content-Length")
            while True:
                chunk = resp.read(4 << 20)
                if not chunk:
                    break
                out.write(chunk)
                if h:
                    h.update(chunk)
                total += len(chunk)
            if clen is not None and total != int(clen):
                raise RuntimeError(f"truncated download for {dst.name}: got {total}, expected {clen}")
        if h and h.hexdigest().lower() != verify_sha256.lower():
            raise RuntimeError(f"sha256 mismatch for {dst.name}: got {h.hexdigest()}, want {verify_sha256}")
        tmp.replace(dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    print(f"[fetch] saved {dst.name} ({total / (1<<20):.1f} MiB)")
    return dst


def fetch_vision_shards(repo: str, rev: str, cache_dir: Path, token: str | None,
                        verify_sha: bool = True) -> tuple[Path, list[str]]:
    """Downloads index json and ONLY the shards referenced by vision_tower.* / mm_projector.*."""
    safe_repo = repo.replace("/", "__")
    rev_dir = cache_dir / safe_repo / rev
    rev_dir.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    if verify_sha:
        digests = _fetch_hf_tree_digests(repo, rev, token)
    idx_path = _download_file(_hf_url(repo, rev, INDEX_FILENAME), rev_dir / INDEX_FILENAME, token,
                              verify_sha256=digests.get(INDEX_FILENAME))
    with open(idx_path, "r", encoding="utf-8") as f:
        index = json.load(f)
    wmap: dict[str, str] = index["weight_map"]
    want_keys = {name for name, _ in expected_vision_tensors()}
    missing = sorted(want_keys - set(wmap.keys()))
    if missing:
        raise RuntimeError(f"upstream index missing {len(missing)} vision keys, e.g. {missing[:5]}")
    shards = sorted({wmap[k] for k in want_keys})
    print(f"[fetch] {repo}@{rev}: {len(want_keys)} vision+projector tensors live in {len(shards)} shard(s): {shards}")
    for sh in shards:
        dst = _safe_rel_path(rev_dir, sh)
        want_sha = digests.get(sh)
        if verify_sha and not want_sha:
            raise RuntimeError(f"HF tree API returned no LFS sha256 digest for shard {sh!r} at {repo}@{rev}")
        _download_file(_hf_url(repo, rev, sh), dst, token, verify_sha256=want_sha)
    return rev_dir, shards


# ----------------------------------------------------------------------------
# Safetensors reader (pure stdlib, zero torch/safetensors package required!)
# ----------------------------------------------------------------------------
def _read_safetensors_header(path: Path) -> tuple[dict, int, int]:
    fsize = path.stat().st_size
    if fsize < 8:
        raise RuntimeError(f"safetensors file too small: {path}")
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        if hlen > fsize - 8:
            raise RuntimeError(f"safetensors header length {hlen} exceeds file size {fsize} in {path}")
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return hdr, 8 + hlen, fsize


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def pack_vision_section(src_dir: Path, out_path: Path, shards: list[str] | None = None) -> dict:
    """Packs all 168 vision_tower + mm_projector BF16 tensors into a pack_v6 SEC_VISION file."""
    specs = expected_vision_tensors()
    if shards is None:
        idx_path = src_dir / INDEX_FILENAME
        if idx_path.exists():
            with open(idx_path, "r", encoding="utf-8") as f:
                wmap = json.load(f)["weight_map"]
            shards = sorted({wmap[k] for k, _ in specs if k in wmap})
        else:
            shards = sorted(p.name for p in src_dir.glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"no safetensors shards found in {src_dir}")

    # Index tensor locations across the vision shards (reject traversal, duplicates, and overlapping ranges)
    tensor_loc: dict[str, tuple[Path, int, int, list[int], str]] = {}
    for sh in shards:
        p = _safe_rel_path(src_dir, sh)
        hdr, data_base, fsize = _read_safetensors_header(p)
        data_len = fsize - data_base
        ranges: list[tuple[int, int, str]] = []
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            off0, off1 = meta["data_offsets"]
            if not (isinstance(off0, int) and isinstance(off1, int)) or off0 < 0 or off1 < off0 or off1 > data_len:
                raise RuntimeError(f"{sh}:{k}: invalid data_offsets [{off0}, {off1}] for data_len {data_len}")
            ranges.append((off0, off1, k))
            if not (k.startswith("vision_tower.") or k.startswith("mm_projector.")):
                continue
            if k in tensor_loc:
                raise RuntimeError(f"duplicate vision tensor {k!r} across shards")
            tensor_loc[k] = (p, data_base + off0, off1 - off0, meta["shape"], meta["dtype"])
        ranges.sort()
        for i in range(1, len(ranges)):
            if ranges[i][0] < ranges[i - 1][1]:
                raise RuntimeError(
                    f"{sh}: overlapping safetensors ranges for {ranges[i - 1][2]!r} and {ranges[i][2]!r}"
                )

    want_map = dict(specs)
    missing = sorted(set(want_map) - set(tensor_loc))
    extra = sorted(set(tensor_loc) - set(want_map))
    if missing or extra:
        raise RuntimeError(f"vision tensor set mismatch: missing={missing[:5]} extra={extra[:5]}")

    for name, want_shape in specs:
        _, _, nbytes, shape, dtype = tensor_loc[name]
        if dtype != "BF16":
            raise RuntimeError(f"{name}: expected dtype BF16, got {dtype}")
        if tuple(shape) != want_shape:
            raise RuntimeError(f"{name}: expected shape {want_shape}, got {tuple(shape)}")
        numel = 1
        for d in want_shape:
            numel *= d
        if nbytes != numel * 2:
            raise RuntimeError(f"{name}: byte_len {nbytes} != {numel * 2}")

    # Write staged pack_v6 file:
    #   [0 .. 4096)          4 KiB header page (PackV6Header)
    #   [4096 .. 2 MiB)      manifest (1 x PackV6SectionDesc + 168 x PackV6TensorDesc)
    #   [2 MiB .. end)       SEC_VISION payload (256 B aligned tensors, 4 KiB padded tail)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=out_path.parent)
    tmp_path = Path(tmp_name)
    sec_file_off = PACK_V6_HUGEPAGE_ALIGN
    sec_hash = make_xxh64(0)
    sec_rel_pos = 0
    tensor_descs: list[bytes] = []
    open_files: dict[Path, object] = {}

    try:
        with os.fdopen(fd, "wb") as out:
            out.seek(sec_file_off)
            for name, shape in specs:
                fpath, foff, nbytes, _, _ = tensor_loc[name]
                if fpath not in open_files:
                    open_files[fpath] = open(fpath, "rb")
                rf = open_files[fpath]
                aligned_pos = _align_up(sec_rel_pos, PACK_V6_TENSOR_ALIGN)
                if aligned_pos > sec_rel_pos:
                    z = bytes(aligned_pos - sec_rel_pos)
                    out.write(z)
                    sec_hash.update(z)
                    sec_rel_pos = aligned_pos

                rf.seek(foff)  # type: ignore[attr-defined]
                payload = rf.read(nbytes)  # type: ignore[attr-defined]
                if len(payload) != nbytes:
                    raise RuntimeError(f"short read for {name} from {fpath}")
                t_xxh = xxh64_bytes(payload, 0)
                out.write(payload)
                sec_hash.update(payload)

                dims = [0, 0, 0, 0]
                for i, d in enumerate(shape):
                    dims[i] = d
                name_b = name.encode("ascii")
                assert len(name_b) < 64
                name_64 = name_b + bytes(64 - len(name_b))
                # PackV6TensorDesc (128 B): char[64], 4x u32, 2x u64, 2x u32, 4x u32, u64
                td = struct.pack(
                    "<64sIIIIQQII4IQ",
                    name_64,
                    0,  # section_idx = 0 (SEC_VISION)
                    DTYPE_BF16,
                    LAYOUT_ROW_MAJOR,
                    LAYER_VISION,
                    sec_rel_pos,
                    nbytes,
                    0,
                    shape[0],
                    dims[0], dims[1], dims[2], dims[3],
                    t_xxh,
                )
                assert len(td) == 128
                tensor_descs.append(td)
                sec_rel_pos += nbytes

            logical_bytes = sec_rel_pos
            sec_xxh = sec_hash.intdigest()
            file_bytes = _align_up(logical_bytes, PACK_V6_DIRECT_ALIGN)
            if file_bytes > logical_bytes:
                out.write(bytes(file_bytes - logical_bytes))
            total_file_bytes = _align_up(sec_file_off + file_bytes, PACK_V6_DIRECT_ALIGN)

            # PackV6SectionDesc (40 B): u32 kind, u32 flags, u64 file_off, file_bytes, logical_bytes, xxh64
            sec_desc = struct.pack("<IIQQQQ", SEC_VISION, 0, sec_file_off, file_bytes, logical_bytes, sec_xxh)
            assert len(sec_desc) == 40
            manifest = sec_desc + b"".join(tensor_descs)
            assert PACK_V6_HEADER_BYTES + len(manifest) <= sec_file_off
            manifest_xxh = xxh64_bytes(manifest, 0)

            # PackV6Header (160 B): without header_xxh64 = 152 B
            hdr_body = struct.pack(
                "<QIIIIIIIIIIQQQQII8Q",
                PACK_V6_MAGIC,
                PACK_V6_VERSION,
                PACK_V6_PRECISION_CONTRACT,
                0,  # rank = 0 (vision runs on one rank)
                1,  # world_size = 1
                0,  # start_layer
                0,  # num_layers (standalone vision pack)
                KIMI_NUM_LAYERS,
                PACK_V6_FLAG_HAS_VISION,
                1,  # num_sections
                len(tensor_descs),
                PACK_V6_HEADER_BYTES,
                len(manifest),
                manifest_xxh,
                total_file_bytes,
                KIMI_EXPERT_STRIDE_FULL,
                KIMI_EXPERT_SCALES_FULL,
                0, 0, 0, 0, 0, 0, 0, 0,
            )
            assert len(hdr_body) == 152
            hdr_xxh = xxh64_bytes(hdr_body, 0)
            hdr_page = hdr_body + struct.pack("<Q", hdr_xxh) + bytes(PACK_V6_HEADER_BYTES - 160)
            assert len(hdr_page) == PACK_V6_HEADER_BYTES

            out.seek(0)
            out.write(hdr_page)
            out.write(manifest)
            out.flush()
            os.fsync(out.fileno())
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        for rf in open_files.values():
            rf.close()  # type: ignore[attr-defined]

    tmp_path.replace(out_path)
    return {
        "out_path": str(out_path),
        "num_tensors": len(tensor_descs),
        "logical_bytes": logical_bytes,
        "total_file_bytes": total_file_bytes,
        "section_xxh64": f"0x{sec_xxh:016x}",
    }


def self_test_xxh64() -> None:
    """Verify PureXXH64 matches pack_v6's reference test vectors."""
    assert PureXXH64(0).intdigest() == 0xEF46DB3751D8E999
    h = PureXXH64(0)
    h.update(b"kimi-fast-pack-v6")
    # Also verify streaming == one-shot across 32-byte boundary
    msg = bytes((i * 131 + 7) & 0xFF for i in range(1000))
    h1 = PureXXH64(0)
    h1.update(msg)
    h2 = PureXXH64(0)
    for off in range(0, len(msg), 13):
        h2.update(msg[off : off + 13])
    assert h1.intdigest() == h2.intdigest()
    if xxh64_bytes(b"") != 0xEF46DB3751D8E999:
        raise AssertionError("xxh64 empty vector mismatch")
    if xxh64_bytes(msg) != h1.intdigest():
        raise AssertionError("xxhash C vs PureXXH64 mismatch")


def self_test_all() -> None:
    """Verify PureXXH64, 168-tensor schema, cross-origin auth stripping, path traversal & overlap guards."""
    self_test_xxh64()
    specs = expected_vision_tensors()
    assert len(specs) == 168, f"expected 168 tensors, got {len(specs)}"
    assert len({n for n, _ in specs}) == 168, "duplicate names in expected_vision_tensors"
    total_params = 0
    for name, shape in specs:
        assert len(name.encode("ascii")) < 64
        p = 1
        for d in shape:
            p *= d
        total_params += p
    assert total_params == 447_358_976, f"unexpected param count {total_params}"

    # Verify cross-origin redirect strips Authorization header
    handler = _SameOriginAuthRedirectHandler()
    req = urllib.request.Request("https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651/a.safetensors",
                                 headers={"Authorization": "Bearer secret-token"})
    red_same = handler.redirect_request(req, None, 302, "Found", {}, "https://huggingface.co/other/path")
    assert red_same is not None and red_same.get_header("Authorization") == "Bearer secret-token"
    red_cross = handler.redirect_request(req, None, 302, "Found", {}, "https://cdn-lfs.hf.co/blob/123")
    assert red_cross is not None and red_cross.get_header("Authorization") is None

    # Verify path traversal rejection and overlapping safetensors detection
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for bad in ("../escape.safetensors", "/etc/passwd"):
            try:
                _safe_rel_path(td_p, bad)
                raise AssertionError(f"failed to reject unsafe path {bad!r}")
            except RuntimeError:
                pass
        # Overlapping ranges in a malformed safetensors file must be rejected
        bad_hdr = json.dumps({
            "vision_tower.encoder.final_layernorm.weight": {"dtype": "BF16", "shape": [1024], "data_offsets": [0, 2048]},
            "vision_tower.encoder.blocks.0.norm0.weight": {"dtype": "BF16", "shape": [1024], "data_offsets": [1024, 3072]},
        }).encode("utf-8")
        bad_st = td_p / "overlap.safetensors"
        bad_st.write_bytes(struct.pack("<Q", len(bad_hdr)) + bad_hdr + bytes(4096))
        try:
            pack_vision_section(td_p, td_p / "out.kimi", shards=["overlap.safetensors"])
            raise AssertionError("failed to reject overlapping safetensors")
        except RuntimeError as e:
            assert "overlapping" in str(e), f"unexpected error: {e}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch & pack Kimi-K3.1-Pro vision_tower + mm_projector into pack_v6 SEC_VISION")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--rev", default=DEFAULT_REV)
    ap.add_argument("--local-dir", type=Path, help="Use existing local safetensors dir instead of downloading")
    ap.add_argument("--cache-dir", type=Path, default=Path("build/vision_download"))
    ap.add_argument("--out", type=Path, required=False, help="Output pack_v6 file (e.g. vision.kimi)")
    ap.add_argument("--packer-bin", type=Path, help="Optional fast C++ kimi_pack_vision binary")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--no-sha-check", action="store_true", help="Skip HF tree API LFS sha256 verification")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    self_test_all()
    if args.self_test:
        print("PASS: fetch_and_pack_vision.py self-test (XXH64 + 168-tensor schema + auth/path/overlap guards)")
        return
    if not args.out:
        ap.error("--out is required unless --self-test is set")

    if args.local_dir:
        src_dir, shards = args.local_dir, None
    else:
        src_dir, shards = fetch_vision_shards(args.repo, args.rev, args.cache_dir, args.token,
                                              verify_sha=not args.no_sha_check)

    if args.packer_bin and args.packer_bin.exists():
        cmd = [str(args.packer_bin), str(src_dir), str(args.out)]
        subprocess.run(cmd, check=True)
    else:
        summary = pack_vision_section(src_dir, args.out, shards)
        print(f"[pack_vision] packed {summary['num_tensors']} tensors -> {summary['out_path']} "
              f"({summary['logical_bytes'] / (1<<20):.2f} MiB payload, "
              f"{summary['total_file_bytes'] / (1<<20):.2f} MiB file, sec_xxh64={summary['section_xxh64']})")


if __name__ == "__main__":
    main()
