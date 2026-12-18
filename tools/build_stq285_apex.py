"""Build a max_blob_bytes-capped STQ-2.85-Apex + 424 KB MTPv2 `.basalt` pack from any
Qwen4-35B-A3B Basalt v2 trunk (Formosa TW Edition or Global English Edition).

Why STQ-2.85-Apex beats both stock NVFP4 and off-the-shelf STQ packs on 8 GB GPUs:
  - Basalt allocates every GPU expert slot using the pack's largest `max_blob_bytes`.
    In stock `florian862-art` STQ-3.00 packs, 1,390 bloated 3.5–4.0 bpw experts (1.51 MiB)
    cut 8 GB VRAM expert capacity from 1,922 slots down to 1,374 slots.
  - Pure 2.25 bpw STQ fits 2,395 slots, but drops hard algorithmic coding accuracy (3/6 vs 5/6).
  - `STQ-2.85-Apex` keeps all 8,850 (86.4%) Hessian-calibrated 2.94 bpw (`n46_d48`, 1.11 MiB)
    experts from `florian862-art/Qwen4-35B-A3B-STQ-Basalt` and caps only the 1,390 oversized
    experts to 2.25 bpw (`n36_d36`, abliterated) from `svpak/Qwen4-35B-A3B-Abliterated-STQ-2.25bpw-8GB-Basalt`,
    while upgrading `mtp/dense`, `mtp/experts`, and `mtp/draft_vocab` (424 KB, 4.4x larger vocab).
  - Result on RTX 5060 8 GB + 32 GB RAM (Basalt v0.8.0):
      * 25.9 GiB file (10.74 GiB experts), 0.0 GiB SSD paging (only ~8.2 GiB host RAM)
      * 1,922 VRAM expert slots (+61% vs NVFP4), 81.2% live VRAM hit rate
      * Matches NVFP4 on hard coding (5/6) & math (6/6) while cutting coding wall time by 36% (137.6 tok/s)

Usage:
  python tools/build_stq285_apex.py \\
      --basalt-tools-dir /path/to/basalt/tools \\
      --base ./models/Qwen4-35B-Max-Astra-TW-Uncensored.basalt \\
      --out  ./models/Qwen4-35B-Max-Astra-TW-Uncensored-STQ-2.85-Apex.basalt

  # Or for the Global English Edition:
  python tools/build_stq285_apex.py \\
      --basalt-tools-dir /path/to/basalt/tools \\
      --base ./models/Qwen4-35B-Max-Astra-EN-Uncensored.basalt \\
      --out  ./models/Qwen4-35B-Max-Astra-EN-Uncensored-STQ-2.85-Apex.basalt \\
      --name "Qwen4-35B-Max-Astra-EN-Uncensored-STQ-2.85-Apex"
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import struct
import sys
import threading
import time
import urllib.request
from pathlib import Path

HDR = struct.Struct("<8sIIQ40s")
ENT = struct.Struct("<64sQQ32s16s")

FLORIAN_300_URL = (
    "https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt/"
    "resolve/main/Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt"
)
SVPAK_225_URL = (
    "https://huggingface.co/svpak/Qwen4-35B-A3B-Abliterated-STQ-2.25bpw-8GB-Basalt/"
    "resolve/main/Qwen4-35B-A3B-orcarouter-abl-STQ-2.25bpw.basalt"
)
DEFAULT_MAX_BLOB_CAP = 1_162_240  # n46_d48 (2.94 bpw, 1.11 MiB/slot)


def resolve_cdn(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "python", "Range": "bytes=0-63"})
    with urllib.request.urlopen(req, timeout=30) as r:
        r.read()
        return r.geturl()


def fetch_range(url: str, start: int, end: int, orig_url: str, retries: int = 6) -> bytes:
    cur = url
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                cur, headers={"User-Agent": "python", "Range": f"bytes={start}-{end}"}
            )
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"Short read {len(data)} != {end - start + 1}")
            return data
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
            if attempt >= 2:
                cur = resolve_cdn(orig_url)
    raise RuntimeError("unreachable")


def read_remote_sections(url: str) -> tuple[str, dict[str, tuple[int, int, bytes]]]:
    cdn = resolve_cdn(url)
    buf = fetch_range(cdn, 0, 65535, url)
    magic, ver, nsec, _total, _ = HDR.unpack_from(buf, 0)
    if magic != b"BASALTMF" or ver != 2:
        raise RuntimeError(f"Unexpected remote pack header: magic={magic!r}, ver={ver}")
    secs: dict[str, tuple[int, int, bytes]] = {}
    for i in range(nsec):
        nm, off, sz, dig, _ = ENT.unpack_from(buf, HDR.size + i * ENT.size)
        secs[nm.split(b"\0", 1)[0].decode("utf-8")] = (off, sz, dig)
    return cdn, secs


def download_section(
    cdn: str,
    orig_url: str,
    remote_off: int,
    size: int,
    expected_sha: bytes,
    dst: Path,
    workers: int = 8,
    chunk_mb: int = 16,
) -> None:
    if dst.exists() and dst.stat().st_size == size:
        h = hashlib.sha256()
        with dst.open("rb") as f:
            while b := f.read(64 << 20):
                h.update(b)
        if h.digest() == expected_sha:
            print(f"[cache] {dst.name} SHA-256 verified.", flush=True)
            return

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as f:
        f.truncate(size)

    chunk = chunk_mb << 20
    tasks = [(pos, min(chunk, size - pos)) for pos in range(0, size, chunk)]
    done = 0
    last_log = 0
    t0 = time.monotonic()
    lock = threading.Lock()

    def worker(local_off: int, n: int) -> None:
        nonlocal done, last_log
        data = fetch_range(cdn, remote_off + local_off, remote_off + local_off + n - 1, orig_url)
        with lock:
            with dst.open("r+b") as wf:
                wf.seek(local_off)
                wf.write(data)
            done += n
            if done == size or done - last_log >= (1024 << 20):
                last_log = done
                mbps = (done / 1e6) / max(0.01, time.monotonic() - t0)
                print(
                    f"[dl] {dst.name}: {done/1e9:.2f}/{size/1e9:.2f} GB "
                    f"({100.0*done/size:.1f}%) @ {mbps:.1f} MB/s",
                    flush=True,
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in [ex.submit(worker, o, n) for o, n in tasks]:
            fut.result()

    h = hashlib.sha256()
    with dst.open("rb") as f:
        while b := f.read(64 << 20):
            h.update(b)
    if h.digest() != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch for {dst.name}")
    print(f"[verify] {dst.name} SHA-256 OK ({h.hexdigest()[:16]}...)", flush=True)


def parse_layout_v8(text: str) -> dict[tuple[int, int], tuple[int, int, int, int, int]]:
    res: dict[tuple[int, int], tuple[int, int, int, int, int]] = {}
    cur = 0
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if p[0] == "e":
            res[(int(p[1]), int(p[2]))] = (int(p[3]), int(p[4]), int(p[5]), cur, int(p[6]))
            cur += int(p[6])
    return res


def plan_capped_layout(
    map3: dict[tuple[int, int], tuple[int, int, int, int, int]],
    map2: dict[tuple[int, int], tuple[int, int, int, int, int]],
    max_cap: int = DEFAULT_MAX_BLOB_CAP,
) -> tuple[list[tuple], int, int, int]:
    total = 0
    hi = 0
    lo = 0
    layers = []
    for L in range(40):
        l_off = total
        entries = []
        m_gu = m_d = m_up = m_sz = 0
        for E in range(256):
            g3, d3, u3, o3, s3 = map3[(L, E)]
            if s3 <= max_cap:
                gu, d, up, o_src, sz, src = g3, d3, u3, o3, s3, 3
                hi += 1
            else:
                g2, d2, u2, o2, s2 = map2[(L, E)]
                gu, d, up, o_src, sz, src = g2, d2, u2, o2, s2, 2
                lo += 1
            m_gu, m_d, m_up, m_sz = max(m_gu, gu), max(m_d, d), max(m_up, up), max(m_sz, sz)
            entries.append((L, E, gu, d, up, sz, src, o_src))
            total += sz
        layers.append((L, m_gu, m_d, l_off, m_sz, m_up, entries))
    return layers, total, hi, lo


def self_test() -> None:
    fake3 = {(L, E): (203, 204, 203, (L * 256 + E) * 100, 1_162_240 if E < 220 else 1_588_224)
             for L in range(40) for E in range(256)}
    fake2 = {(L, E): (198, 198, 198, (L * 256 + E) * 80, 900_096)
             for L in range(40) for E in range(256)}
    layers, total, hi, lo = plan_capped_layout(fake3, fake2, DEFAULT_MAX_BLOB_CAP)
    assert len(layers) == 40 and hi == 40 * 220 and lo == 40 * 36
    assert all(m_sz <= DEFAULT_MAX_BLOB_CAP for _, _, _, _, m_sz, _, _ in layers)
    assert total == hi * 1_162_240 + lo * 900_096
    print(f"[self-test] PASS (hi={hi}, lo={lo}, total={total/1073741824:.2f} GiB, max_slot<=1.11 MiB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a max_blob_bytes-capped STQ-2.85-Apex .basalt pack")
    ap.add_argument("--basalt-tools-dir", type=Path, help="Basalt tools directory containing model_file.py")
    ap.add_argument("--base", type=Path, help="Input NVFP4 .basalt trunk pack (TW or EN)")
    ap.add_argument("--out", type=Path, help="Output STQ-2.85-Apex .basalt path")
    ap.add_argument("--name", default="Qwen4-35B-Max-Astra-STQ-2.85-Apex", help="Pack metadata name")
    ap.add_argument("--cache-dir", type=Path, default=Path("./_stq285_cache"), help="Temp download directory")
    ap.add_argument("--max-blob-cap", type=int, default=DEFAULT_MAX_BLOB_CAP, help="Max VRAM slot bytes (default 1,162,240)")
    ap.add_argument("--workers", type=int, default=8, help="Parallel HTTP range download workers")
    ap.add_argument("--no-mtp-upgrade", action="store_true", help="Keep base pack's original MTP sections")
    ap.add_argument("--keep-cache", action="store_true", help="Keep downloaded temporary expert binaries")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit test and exit")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    if not (args.basalt_tools_dir and args.base and args.out):
        ap.error("--basalt-tools-dir, --base, and --out are required (or pass --self-test)")

    sys.path.insert(0, str(args.basalt_tools_dir))
    import model_file  # noqa: E402

    t0 = time.monotonic()
    base_mf = model_file.ModelFile(str(args.base))
    if len(getattr(base_mf, "parts", ())) > 1:
        ap.error("Apex needs a single file; join the parts with Basalt tools/resplit.py first")

    print("[1/5] Reading remote STQ headers...", flush=True)
    cdn3, secs3 = read_remote_sections(FLORIAN_300_URL)
    cdn2, secs2 = read_remote_sections(SVPAK_225_URL)

    lay3_b = fetch_range(cdn3, secs3["experts.layout"][0], secs3["experts.layout"][0] + secs3["experts.layout"][1] - 1, FLORIAN_300_URL)
    assert hashlib.sha256(lay3_b).digest() == secs3["experts.layout"][2]
    lay2_b = fetch_range(cdn2, secs2["experts.layout"][0], secs2["experts.layout"][0] + secs2["experts.layout"][1] - 1, SVPAK_225_URL)
    assert hashlib.sha256(lay2_b).digest() == secs2["experts.layout"][2]

    map3 = parse_layout_v8(lay3_b.decode("utf-8"))
    map2 = parse_layout_v8(lay2_b.decode("utf-8"))
    layers, total_bytes, hi, lo = plan_capped_layout(map3, map2, args.max_blob_cap)
    print(f"  Planned STQ-2.85-Apex: hi_2.94={hi}, lo_2.25={lo}, experts={total_bytes/1073741824:.2f} GiB", flush=True)

    print("[2/5] Downloading verified STQ expert pools (range-only, skipping 15+ GB of non-expert data)...", flush=True)
    exp3_bin = args.cache_dir / "florian_300_experts.bin"
    exp2_bin = args.cache_dir / "svpak_225_experts.bin"
    download_section(cdn3, FLORIAN_300_URL, *secs3["experts"], exp3_bin, workers=args.workers)
    download_section(cdn2, SVPAK_225_URL, *secs2["experts"], exp2_bin, workers=args.workers)

    mtp_data: dict[str, bytes] = {}
    if not args.no_mtp_upgrade:
        print("[3/5] Fetching 424 KB draft_vocab + aligned MTPv2 sections (270 MB)...", flush=True)
        for nm in ("mtp/dense", "mtp/dense.index", "mtp/experts", "mtp/draft_vocab"):
            off, sz, dig = secs2[nm]
            b = fetch_range(cdn2, off, off + sz - 1, SVPAK_225_URL)
            assert hashlib.sha256(b).digest() == dig, f"SHA mismatch on {nm}"
            mtp_data[nm] = b
    else:
        print("[3/5] Keeping base pack's original MTP sections.", flush=True)

    print("[4/5] Assembling capped STQ-2.85-Apex experts & splicing into final .basalt...", flush=True)
    merged_exp = args.cache_dir / "stq285_apex_experts.bin"
    layout_lines = [
        f"# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert 256, total {total_bytes})"
    ]
    with merged_exp.open("wb") as out_f, exp3_bin.open("rb") as f3, exp2_bin.open("rb") as f2:
        for L, m_gu, m_d, l_off, m_sz, m_up, entries in layers:
            layout_lines.append(f"{L} {m_gu} {m_d} {l_off} {m_sz} {m_up}")
            for L_, E, gu, d, up, sz, src, o_src in entries:
                layout_lines.append(f"e {L_} {E} {gu} {d} {up} {sz}")
                fh = f3 if src == 3 else f2
                fh.seek(o_src)
                out_f.write(fh.read(sz))

    lay_out = ("\n".join(layout_lines) + "\n").encode("utf-8")
    meta = json.loads(base_mf.read("meta").decode("utf-8"))
    avg_bpw = round(2.25 * (total_bytes / 9_216_983_040), 3)
    meta["name"] = args.name
    meta["stq"] = {
        "n_layers": 40,
        "n_expert": 256,
        "experts_bytes": total_bytes,
        "experts_gib": round(total_bytes / 1073741824, 4),
        "avg_bpw": avg_bpw,
        "format": "stq pair1 (v8 per-expert)",
        "codebook": "pair1-w16-v1",
        "codebook_digest": "c089b4eb",
        "tile_order": "pair_major",
        "hi_294_count": hi,
        "lo_225_count": lo,
        "max_blob_cap": args.max_blob_cap,
        "mtp_upgraded": not args.no_mtp_upgrade,
        "trunk_source": args.base.name,
        "spliced_by": "build_stq285_apex.py",
    }

    tmp_out = args.out.with_suffix(".basalt.tmp")
    w = model_file.ModelWriter(str(tmp_out))
    for nm in base_mf.names():
        if nm in ("experts", "experts.layout", "meta"):
            continue
        if nm in mtp_data:
            w.add_bytes(nm, mtp_data[nm])
        else:
            off, sz = base_mf.section(nm)
            w.add_file(nm, str(args.base), off, sz)
    w.add_bytes("experts.layout", lay_out)
    w.add_file("experts", str(merged_exp), 0, total_bytes)
    w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"))
    w.close()

    if args.out.exists():
        args.out.unlink()
    tmp_out.rename(args.out)

    print("[5/5] Verifying output & cleaning temp files...", flush=True)
    out_mf = model_file.ModelFile(str(args.out))
    for sec in ("experts.layout", "meta", "dense_i8", "head_i8"):
        assert out_mf.verify(sec), f"Verification failed on {sec}"

    if not args.keep_cache:
        for fp in (exp3_bin, exp2_bin, merged_exp):
            try:
                fp.unlink()
            except OSError:
                pass
        try:
            args.cache_dir.rmdir()
        except OSError:
            pass

    print(
        f"DONE in {time.monotonic()-t0:.1f}s -> {args.out} "
        f"({args.out.stat().st_size/1073741824:.2f} GiB, ~{avg_bpw} bpw)",
        flush=True,
    )


if __name__ == "__main__":
    main()
