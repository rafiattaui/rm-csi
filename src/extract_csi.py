"""
Python port of Extract_CSI.m: Nexmon CSI pcap -> complex CSI matrix, run over the whole
CSI-BFI-HAR-Dataset layout.

Input layout (only the CSI/ folders are read, BFI/ is ignored):
    <root>/Dataset-1/HAR-1/CSI/**/*.pcap ... <root>/Dataset-2/HAR-12/CSI/**/*.pcap

Output layout (mirrors the input, one <stem>_csi.npz per pcap):
    <out>/Dataset-1/HAR-1/CSI/**/<stem>_csi.npz
    <out>/Dataset-1/HAR-1/CSI/manifest.csv      (one per CSI folder)
    <out>/manifest.csv                          (all files)

The decoding is unchanged from the single-folder version (see notes below).

Decoding notes
  * pcap records are read whole. Frames whose length is not 60 + 4*NFFT bytes
    (1084 for 80 MHz) are skipped, like the orig_len check in Extract_CSI.m.
  * header word = frame bytes 52..55, little-endian: seq_num = low 16 bits,
    core_num = top byte, css = raw 16-bit core/spatial-stream field.
  * bcm4339 / bcm43455c0: interleaved int16 real/imag.
  * bcm4358 / bcm4366c0: block floating point, decoded exactly by default
    (value = +-mantissa * 2^exponent); --matlab-compat reproduces the C unpack_float.
  * subcarriers kept: 20 MHz -> 56, 80 MHz -> 242.

File names X_D_YY_ZZ (e.g. D_1_M1_P2) give the labels. Names that do not match
(e.g. multi-subject recordings in Dataset-2) are still converted: the label keys are
saved empty / -1 and the manifest gets a warning, instead of the file failing.

Keys saved: csi (N, n_sub) complex, ts, seq_num, core_num, css, activity,
activity_id, day, device, subject, plus dataset and har (folder names).
"""
import argparse
import csv
import re
import struct
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HEADER_WORDS = 15
HDR_WORD_IDX = 13
MAX_PACKETS = 1_000_000
CHUNK = 20_000
CHIP_FORMATS = {"4358": (9, 5), "4366c0": (12, 6)}
INT16_CHIPS = {"4339", "43455c0"}

EXPECTED_SUBCARRIERS = 242
DUP_WARN_FRACTION = 0.05

ACTIVITIES = {
    "A": "jogging", "B": "clapping", "C": "push forward", "D": "boxing",
    "E": "writing", "F": "brushing teeth", "G": "rotating", "H": "standing",
    "I": "eating", "J": "reading a book", "K": "waving", "L": "walking",
    "M": "browsing phone", "N": "drinking", "O": "hands-up-down",
    "P": "phone call", "Q": "side bends", "R": "check wrist (watch)",
    "S": "washing hands", "T": "browsing laptop",
}
NAME_RE = re.compile(r"^([A-Z])_(\d+)_(M\d+)(?:_P(\d+))?")   # subject is absent in multi-subject files
MANIFEST_FIELDS = [
    "dataset", "har", "file", "npz", "status", "activity", "activity_id", "day",
    "device", "subject", "packets", "frames", "subcarriers", "fs_est_hz",
    "seq_dup_frac", "css_values", "message",
]


def parse_name(stem: str):
    m = NAME_RE.match(stem)
    if m is None:
        return None
    letter, day, device, subject = m.groups()
    return {
        # only A-T are documented; other letters (e.g. U) are kept but get no class id
        "activity": ACTIVITIES.get(letter, f"unknown_{letter}"),
        "activity_id": ord(letter) - ord("A") if letter in ACTIVITIES else -1,
        "day": int(day),
        "device": device,
        "subject": int(subject) if subject is not None else -1,   # -1: no subject in the name (multi-subject)
    }


def non_zero_indices(bw: int) -> np.ndarray:
    if bw == 20:
        return np.concatenate([np.arange(4, 32), np.arange(33, 61)])
    if bw == 80:
        return np.concatenate([np.arange(6, 128), np.arange(131, 251)])
    raise ValueError("bw must be 20 or 80")


# ---------------------------------------------------------------------------
# dataset discovery
# ---------------------------------------------------------------------------

def find_csi_dirs(root: Path):
    """All folders named CSI (any case) under root; root itself counts if it is one."""
    dirs = [p for p in root.rglob("*")
            if p.is_dir() and p.name.upper() == "CSI"
            and not any(part.startswith(".") for part in p.relative_to(root).parts)]
    if root.name.upper() == "CSI":
        dirs.append(root)
    return sorted(set(dirs))


def dataset_and_har(rel: Path):
    """Pull 'Dataset-N' and 'HAR-N' out of the relative path (empty string if absent)."""
    ds = next((p for p in rel.parts if re.fullmatch(r"Dataset-\d+", p, re.I)), "")
    har = next((p for p in rel.parts if re.fullmatch(r"HAR-\d+", p, re.I)), "")
    return ds, har


# ---------------------------------------------------------------------------
# pcap reading
# ---------------------------------------------------------------------------

def scan_pcap(path, frame_len: int, max_packets: int):
    data = Path(path).read_bytes()
    if len(data) < 24:
        raise ValueError("file too short to be a pcap")
    magic = data[:4]
    if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):
        endian = "<"
    elif magic in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
        endian = ">"
    elif magic == b"\x0a\x0d\x0d\x0a":
        raise ValueError("pcapng file; convert it first: editcap -F pcap in.pcapng out.pcap")
    else:
        raise ValueError("not a pcap file (bad magic number)")

    ns_per_tick = 1 if magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d") else 1000
    rec = struct.Struct(endian + "IIII")
    size = len(data)
    pos, n_packets = 24, 0
    offsets, stamps, lengths = [], [], Counter()
    while pos + 16 <= size and n_packets < max_packets:
        ts_sec, ts_frac, incl, orig = rec.unpack_from(data, pos)
        pos += 16
        if pos + incl > size:
            break
        n_packets += 1
        lengths[orig] += 1
        if orig == frame_len and incl == frame_len:
            offsets.append(pos)
            stamps.append(ts_sec * 1_000_000_000 + ts_frac * ns_per_tick)
        pos += incl
    if stamps:
        ts = (np.array(stamps, dtype=np.int64) - stamps[0]) * 1e-9
    else:
        ts = np.empty(0, dtype=np.float64)
    return np.frombuffer(data, dtype=np.uint8), np.array(offsets, dtype=np.int64), ts, n_packets, lengths


# ---------------------------------------------------------------------------
# CSI unpacking
# ---------------------------------------------------------------------------

def decode_float(words: np.ndarray, nman: int, nexp: int):
    """Exact decode of Broadcom block-floating-point words: +-magnitude * 2^exponent."""
    w = words.astype(np.uint32, copy=False)
    iq_mask = (1 << (nman - 1)) - 1
    e_p = 1 << (nexp - 1)
    sgn_i = 1 << (nexp + 2 * nman - 1)
    sgn_q = sgn_i >> nman

    he = (w & ((1 << nexp) - 1)).astype(np.int64)
    he = np.where(he >= e_p, he - 2 * e_p, he).astype(np.int32)

    def part(shift, sign_mask):
        mag = ((w >> shift) & iq_mask).astype(np.float64)
        return np.ldexp(np.where((w & sign_mask) != 0, -mag, mag), he)

    return part(nexp + nman, sgn_i), part(nexp, sgn_q)


def unpack_float(words: np.ndarray, nman: int, nexp: int):
    """Vectorised unpack_float_acphy() (nbits=10, autoscale=0); see --matlab-compat."""
    w = words.astype(np.uint32, copy=False)
    iq_mask = (1 << (nman - 1)) - 1
    e_p = 1 << (nexp - 1)
    sgn_i = 1 << (nexp + 2 * nman - 1)
    sgn_q = sgn_i >> nman

    vi = ((w >> (nexp + nman)) & iq_mask).astype(np.int64)
    vq = ((w >> nexp) & iq_mask).astype(np.int64)
    e = (w & ((1 << nexp) - 1)).astype(np.int64)
    e = np.where(e >= e_p, e - 2 * e_p, e) + (10 + e_p)

    left = e >= 0
    right = (e < 0) & (e >= -nman)
    shl = np.where(left, e & 31, 0)
    shr = np.where(right, -e, 0)
    n_ub = int(np.count_nonzero(left & (e >= 32) & ((vi != 0) | (vq != 0))))

    def scale(v, negative):
        out = np.where(right, v >> shr, 0)
        out = np.where(left, v << shl, out).astype(np.int32)
        return np.where(negative, -out, out)

    return scale(vi, (w & sgn_i) != 0), scale(vq, (w & sgn_q) != 0), n_ub


def decode_frames(buf, offsets, chip: str, bw: int, dtype, matlab_compat: bool = False):
    nfft = round(bw * 3.2)
    keep = non_zero_indices(bw)
    hdr_idx = np.arange(4 * HDR_WORD_IDX, 4 * HDR_WORD_IDX + 4)
    csi_idx = np.arange(4 * HEADER_WORDS, 4 * HEADER_WORDS + 4 * nfft)

    n = len(offsets)
    csi = np.empty((n, len(keep)), dtype=dtype)
    hdr = np.empty(n, dtype=np.uint32)
    n_ub = 0
    for s in range(0, n, CHUNK):
        o = offsets[s:s + CHUNK, None]
        hdr[s:s + CHUNK] = np.ascontiguousarray(buf[o + hdr_idx]).view("<u4")[:, 0]
        body = np.ascontiguousarray(buf[o + csi_idx])
        if chip in INT16_CHIPS:
            iq = body.view("<i2").reshape(len(body), nfft, 2)
            re, im = iq[..., 0], iq[..., 1]
        else:
            nman, nexp = CHIP_FORMATS[chip]
            if matlab_compat:
                re, im, ub = unpack_float(body.view("<u4"), nman, nexp)
                n_ub += ub
            else:
                re, im = decode_float(body.view("<u4"), nman, nexp)
        full = re.astype(np.float64) + 1j * im.astype(np.float64)
        csi[s:s + CHUNK] = full[:, keep]
    return csi, hdr, n_ub


# ---------------------------------------------------------------------------
# batch pipeline
# ---------------------------------------------------------------------------

def extract_one(args):
    pcap_path, in_root, out_path, chip, bw, dtype, max_packets, matlab_compat, overwrite = args
    pcap_path = Path(pcap_path)
    rel = pcap_path.relative_to(in_root)
    out_path = Path(out_path)
    dataset, har = dataset_and_har(rel)
    row = {k: "" for k in MANIFEST_FIELDS}
    row.update(dataset=dataset, har=har, file=str(rel), npz=str(out_path), status="failed")

    try:
        labels = parse_name(pcap_path.stem)
        notes = []
        if labels is None:
            labels = {"activity": "", "activity_id": -1, "day": -1, "device": "", "subject": -1}
            notes.append("filename does not match X_D_YY_ZZ; labels left empty")
        else:
            row.update(labels)
            if labels["activity_id"] < 0:
                notes.append(f"activity code '{labels['activity'][-1]}' is not in the documented A-T map; "
                             "activity_id set to -1")

        if out_path.exists() and not overwrite:
            row.update(status="skipped", message="output exists (use --overwrite)")
            return row

        frame_len = 4 * HEADER_WORDS + 4 * round(bw * 3.2)
        buf, offsets, ts, n_packets, lengths = scan_pcap(pcap_path, frame_len, max_packets)
        row["packets"] = n_packets
        if len(offsets) == 0:
            common = ", ".join(f"{l} B x{c}" for l, c in lengths.most_common(3)) or "none"
            raise ValueError(
                f"no frames of the expected {frame_len} B among {n_packets} packets "
                f"(most common sizes: {common}); check --bw and the capture settings"
            )

        csi, hdr, n_ub = decode_frames(buf, offsets, chip, bw, dtype, matlab_compat)
        n_frames, n_sub = csi.shape
        seq = (hdr & 0xFFFF).astype(np.int32)
        core = (hdr >> 24).astype(np.int16)
        css = ((hdr >> 16) & 0xFFFF).astype(np.uint16)

        css_values = np.unique(css)
        dup_frac = float(np.mean(seq[1:] == seq[:-1])) if n_frames > 1 else 0.0
        if n_sub != EXPECTED_SUBCARRIERS and bw == 80:
            notes.append(f"{n_sub} subcarriers (expected {EXPECTED_SUBCARRIERS})")
        if len(css_values) > 1:
            notes.append(
                f"{len(css_values)} distinct core/stream values: frames from several "
                "cores/streams are interleaved in time"
            )
        elif dup_frac > DUP_WARN_FRACTION:
            notes.append(f"{dup_frac:.0%} of consecutive frames share a seq_num")
        if n_ub:
            notes.append(
                f"{n_ub} values need a 32-bit shift >= 32, which is undefined in the "
                "original C code (x86 behaviour emulated); drop --matlab-compat for exact values"
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            csi=csi,
            ts=ts,
            seq_num=seq,
            core_num=core,
            css=css,
            activity=np.array(labels["activity"]),
            activity_id=np.int16(labels["activity_id"]),
            day=np.int16(labels["day"]),
            device=np.array(labels["device"]),
            subject=np.int16(labels["subject"]),
            dataset=np.array(dataset),
            har=np.array(har),
        )
        dts = np.diff(ts)
        dts = dts[dts > 0]
        fs_est = 1.0 / float(np.median(dts)) if len(dts) else 0.0
        row.update(
            status="warning" if notes else "ok",
            frames=n_frames,
            subcarriers=n_sub,
            fs_est_hz=f"{fs_est:.1f}",
            seq_dup_frac=f"{dup_frac:.4f}",
            css_values="|".join(f"0x{v:04x}" for v in css_values),
            message="; ".join(notes),
        )
    except Exception as e:
        row["message"] = str(e)
    return row


def write_manifest(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data",
                    help="folder containing the HAR-* folders (or Dataset-*/HAR-*), or a single HAR-* folder")
    ap.add_argument("--output", default=None,
                    help="optional separate output root (structure below --input is mirrored). "
                         "Default: write to a CSI_processed folder next to each CSI folder, "
                         "e.g. data/HAR-3/CSI/M1 -> data/HAR-3/CSI_processed/M1")
    ap.add_argument("--har", nargs="*", default=None,
                    help="only process these HAR folders, e.g. --har HAR-3 HAR-7 (default: all)")
    ap.add_argument("--chip", choices=["4339", "4358", "43455c0", "4366c0"], default="4366c0")
    ap.add_argument("--bw", type=int, choices=[20, 80], default=80, help="bandwidth in MHz")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dtype", choices=["complex64", "complex128"], default="complex64")
    ap.add_argument("--max-packets", type=int, default=MAX_PACKETS)
    ap.add_argument("--overwrite", action="store_true", help="re-extract files whose .npz already exists")
    ap.add_argument("--matlab-compat", action="store_true",
                    help="reproduce the original C unpack_float instead of the exact decode")
    a = ap.parse_args()

    in_root = Path(a.input)
    out_root = Path(a.output) if a.output else None
    if not in_root.is_dir():
        print(f"Input folder not found: {in_root}")
        return

    csi_dirs = find_csi_dirs(in_root)
    if a.har:
        wanted = {h.lower() for h in a.har}
        csi_dirs = [d for d in csi_dirs if wanted & {p.lower() for p in d.relative_to(in_root).parts}]
    if not csi_dirs:
        print(f"No CSI folders found in {in_root}")
        return

    def processed_dir(csi_dir: Path) -> Path:
        """Where the .npz files of one CSI folder go."""
        if out_root is not None:
            return out_root / csi_dir.relative_to(in_root)
        return csi_dir.parent / "CSI_processed"

    jobs = []   # (pcap, out_path)
    for d in csi_dirs:
        pd = processed_dir(d)
        for p in sorted(d.rglob("*.pcap")):
            jobs.append((p, pd / p.relative_to(d).parent / f"{p.stem}_csi.npz"))
    print(f"Found {len(csi_dirs)} CSI folders:")
    for d in csi_dirs:
        print(f"  {d.relative_to(in_root) if d != in_root else d.name}  ->  {processed_dir(d)}")
    if not jobs:
        print("No .pcap files found in those folders")
        return

    mode = "MATLAB-compatible shifts" if a.matlab_compat else "exact decode"
    print(f"\nExtracting {len(jobs)} files (chip {a.chip}, {a.bw} MHz, {mode}) with {a.workers} workers...\n")

    tasks = [(str(p), str(in_root), str(o), a.chip, a.bw, a.dtype, a.max_packets,
              a.matlab_compat, a.overwrite) for p, o in jobs]
    rows = []
    tags = {"ok": "OK     ", "warning": "WARNING", "failed": "FAILED ", "skipped": "SKIPPED"}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futures = [ex.submit(extract_one, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            rows.append(row)
            detail = (f"{row['frames']} x {row['subcarriers']} (~{row['fs_est_hz']} frames/s)"
                      if row["status"] in ("ok", "warning") else "")
            print(f"[{i}/{len(tasks)}] [{tags[row['status']]}] {row['file']} {detail} {row['message']}".rstrip())

    rows.sort(key=lambda r: r["file"])

    # one manifest per CSI folder, inside its processed folder
    for d in csi_dirs:
        rel_d = d.relative_to(in_root)
        sub = [r for r in rows if Path(r["file"]).is_relative_to(rel_d)] if str(rel_d) != "." else rows
        if sub:
            write_manifest(processed_dir(d) / "manifest.csv", sub)
    # combined manifest only when there is a single output root
    if out_root is not None:
        write_manifest(out_root / "manifest.csv", rows)

    counts = {s: sum(r["status"] == s for r in rows) for s in ("ok", "warning", "failed", "skipped")}
    print(f"\nDone: {counts['ok']} ok, {counts['warning']} with warnings, "
          f"{counts['failed']} failed, {counts['skipped']} skipped.")
    print("Manifests: manifest.csv inside each processed folder"
          + (f" and {out_root / 'manifest.csv'}" if out_root is not None else ""))


if __name__ == "__main__":
    main()