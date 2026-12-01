# SPDX-License-Identifier: GPL-3.0-or-later
"""
BFI counterpart of extract_csi.py: compressed beamforming feedback captures (pcapng) ->
beamforming feedback angles, run over the whole dataset. Decoding is done by
bfi_decode.py, adapted from Wi-BFI (GPL-3.0, see third_party/Wi-BFI).

Input layout (only the BFI/ folders are read):
    data/HAR-1/BFI/M1/A_1_M1_P1.pcapng ... data/HAR-12/BFI/M3/*.pcapng

Output layout (default: a BFI_processed folder next to each BFI folder):
    data/HAR-1/BFI_processed/M1/A_1_M1_P1_bfi.npz
    data/HAR-1/BFI_processed/manifest.csv      (one per BFI folder)

The dataset captures are 802.11ac MU feedback, 3x1 (Nr = 3 AP antennas, Nc = 1 stream),
80 MHz: 234 subcarriers x 4 angles (phi_11, phi_21, psi_21, psi_31) per frame. Each
receiver M1/M2/M3 is a beamformee and sends its own feedback; by default the most
frequent transmitter in a file is taken (each dataset file holds one).

Keys saved (per recording):
    angles      (N, S, A) uint16  quantised angles, lossless (the raw measurement)
    ts          (N,) float64      seconds from the first frame; ts_epoch0 = its capture time
    seq_num, frag, token          802.11 sequence/fragment number, sounding token
    snr_raw     (N, Nc) int8      average SNR field per stream (dB = 22 + value / 4)
    subcarriers (S,)              subcarrier indices; angle_names (A,)
    standard, feedback, nr, nc, bw, codebook, phi_bits, psi_bits, beamformee, beamformer
    activity, activity_id, day, device, subject, dataset, har     (labels, as in _csi.npz)
    v           (N, S, Nr, Nc) complex64, only with --save-v (otherwise rebuild it with
                bfi_decode.angles_to_v; it is ~3x larger than the angles)

File names X_D_YY_ZZ give the labels (as for CSI). Multi-subject recordings in
Dataset-2 have no subject (subject = -1) and some use other names (e.g. N_9C in
HAR-7/M1); for those the activity comes from the first letter and the device from the
folder, and the manifest says so.
"""
import argparse
import csv
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import bfi_decode as bd

ACTIVITIES = {
    "A": "jogging", "B": "clapping", "C": "push forward", "D": "boxing",
    "E": "writing", "F": "brushing teeth", "G": "rotating", "H": "standing",
    "I": "eating", "J": "reading a book", "K": "waving", "L": "walking",
    "M": "browsing phone", "N": "drinking", "O": "hands-up-down",
    "P": "phone call", "Q": "side bends", "R": "check wrist (watch)",
    "S": "washing hands", "T": "browsing laptop",
}
NAME_RE = re.compile(r"^([A-Z])_(\d+)_(M\d+)(?:_P(\d+))?")
MIN_RATE_HZ = 5.0           # warn below this many feedback frames per second
MANIFEST_FIELDS = [
    "dataset", "har", "file", "npz", "status", "activity", "activity_id", "day", "device",
    "subject", "packets", "frames", "subcarriers", "angles", "format", "beamformee",
    "duration_s", "fs_est_hz", "gaps_over_1s", "message",
]


def parse_name(stem: str, folder: str, har: str):
    """Labels from X_D_YY[_PZ]; fallback for other names: letter -> activity, folder -> device."""
    m = NAME_RE.match(stem)
    if m:
        letter, day, device, subject = m.groups()
        note = ""
        day, subject = int(day), int(subject) if subject is not None else -1
    else:
        letter = stem[:1].upper()
        device = folder if re.fullmatch(r"M\d+", folder) else ""
        hm = re.fullmatch(r"HAR-(\d+)", har, re.I)
        day, subject = (int(hm.group(1)) if hm else -1), -1
        note = (f"file name does not match X_D_YY_ZZ: activity from '{letter}', device from folder "
                f"'{device}', day from {har or 'nothing'}, no subject")
    labels = dict(activity=ACTIVITIES.get(letter, f"unknown_{letter}"),
                  activity_id=ord(letter) - ord("A") if letter in ACTIVITIES else -1,
                  day=day, device=device, subject=subject)
    if labels["activity_id"] < 0:
        note = "; ".join(filter(None, [note, f"activity code '{letter}' is not in the A-T map"]))
    return labels, note


def dataset_and_har(rel: Path):
    ds = next((p for p in rel.parts if re.fullmatch(r"Dataset-\d+", p, re.I)), "")
    har = next((p for p in rel.parts if re.fullmatch(r"HAR-\d+", p, re.I)), "")
    return ds, har


def find_bfi_dirs(root: Path):
    dirs = [p for p in root.rglob("*") if p.is_dir() and p.name.upper() == "BFI"
            and not any(part.startswith(".") for part in p.relative_to(root).parts)]
    if root.name.upper() == "BFI":
        dirs.append(root)
    return sorted(set(dirs))


def extract_one(args):
    path, in_root, out_path, beamformee, save_v, overwrite = args
    path, out_path = Path(path), Path(out_path)
    rel = path.relative_to(in_root)
    dataset, har = dataset_and_har(rel)
    row = {k: "" for k in MANIFEST_FIELDS}
    row.update(dataset=dataset, har=har, file=str(rel), npz=str(out_path), status="failed")
    try:
        labels, note = parse_name(path.stem, path.parent.name, har)
        row.update(labels)
        notes = [note] if note else []
        if out_path.exists() and not overwrite:
            row.update(status="skipped", message="output exists (use --overwrite)")
            try:                                   # keep the manifest complete: describe the existing file
                with np.load(out_path) as e:
                    ts, (n, s, a) = e["ts"], e["angles"].shape
                    dur = float(ts[-1]) if n > 1 else 0.0
                    row.update(frames=n, subcarriers=s, angles=a, beamformee=str(e["beamformee"]),
                               format=f"{e['standard']} {e['feedback']} {int(e['nr'])}x{int(e['nc'])} {int(e['bw'])}MHz",
                               duration_s=f"{dur:.1f}", fs_est_hz=f"{n / dur if dur > 0 else 0.0:.1f}",
                               gaps_over_1s=int((np.diff(ts) > 1.0).sum()))
            except Exception as e:
                row["message"] += f"; existing file unreadable: {e}"
            return row

        d = bd.decode_capture(path, beamformee=beamformee)
        n, s, a = d["angles"].shape
        if d["truncated"]:
            notes.append(f"capture ends in a cut-off block ({d['truncated']}); read up to the cut")
        for key, what in (("n_other_sender", "from other transmitters"),
                          ("n_other_format", "with a different MIMO setting"),
                          ("n_short", "too short for their feedback")):
            if d[key]:
                notes.append(f"{d[key]} feedback frames {what} dropped")

        ts_abs = d["ts"]
        order = np.argsort(ts_abs, kind="stable")
        if np.any(order != np.arange(n)):
            notes.append("frames were out of time order: sorted")
        ts = ts_abs[order] - ts_abs[order[0]]
        dts = np.diff(ts)
        dur = float(ts[-1]) if n > 1 else 0.0
        fs_est = n / dur if dur > 0 else 0.0
        gaps = int((dts > 1.0).sum())
        if fs_est < MIN_RATE_HZ:
            notes.append(f"only {n} feedback frames in {dur:.0f} s ({fs_est:.1f}/s): little usable signal")

        save = dict(
            angles=d["angles"][order], ts=ts, ts_epoch0=np.float64(ts_abs[order[0]]),
            seq_num=d["seq_num"][order], frag=d["frag"][order], token=d["token"][order],
            snr_raw=d["snr_raw"][order], subcarriers=d["subcarriers"].astype(np.int16),
            angle_names=np.array(d["angle_names"]),
            standard=np.array(d["standard"]), feedback=np.array(d["feedback"]),
            nr=np.int16(d["nr"]), nc=np.int16(d["nc"]), bw=np.int16(d["bw"]),
            codebook=np.int16(d["codebook"]), phi_bits=np.int16(d["phi_bits"]), psi_bits=np.int16(d["psi_bits"]),
            beamformee=np.array(d["beamformee"]), beamformer=np.array(d["beamformer"]),
            activity=np.array(labels["activity"]), activity_id=np.int16(labels["activity_id"]),
            day=np.int16(labels["day"]), device=np.array(labels["device"]), subject=np.int16(labels["subject"]),
            dataset=np.array(dataset), har=np.array(har),
        )
        if save_v:
            save["v"] = bd.angles_to_v(save["angles"], d["nr"], d["nc"], d["phi_bits"], d["psi_bits"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **save)
        row.update(
            status="warning" if notes else "ok", packets=d["n_packets"], frames=n, subcarriers=s, angles=a,
            format=f"{d['standard']} {d['feedback']} {d['nr']}x{d['nc']} {d['bw']}MHz",
            beamformee=d["beamformee"], duration_s=f"{dur:.1f}", fs_est_hz=f"{fs_est:.1f}",
            gaps_over_1s=gaps, message="; ".join(notes),
        )
    except Exception as e:
        row["message"] = f"{type(e).__name__}: {e}"
    return row


def write_manifest(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data", help="folder containing the HAR-* folders, or one HAR-* folder")
    ap.add_argument("--output", default=None,
                    help="optional separate output root (structure below --input is mirrored). Default: "
                         "BFI_processed next to each BFI folder, e.g. data/HAR-3/BFI/M1 -> data/HAR-3/BFI_processed/M1")
    ap.add_argument("--har", nargs="*", default=None, help="only these HAR folders, e.g. --har HAR-1 HAR-2")
    ap.add_argument("--beamformee", default=None,
                    help="MAC of the beamformee to decode (default: the most frequent transmitter per file)")
    ap.add_argument("--save-v", action="store_true", help="also store the V-matrices (about 3x larger files)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true", help="re-extract files whose .npz already exists")
    a = ap.parse_args()

    in_root = Path(a.input)
    out_root = Path(a.output) if a.output else None
    if not in_root.is_dir():
        print(f"Input folder not found: {in_root}")
        return
    bfi_dirs = find_bfi_dirs(in_root)
    if a.har:
        wanted = {h.lower() for h in a.har}
        bfi_dirs = [d for d in bfi_dirs if wanted & {p.lower() for p in d.relative_to(in_root).parts}]
    if not bfi_dirs:
        print(f"No BFI folders found in {in_root}")
        return

    def processed_dir(bfi_dir: Path) -> Path:
        return out_root / bfi_dir.relative_to(in_root) if out_root is not None else bfi_dir.parent / "BFI_processed"

    jobs = []
    for d in bfi_dirs:
        for p in sorted([*d.rglob("*.pcapng"), *d.rglob("*.pcap")]):
            if not p.name.startswith("._"):
                jobs.append((p, processed_dir(d) / p.relative_to(d).parent / f"{p.stem}_bfi.npz"))
    print(f"Found {len(bfi_dirs)} BFI folders, {len(jobs)} captures. Decoding with {a.workers} workers...\n")
    if not jobs:
        return

    tasks = [(str(p), str(in_root), str(o), a.beamformee, a.save_v, a.overwrite) for p, o in jobs]
    rows, tags = [], {"ok": "OK     ", "warning": "WARNING", "failed": "FAILED ", "skipped": "SKIPPED"}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futures = [ex.submit(extract_one, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            rows.append(row)
            detail = (f"{row['frames']} x {row['subcarriers']} x {row['angles']} ({row['format']}, "
                      f"~{row['fs_est_hz']} frames/s)" if row["status"] in ("ok", "warning") else "")
            print(f"[{i}/{len(tasks)}] [{tags[row['status']]}] {row['file']} {detail} {row['message']}".rstrip())

    rows.sort(key=lambda r: r["file"])
    for d in bfi_dirs:
        rel_d = d.relative_to(in_root)
        sub = [r for r in rows if Path(r["file"]).is_relative_to(rel_d)] if str(rel_d) != "." else rows
        if sub:
            write_manifest(processed_dir(d) / "manifest.csv", sub)
    if out_root is not None:
        write_manifest(out_root / "manifest.csv", rows)
    counts = {s: sum(r["status"] == s for r in rows) for s in ("ok", "warning", "failed", "skipped")}
    print(f"\nDone: {counts['ok']} ok, {counts['warning']} with warnings, "
          f"{counts['failed']} failed, {counts['skipped']} skipped. Manifests: manifest.csv in each BFI_processed folder")


if __name__ == "__main__":
    main()
