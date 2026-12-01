# SPDX-License-Identifier: GPL-3.0-or-later
"""
BFI counterpart of preprocess_csi.py: extracted feedback (<stem>_bfi.npz from
extract_bfi.py) -> labelled fixed-length windows, one <stem>_preprocessed.npz per
recording, in the same layout as the CSI windows.

Layout (default, in place):
    data/HAR-3/BFI_processed/M1/A_3_M1_P1_bfi.npz
 -> data/HAR-3/BFI_preprocessed/M1/A_3_M1_P1_preprocessed.npz   (+ manifest.csv)

Per recording:
  1. rebuild the V-matrix of every frame from its angles (bfi_decode.angles_to_v, as
     Wi-BFI does) and turn it into real features (--features):
       v       (default) real and imaginary part of every V entry. The last row of each
               column is real by construction, so for the dataset's 3x1 feedback that is
               5 channels: re_v11, im_v11, re_v21, im_v21, re_v31. V is fully described,
               and unlike the angles nothing wraps around, so filtering and
               interpolation are safe.
       angles  the angles in radians, phi as cos/sin (it is periodic), psi as is:
               6 channels for 3x1
     BFI has no random per-packet phase offset (V is normalised by the standard), so
     there is no phase sanitisation step as for CSI.
  2. split into continuous segments wherever feedback stops for more than --gap-sec,
     and drop segments with fewer than --min-rate frames per second. Feedback is only
     sent when the AP sounds the channel, so some recordings are sparse or empty
     (e.g. HAR-3 M1 P3, HAR-4 M3 P1/P2: about 0.1 frames/s). They give no windows and
     are listed as "skipped" in the manifest.
  3. Hampel filter + zero-phase Butterworth low-pass along time, then resample to a
     uniform --target-fs grid (the same functions as preprocess_csi.py)
  4. centre each channel and subcarrier per recording: subtract its median (the static
     part of the channel; motion is what remains). The medians are saved as 'offset'.
  5. cut windows of --window-sec seconds every --stride-sec seconds

Output:      windows  (n_windows, C, T, n_subcarriers) float32, C = len(channels),
             T = window_sec * target_fs  (default 2 s at 50 Hz = 100 steps, 234 subcarriers)
Per window:  t_start, stream (always 0: one feedback stream), segment
Per file:    subject, activity_id, day, activity, device, fs, window_sec, stride_sec,
             fs_in, channels, centering ("subtract"), offset (C, F), subcarriers,
             modality ("bfi")

--target-fs defaults to 50 Hz, not 100 as for CSI: the feedback arrives at about
20-80 frames/s, so 100 Hz would only interpolate, and doubles the size.
"""
import argparse
import csv
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import bfi_decode as bd
from preprocess_csi import clean_series, resample_uniform

OUT_SUFFIX = "_preprocessed.npz"
IN_DIRNAME, OUT_DIRNAME = "BFI_processed", "BFI_preprocessed"

DEFAULTS = dict(
    features="v",
    target_fs=50.0,         # Hz
    cutoff=20.0,            # Hz, low-pass (also capped at 0.4 x the input rate)
    window_sec=2.0,
    stride_sec=1.0,
    hampel_window=7,
    hampel_sigma=3.0,
    gap_sec=0.5,            # feedback pause that splits a recording
    min_rate=5.0,           # frames/s a segment needs to be used
    dtype="float32",
    compress=False,
)
MANIFEST_FIELDS = [
    "har", "file", "out", "status", "subject", "activity", "device", "day", "frames_in",
    "fs_in_hz", "segments", "segments_dropped", "channels", "windows", "message",
]


class SkipRecording(Exception):
    """Recording that is deliberately not processed."""


def features(angles, d, kind):
    """(N, S, A) quantised angles -> (N, C, S) float32 features and channel names."""
    nr, nc, pb, sb = int(d["nr"]), int(d["nc"]), int(d["phi_bits"]), int(d["psi_bits"])
    if kind == "v":
        v = bd.angles_to_v(angles, nr, nc, pb, sb)                    # (N, S, nr, nc)
        chans, names = [], []
        for c in range(nc):
            for r in range(nr):
                chans.append(v[..., r, c].real)
                names.append(f"re_v{r + 1}{c + 1}")
                if r < nr - 1:                                        # last row of a column is real
                    chans.append(v[..., r, c].imag)
                    names.append(f"im_v{r + 1}{c + 1}")
        return np.stack(chans, axis=1).astype(np.float32), names
    if kind == "angles":
        layout = bd.angle_layout(nr, nc)
        rad = bd.dequantize(angles, layout, pb, sb)
        chans, names = [], []
        for k, (kind_, r, c) in enumerate(layout):
            if kind_ == "phi":
                chans += [np.cos(rad[..., k]), np.sin(rad[..., k])]
                names += [f"cos_phi_{r}{c}", f"sin_phi_{r}{c}"]
            else:
                chans.append(rad[..., k])
                names.append(f"psi_{r}{c}")
        return np.stack(chans, axis=1).astype(np.float32), names
    raise ValueError(f"unknown --features {kind!r}")


def process_recording(x, t, cfg):
    """x: (N, C, S) features, t: (N,) seconds -> windows (n, C, T, S) and bookkeeping."""
    n, C, S = x.shape
    flat = x.reshape(n, C * S)
    dt = np.diff(t)
    bounds = [0, *(np.flatnonzero(dt > cfg["gap_sec"]) + 1), n]
    T = int(round(cfg["window_sec"] * cfg["target_fs"]))
    stride = max(1, int(round(cfg["stride_sec"] * cfg["target_fs"])))

    segs, dropped, rates = [], 0, []
    for a, b in zip(bounds[:-1], bounds[1:]):
        dur = t[b - 1] - t[a]
        rate = (b - a - 1) / dur if dur > 0 else 0.0
        if b - a < 10 or dur < cfg["window_sec"] or rate < cfg["min_rate"]:
            dropped += 1
            continue
        y = clean_series(flat[a:b], rate, cfg)
        y, grid = resample_uniform(y, t[a:b], cfg["target_fs"])
        segs.append((y, grid))
        rates.append(rate)
    if not segs:
        raise SkipRecording(f"no usable segment: {n} frames, none with >= {cfg['min_rate']:g} frames/s "
                            f"for {cfg['window_sec']:g} s without a > {cfg['gap_sec']:g} s pause")

    offset = np.median(np.concatenate([y for y, _ in segs]), axis=0)          # (C*S,)
    wins, starts, seg_ids = [], [], []
    for i, (y, grid) in enumerate(segs):
        y = y - offset
        st = np.arange(0, len(y) - T + 1, stride)
        if len(st) == 0:
            continue
        idx = st[:, None] + np.arange(T)
        w = y[idx].reshape(len(st), T, C, S).transpose(0, 2, 1, 3)           # (n, C, T, S)
        wins.append(w.astype(cfg["dtype"], copy=False))
        starts.append(grid[st])
        seg_ids.append(np.full(len(st), i, dtype=np.int32))
    if not wins:
        raise SkipRecording("segments too short for one window")
    return dict(windows=np.concatenate(wins), t_start=np.concatenate(starts).astype(np.float32),
                segment=np.concatenate(seg_ids), offset=offset.reshape(C, S).astype(np.float32),
                n_segments=len(segs), n_dropped=dropped, fs_in=float(np.median(rates)))


def windows_shape(path):
    """Shape of 'windows' in an .npz, read from its header without loading the data."""
    with zipfile.ZipFile(path) as z, z.open("windows.npy") as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        return read(f)[0]


def har_of(path: Path) -> str:
    return next((p for p in path.parts if re.fullmatch(r"HAR-\d+", p, re.I)), "")


def out_path_for(path: Path, in_root: Path, out_root, stem: str) -> Path:
    name = f"{stem}{OUT_SUFFIX}"
    if out_root is not None:
        return Path(out_root) / path.relative_to(in_root).parent / name
    parts = list(path.parent.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == IN_DIRNAME:
            parts[i] = OUT_DIRNAME
            return Path(*parts) / name
    raise ValueError(f"'{path}' is not inside a {IN_DIRNAME} folder; use --output")


def manifest_dir_for(out_path: Path) -> Path:
    for parent in out_path.parents:
        if parent.name == OUT_DIRNAME:
            return parent
    return out_path.parent


def process_file(args):
    path, in_root, out_root, cfg, overwrite = args
    path = Path(path)
    stem = path.stem[:-4] if path.stem.endswith("_bfi") else path.stem
    row = {k: "" for k in MANIFEST_FIELDS}
    row.update(har=har_of(path), file=str(path.relative_to(in_root)), status="failed")
    try:
        out_path = out_path_for(path, Path(in_root), out_root, stem)
        row["out"] = str(out_path)
        d = np.load(path)
        labels = {k: (str(d[k]) if d[k].dtype.kind in "US" else int(d[k]))
                  for k in ("subject", "activity_id", "day", "activity", "device")}
        row.update(subject=labels["subject"], activity=labels["activity"], device=labels["device"],
                   day=labels["day"], frames_in=len(d["ts"]))
        if labels["activity_id"] < 0:
            raise SkipRecording(f"activity '{labels['activity']}' is not in the A-T map")
        if out_path.exists() and not overwrite:
            row.update(status="skipped", message="output exists (use --overwrite)")
            try:                                   # keep the manifest complete: shape from the header only
                shape = windows_shape(out_path)
                row.update(windows=shape[0], channels=shape[1])
            except Exception as e:
                row["message"] += f"; existing file unreadable: {e}"
            return row

        x, names = features(d["angles"], d, cfg["features"])
        res = process_recording(x, d["ts"].astype(np.float64), cfg)
        del x
        saver = np.savez_compressed if cfg["compress"] else np.savez
        out_path.parent.mkdir(parents=True, exist_ok=True)
        saver(
            out_path,
            windows=res["windows"], t_start=res["t_start"],
            stream=np.zeros(len(res["t_start"]), dtype=np.uint16), segment=res["segment"],
            subject=np.int16(labels["subject"]), activity_id=np.int16(labels["activity_id"]),
            day=np.int16(labels["day"]), activity=np.array(labels["activity"]),
            device=np.array(labels["device"]), fs=np.float32(cfg["target_fs"]),
            window_sec=np.float32(cfg["window_sec"]), stride_sec=np.float32(cfg["stride_sec"]),
            fs_in=np.float32(res["fs_in"]), channels=np.array(names), centering=np.array("subtract"),
            offset=res["offset"], subcarriers=d["subcarriers"], modality=np.array("bfi"),
            features=np.array(cfg["features"]),
        )
        notes = []
        if res["n_dropped"]:
            notes.append(f"{res['n_dropped']} sparse/short segments dropped")
        if res["fs_in"] < cfg["target_fs"]:
            notes.append(f"input ~{res['fs_in']:.0f} frames/s < --target-fs: upsampled by interpolation")
        row.update(status="warning" if res["n_dropped"] else "ok", fs_in_hz=f"{res['fs_in']:.1f}",
                   segments=res["n_segments"], segments_dropped=res["n_dropped"], channels=len(names),
                   windows=len(res["windows"]), message="; ".join(notes))
    except SkipRecording as e:
        row.update(status="skipped", message=str(e))
    except Exception as e:
        row["message"] = f"{type(e).__name__}: {e}"
    return row


def batch_preprocess(input_dir, output_dir=None, num_workers=8, hars=None, overwrite=False, **overrides):
    cfg = {**DEFAULTS, **overrides}
    in_root = Path(input_dir)
    out_root = Path(output_dir) if output_dir else None
    files = sorted(p for p in in_root.rglob("*_bfi.npz")
                   if not any(part.startswith(".") for part in p.relative_to(in_root).parts))
    if hars:
        wanted = {h.lower() for h in hars}
        files = [p for p in files if wanted & {x.lower() for x in p.relative_to(in_root).parts}]
    if not files:
        print(f"No *_bfi.npz files found in {in_root}")
        return []
    print(f"Preprocessing {len(files)} BFI recordings -> '{cfg['features']}' windows of "
          f"{cfg['window_sec']:g} s at {cfg['target_fs']:g} Hz ({num_workers} workers)\n")

    rows, tags = [], {"ok": "OK     ", "warning": "WARNING", "failed": "FAILED ", "skipped": "SKIPPED"}
    tasks = [(str(p), str(in_root), out_root, cfg, overwrite) for p in files]
    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        futures = [ex.submit(process_file, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            rows.append(row)
            detail = (f"{row['windows']} windows x {row['channels']} ch, input ~{row['fs_in_hz']} frames/s"
                      if row["status"] in ("ok", "warning") else "")
            print(f"[{i}/{len(tasks)}] [{tags[row['status']]}] {row['file']} {detail} {row['message']}".rstrip())

    rows.sort(key=lambda r: r["file"])
    by_dir = {}
    for r in rows:
        if r["out"]:
            by_dir.setdefault(manifest_dir_for(Path(r["out"])), []).append(r)
    for d, rs in by_dir.items():
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "manifest.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
            w.writeheader()
            w.writerows(rs)
    counts = {s: sum(r["status"] == s for r in rows) for s in ("ok", "warning", "failed", "skipped")}
    print(f"\nDone: {counts['ok']} ok, {counts['warning']} with warnings, "
          f"{counts['failed']} failed, {counts['skipped']} skipped.")
    per = {}
    for r in rows:
        if r["windows"] != "" and str(r["subject"]) not in ("", "-1"):
            per[int(r["subject"])] = per.get(int(r["subject"]), 0) + int(r["windows"])
    if per:
        print("Windows per subject: " + ", ".join(f"P{s}: {n}" for s, n in sorted(per.items())))
    return rows


def main():
    D = DEFAULTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data", help="folder searched recursively for *_bfi.npz")
    ap.add_argument("--output", default=None, help="optional output root (default: BFI_preprocessed "
                                                   "next to each BFI_processed folder)")
    ap.add_argument("--har", nargs="*", default=None, help="only these folders, e.g. --har HAR-1 HAR-2")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--features", choices=["v", "angles"], default=D["features"])
    ap.add_argument("--target-fs", type=float, default=D["target_fs"])
    ap.add_argument("--cutoff", type=float, default=D["cutoff"])
    ap.add_argument("--window-sec", type=float, default=D["window_sec"])
    ap.add_argument("--stride-sec", type=float, default=D["stride_sec"])
    ap.add_argument("--hampel-window", type=int, default=D["hampel_window"], help="frames; 0 disables")
    ap.add_argument("--hampel-sigma", type=float, default=D["hampel_sigma"])
    ap.add_argument("--gap-sec", type=float, default=D["gap_sec"])
    ap.add_argument("--min-rate", type=float, default=D["min_rate"])
    ap.add_argument("--dtype", choices=["float32", "float16"], default=D["dtype"])
    ap.add_argument("--compress", action="store_true")
    a = ap.parse_args()
    batch_preprocess(a.input, a.output, num_workers=a.workers, hars=a.har, overwrite=a.overwrite,
                     features=a.features, target_fs=a.target_fs, cutoff=a.cutoff, window_sec=a.window_sec,
                     stride_sec=a.stride_sec, hampel_window=a.hampel_window, hampel_sigma=a.hampel_sigma,
                     gap_sec=a.gap_sec, min_rate=a.min_rate, dtype=a.dtype, compress=a.compress)


if __name__ == "__main__":
    main()
