# SPDX-License-Identifier: GPL-3.0-or-later
"""
Check src/bfi_decode.py against Wi-BFI (third_party/Wi-BFI), two ways:

1. Wi-BFI's published outputs. The Wi-BFI repository ships sample traces with the
   angles (bfa/*.npy) and V-matrices (vmatrix/*.npy) its main.py produced. We decode the
   same traces and require identical angles, and V identical to what Wi-BFI's vmatrices()
   computes from those angles. The published V files are only compared for information:
   for the 802.11ax 4x2 samples they do not match Wi-BFI's current vmatrices() run on its
   own published angles (they come from an older version of that code). Needs a clone:
       git clone https://github.com/kfoysalhaque/Wi-BFI /path/to/Wi-BFI
       uv run python src/verify_bfi_decode.py --wibfi /path/to/Wi-BFI

2. Wi-BFI's own functions on our data. For a few frames of every receiver in data/,
   the angles are rebuilt with the vendored bfi_angles() (string-based bit parsing, as in
   main.py) and the V-matrices with the vendored vmatrices(), then compared with ours.
"""
import argparse
import sys
from pathlib import Path
from textwrap import wrap

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "Wi-BFI" / "reference"))

import bfi_decode as bd                                   # noqa: E402
from bfi_angles import bfi_angles as ref_bfi_angles       # noqa: E402  (vendored, unmodified)
from utils import hex2dec                                 # noqa: E402
from vmatrices import vmatrices as ref_vmatrices          # noqa: E402

# trace, beamformee MAC (None = most frequent sender), angles file, V file. The 11ac SU 40 MHz
# trace holds feedback from three beamformees; Wi-BFI's outputs are for b0:b9:8a:63:55:9c.
SAMPLES = [
    ("traces/11ac_MU_3x1_80.pcapng", "b0:b9:8a:63:55:9c", "bfa/bfa_ac_mu_3x1_80.npy", "vmatrix/V_ac_mu_3x1_80.npy"),
    ("traces/11ac_SU_3x1_40.pcapng", "b0:b9:8a:63:55:9c", "bfa/bfa_ac_su_3x1_40.npy", "vmatrix/V_ac_su_3x1_40.npy"),
    ("traces/11ax_SU_4x2_80.pcapng", None, "bfa/bfa_ax_su_4x2_80.npy", "vmatrix/V_ax_su_4x2_80.npy"),
    ("traces/11ax_SU_4x2_160.pcapng", "20:c1:9b:fe:4f:ed", "bfa/bfa_ax_su_4x2_160.npy", "vmatrix/V_ax_su_4x2_160.npy"),
]


def check_published(wibfi: Path) -> bool:
    ok = True
    for trace, mac, bfa, vm in SAMPLES:
        if not (wibfi / trace).exists():
            print(f"  [missing] {trace}")
            ok = False
            continue
        ref_a, pub_v = np.load(wibfi / bfa), np.load(wibfi / vm)
        d = bd.decode_capture(wibfi / trace, beamformee=mac)
        n = len(ref_a)
        a = d["angles"][:n].astype(np.int64)
        same_a = a.shape == ref_a.shape and np.array_equal(a, ref_a)
        v = bd.angles_to_v(d["angles"][:n], d["nr"], d["nc"], d["phi_bits"], d["psi_bits"], np.complex128)
        config, n_sub = f"{d['nr']}x{d['nc']}", ref_a.shape[1]
        ref_v = np.stack([ref_vmatrices(x, d["phi_bits"], d["psi_bits"], n_sub, d["nr"], d["nc"], config)
                          for x in ref_a])
        err_ref = float(np.abs(v - ref_v).max())
        err_pub = float(np.abs(v - pub_v).max()) if v.shape == pub_v.shape else float("nan")
        good = same_a and err_ref < 1e-9
        ok &= good
        print(f"  [{'OK' if good else 'FAIL'}] {trace}: {d['standard']} {d['feedback']} {config} "
              f"{d['bw']} MHz, {n} frames{' (capture truncated)' if d['truncated'] else ''} | "
              f"angles {a.shape} identical={same_a} | V vs vmatrices() {err_ref:.1e} "
              f"| vs published V file {err_pub:.1e}")
    return ok


def wibfi_angles_from_frame(fr: bytes, start: int, n_sub: int, order_bits):
    """Wi-BFI main.py's parsing: hex -> per-byte reversed bit strings -> chunks -> bfi_angles()."""
    hexs = bytes(fr[start:-4]).hex()                      # main.py drops the 4-byte FCS
    bits = "".join(format(hex2dec(h), "08b")[::-1] for h in wrap(hexs, 2))
    tot = sum(order_bits)
    chunks = np.array(wrap(bits[:tot * n_sub], tot))
    return ref_bfi_angles(chunks, True, n_sub, order_bits)


def check_dataset(data: Path, per_file: int = 5) -> bool:
    files = []
    for dev in ("M1", "M2", "M3"):
        hits = sorted(data.glob(f"HAR-*/BFI/{dev}/*.pcapng"))
        files += hits[:1]
    if not files:
        print(f"  [skip] no BFI pcapng files under {data}")
        return True
    ok = True
    for f in files:
        d = bd.decode_capture(f)
        frames, _ = bd.read_feedback_frames(f)
        frames = [fr for _, _, fr in frames if bd.mac_str(fr[10:16]) == d["beamformee"]][:per_file]
        layout = bd.angle_layout(d["nr"], d["nc"])
        order_bits = [d["phi_bits"] if k == "phi" else d["psi_bits"] for k, _, _ in layout]
        start = bd.MAC_HEADER + 2 + (3 if d["standard"] == "AC" else 5) + d["nc"]
        config = f"{d['nr']}x{d['nc']}"
        n_sub = len(d["subcarriers"])
        worst_a, worst_v = 0, 0.0
        for k, fr in enumerate(frames):
            ref_a = wibfi_angles_from_frame(fr, start, n_sub, order_bits)
            ref_v = ref_vmatrices(ref_a, d["phi_bits"], d["psi_bits"], n_sub, d["nr"], d["nc"], config)
            ours_v = bd.angles_to_v(d["angles"][k], d["nr"], d["nc"], d["phi_bits"], d["psi_bits"], np.complex128)
            worst_a = max(worst_a, int(np.abs(ref_a - d["angles"][k].astype(int)).max()))
            worst_v = max(worst_v, float(np.abs(ref_v - ours_v).max()))
        good = worst_a == 0 and worst_v < 1e-9
        ok &= good
        print(f"  [{'OK' if good else 'FAIL'}] {f.relative_to(data)}: {config} {d['bw']} MHz {d['feedback']}, "
              f"{len(frames)} frames | max angle diff {worst_a} | max V diff {worst_v:.1e}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wibfi", type=Path, default=None, help="clone of github.com/kfoysalhaque/Wi-BFI")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    a = ap.parse_args()
    ok = True
    if a.wibfi:
        print("1. Against Wi-BFI's published sample outputs")
        ok &= check_published(a.wibfi)
    else:
        print("1. Skipped (pass --wibfi /path/to/Wi-BFI to compare with its published outputs)")
    print("2. Against the vendored Wi-BFI functions, on data/")
    ok &= check_dataset(a.data)
    print("ALL OK" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
