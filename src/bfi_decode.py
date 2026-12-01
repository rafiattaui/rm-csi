# SPDX-License-Identifier: GPL-3.0-or-later
"""
Decode IEEE 802.11ac/ax compressed beamforming feedback (BFI) from packet captures:
beamforming feedback angles (BFAs) and the reconstructed V-matrices.

Derived from Wi-BFI (https://github.com/kfoysalhaque/Wi-BFI, commit 47ca7f8):
    Copyright (C) 2023 Khandaker Foysal Haque <haque.k@northeastern.edu>
    K. F. Haque, F. Meneghello, F. Restuccia, "Wi-BFI: Extracting the IEEE 802.11
    Beamforming Feedback Information from Commercial Wi-Fi Devices", WiNTECH '23,
    https://doi.org/10.1145/3615453.3616514
Modified for rm-csi, 2026. Changes from the original:
  * Frames are read with dpkt instead of pyshark/tshark, and every frame of a capture is
    decoded at once with numpy (bit unpacking and V reconstruction are vectorised).
  * Nc, Nr, bandwidth, codebook and SU/MU are read from each frame's MIMO Control field
    instead of being passed on the command line. Frames with a different setting are
    kept apart, not mis-decoded.
  * V is rebuilt for any Nr x Nc with the generic Givens-rotation form of the standard,
    instead of one hand-written case per antenna configuration.
  * The beamformee does not have to be given: by default it is the most frequent
    transmitter of feedback frames in the capture.
  * Frames too short for the announced feedback are counted and dropped
    (as in Wi-BFI's main_extract_batch.py).
The decoding itself (field offsets, LSB-first bit order, angle order, quantisation)
is unchanged. tools/verify_bfi_decode.py checks it against Wi-BFI's own outputs.

This program is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version. It is
distributed WITHOUT ANY WARRANTY; see third_party/Wi-BFI/LICENSE for the full text.
"""
from collections import Counter
from pathlib import Path

import dpkt
import numpy as np

# 802.11 management frames carrying the feedback: Action (0xd0) or Action No Ack (0xe0)
ACTION_FC = {0xD0, 0xE0}
CATEGORY = {21: "AC", 30: "AX"}          # VHT / HE action category; action 0 = compressed beamforming
CBF_ACTION = 0
MAC_HEADER = 24
LINKTYPE_IEEE802_11 = 105
LINKTYPE_RADIOTAP = 127
BW_MHZ = {0: 20, 1: 40, 2: 80, 3: 160}


def subcarrier_indices(standard: str, bw: int) -> np.ndarray:
    """Subcarriers reported in the feedback (no grouping), as in Wi-BFI's main.py."""
    if standard == "AC":
        if bw == 80:
            idx, skip = np.arange(-122, 123), [-104, -76, -40, -12, -1, 0, 1, 10, 38, 74, 102]
        elif bw == 40:
            idx, skip = np.arange(-58, 59), [-54, -26, -12, -1, 0, 1, 10, 24, 52]
        elif bw == 20:
            idx, skip = np.arange(-28, 29), [-21, -8, 0, 6, 21]
        else:
            raise ValueError(f"unsupported 802.11ac bandwidth {bw} MHz")
        return np.setdiff1d(idx, skip)
    if standard == "AX":
        if bw == 160:
            return np.setdiff1d(np.arange(-1012, 1013, 4), [-512, -8, -4, 0, 4, 8, 512])
        if bw == 80:
            return np.setdiff1d(np.arange(-500, 504, 4), [0])
        if bw == 40:
            return np.setdiff1d(np.arange(-244, 248, 4), [0])
        if bw == 20:
            neg = np.setdiff1d(np.arange(-122, 0, 2), np.arange(-118, -2, 4))
            pos = np.setdiff1d(np.arange(2, 124, 2), np.arange(6, 122, 4))
            return np.concatenate((neg, pos))
        raise ValueError(f"unsupported 802.11ax bandwidth {bw} MHz")
    raise ValueError(f"unknown standard {standard!r}")


def parse_mimo_control(standard: str, raw: bytes) -> dict:
    """VHT (3 bytes) or HE (5 bytes) MIMO Control field, little-endian."""
    m = int.from_bytes(raw, "little")
    out = dict(nc=(m & 7) + 1, nr=((m >> 3) & 7) + 1, bw=BW_MHZ[(m >> 6) & 3])
    if standard == "AC":
        out.update(grouping=(m >> 8) & 3, codebook=(m >> 10) & 1,
                   feedback="MU" if (m >> 11) & 1 else "SU", token=(m >> 18) & 0x3F)
    else:
        fb = (m >> 10) & 3
        out.update(grouping=(m >> 8) & 1, codebook=(m >> 9) & 1,
                   feedback={0: "SU", 1: "MU", 2: "CQI"}.get(fb, "?"), token=(m >> 30) & 0x3F)
    return out


def angle_bits(feedback: str, codebook: int):
    """(phi_bits, psi_bits) of the codebook."""
    psi = {("SU", 0): 2, ("SU", 1): 4, ("MU", 0): 5, ("MU", 1): 7}[(feedback, codebook)]
    return psi + 2, psi


def angle_layout(nr: int, nc: int):
    """
    Order of the angles per subcarrier: for each column i, phi_{i,i}..phi_{nr-1,i},
    then psi_{i+1,i}..psi_{nr,i}. Returns [(kind, row, col), ...] (1-based, as in the
    standard and in Wi-BFI's names, e.g. phi_11, phi_21, psi_21, psi_31 for 3x1).
    """
    layout = []
    for i in range(1, min(nc, nr - 1) + 1):
        layout += [("phi", r, i) for r in range(i, nr)]
        layout += [("psi", l, i) for l in range(i + 1, nr + 1)]
    return layout


def angle_names(nr: int, nc: int):
    return [f"{k}_{r}{c}" for k, r, c in angle_layout(nr, nc)]


def unpack_angles(payload: np.ndarray, n_sub: int, layout, phi_bits: int, psi_bits: int) -> np.ndarray:
    """
    payload: (N, n_bytes) uint8, the feedback bytes of N frames. Bits are read LSB first
    within each byte, and each angle's bits are LSB first, as in Wi-BFI.
    Returns quantised angles (N, n_sub, n_angles) uint16.
    """
    widths = [phi_bits if k == "phi" else psi_bits for k, _, _ in layout]
    per_sub = sum(widths)
    bits = np.unpackbits(payload, axis=1, bitorder="little")[:, :n_sub * per_sub]
    bits = bits.reshape(len(payload), n_sub, per_sub)
    out = np.empty((len(payload), n_sub, len(widths)), dtype=np.uint16)
    pos = 0
    for k, w in enumerate(widths):
        out[..., k] = bits[..., pos:pos + w].astype(np.uint16) @ (1 << np.arange(w, dtype=np.uint16))
        pos += w
    return out


def dequantize(angles: np.ndarray, layout, phi_bits: int, psi_bits: int) -> np.ndarray:
    """Quantised angles -> radians: phi = pi(1/2^b + k/2^(b-1)), psi = pi(1/2^(b+2) + k/2^(b+1))."""
    out = np.empty(angles.shape, dtype=np.float64)
    for k, (kind, _, _) in enumerate(layout):
        a = angles[..., k].astype(np.float64)
        if kind == "phi":
            out[..., k] = np.pi * (1 / 2 ** phi_bits + a / 2 ** (phi_bits - 1))
        else:
            out[..., k] = np.pi * (1 / 2 ** (psi_bits + 2) + a / 2 ** (psi_bits + 1))
    return out


def angles_to_v(angles: np.ndarray, nr: int, nc: int, phi_bits: int, psi_bits: int,
                dtype=np.complex64) -> np.ndarray:
    """
    Quantised angles (..., n_sub, n_angles) -> V (..., n_sub, nr, nc).
    V = prod_i [ D_i prod_{l>i} G_{l,i}^T ] x I_{nr x nc}, applied right to left as row
    operations (no matrix products), which is what Wi-BFI's vmatrices() computes.
    """
    layout = angle_layout(nr, nc)
    rad = dequantize(angles, layout, phi_bits, psi_bits)
    ops = []                                   # left-to-right factors of V
    for i in range(1, min(nc, nr - 1) + 1):
        ops.append(("D", i, [rad[..., k] for k, (kind, _, c) in enumerate(layout) if kind == "phi" and c == i]))
        ops += [("G", i, l, rad[..., k]) for k, (kind, l, c) in enumerate(layout) if kind == "psi" and c == i]
    x = np.zeros(angles.shape[:-1] + (nr, nc), dtype=np.complex128)
    for j in range(nc):
        x[..., j, j] = 1.0
    for op in reversed(ops):
        if op[0] == "D":                       # diag(1.., e^{j phi_{i,i}}, .., e^{j phi_{nr-1,i}}, 1)
            _, i, phis = op
            for r, phi in zip(range(i - 1, nr - 1), phis):
                x[..., r, :] *= np.exp(1j * phi)[..., None]
        else:                                  # G_{l,i}^T: rotation of rows i and l
            _, i, l, psi = op
            c, s = np.cos(psi)[..., None], np.sin(psi)[..., None]
            a, b = x[..., i - 1, :].copy(), x[..., l - 1, :].copy()
            x[..., i - 1, :] = c * a - s * b
            x[..., l - 1, :] = s * a + c * b
    return x.astype(dtype, copy=False)


# ---------------------------------------------------------------------------
# captures
# ---------------------------------------------------------------------------

def _reader(fh):
    head = fh.read(4)
    fh.seek(0)
    return dpkt.pcapng.Reader(fh) if head == b"\x0a\x0d\x0d\x0a" else dpkt.pcap.Reader(fh)


def _records(reader):
    """Iterate (ts, buf) and stop at a truncated/corrupt last block instead of raising."""
    it = iter(reader)
    while True:
        try:
            yield next(it)
        except StopIteration:
            return
        except (dpkt.UnpackError, dpkt.NeedData, ValueError) as e:
            reader.truncated = str(e) or type(e).__name__
            return


def read_feedback_frames(path, return_info=False):
    """
    All compressed-beamforming frames of a pcap/pcapng. Returns (frames, n_packets) with
    frames = list of (ts, standard, mac_frame_bytes), where mac_frame_bytes start at the
    802.11 header (radiotap removed). A capture cut off mid-block (e.g. a size-limited
    capture) is read up to the cut; with return_info=True a third value says so.
    """
    frames, n_packets = [], 0
    with open(path, "rb") as fh:
        r = _reader(fh)
        r.truncated = ""
        link = r.datalink()
        if link not in (LINKTYPE_RADIOTAP, LINKTYPE_IEEE802_11):
            raise ValueError(f"link type {link} is not 802.11 (105) or radiotap (127)")
        for ts, buf in _records(r):
            n_packets += 1
            fr = buf[int.from_bytes(buf[2:4], "little"):] if link == LINKTYPE_RADIOTAP else buf
            if (len(fr) > MAC_HEADER + 2 and fr[0] in ACTION_FC
                    and fr[MAC_HEADER] in CATEGORY and fr[MAC_HEADER + 1] == CBF_ACTION):
                frames.append((ts, CATEGORY[fr[MAC_HEADER]], fr))
    if return_info:
        return frames, n_packets, r.truncated
    return frames, n_packets


def mac_str(b: bytes) -> str:
    return ":".join(f"{x:02x}" for x in b)


def decode_capture(path, beamformee=None):
    """
    Decode the feedback of one beamformee in a capture.

    beamformee: MAC (transmitter of the feedback). None: the most frequent one.
    Frames of that beamformee whose MIMO Control differs from its most common setting
    (other Nc/Nr/bandwidth/codebook) are dropped and counted, so one array never mixes
    two formats.

    Returns a dict: angles (N, S, A) uint16, ts (N,) float64 seconds (absolute), seq_num,
    frag, token, snr_raw (N, Nc) int8, plus the format (standard, feedback, nc, nr, bw,
    codebook, phi_bits, psi_bits, subcarriers, angle_names), beamformee, beamformer, and
    the counts n_packets, n_feedback, n_other_sender, n_other_format, n_short, and
    truncated (non-empty if the capture ends in a cut-off block).
    """
    frames, n_packets, truncated = read_feedback_frames(path, return_info=True)
    if not frames:
        raise ValueError(f"no compressed beamforming frames among {n_packets} packets")
    senders = Counter(mac_str(fr[10:16]) for _, _, fr in frames)
    if beamformee is None:
        beamformee = senders.most_common(1)[0][0]
    beamformee = beamformee.lower()
    mine = [f for f in frames if mac_str(f[2][10:16]) == beamformee]
    if not mine:
        raise ValueError(f"no feedback from {beamformee}; transmitters found: {dict(senders)}")

    def mimo(std, fr):
        n = 3 if std == "AC" else 5
        return parse_mimo_control(std, bytes(fr[MAC_HEADER + 2:MAC_HEADER + 2 + n]))

    fields = ("nc", "nr", "bw", "grouping", "codebook", "feedback")
    parsed = [(f, mimo(f[1], f[2])) for f in mine]
    keys = [(f[1],) + tuple(m[k] for k in fields) for f, m in parsed]
    key = Counter(keys).most_common(1)[0][0]           # the beamformee's usual format (sounding token ignored)
    keep = [(f, m) for (f, m), k in zip(parsed, keys) if k == key]

    std = key[0]
    n_mc = 3 if std == "AC" else 5
    mc = keep[0][1]
    if mc["grouping"]:
        raise ValueError(f"subcarrier grouping {mc['grouping']} is not supported (Wi-BFI assumes none)")
    if mc["feedback"] not in ("SU", "MU"):
        raise ValueError(f"feedback type {mc['feedback']} carries no angles")
    nr, nc = mc["nr"], mc["nc"]
    phi_bits, psi_bits = angle_bits(mc["feedback"], mc["codebook"])
    layout = angle_layout(nr, nc)
    sub = subcarrier_indices(std, mc["bw"])
    per_sub = sum(phi_bits if k == "phi" else psi_bits for k, _, _ in layout)
    start = MAC_HEADER + 2 + n_mc + nc                  # after MIMO Control and the Nc average-SNR bytes
    n_bytes = -(-len(sub) * per_sub // 8)
    ok = [(f, m) for f, m in keep if len(f[2]) >= start + n_bytes]
    if not ok:
        raise ValueError(f"all {len(keep)} frames are shorter than the {start + n_bytes} B the feedback needs")
    tokens = np.array([m["token"] for _, m in ok], dtype=np.uint8)
    ok = [f for f, _ in ok]

    payload = np.frombuffer(b"".join(bytes(f[2][start:start + n_bytes]) for f in ok),
                            dtype=np.uint8).reshape(len(ok), n_bytes)
    seq_ctrl = np.array([int.from_bytes(f[2][22:24], "little") for f in ok], dtype=np.int32)
    snr = np.frombuffer(b"".join(bytes(f[2][start - nc:start]) for f in ok), dtype=np.int8).reshape(len(ok), nc)
    return dict(
        angles=unpack_angles(payload, len(sub), layout, phi_bits, psi_bits),
        ts=np.array([f[0] for f in ok], dtype=np.float64),
        seq_num=seq_ctrl >> 4, frag=(seq_ctrl & 0xF).astype(np.int8), token=tokens, snr_raw=snr,
        standard=std, feedback=mc["feedback"], nc=nc, nr=nr, bw=mc["bw"], codebook=mc["codebook"],
        phi_bits=phi_bits, psi_bits=psi_bits, subcarriers=sub, angle_names=angle_names(nr, nc),
        beamformee=beamformee, beamformer=mac_str(ok[0][2][4:10]),
        n_packets=n_packets, n_feedback=len(frames), n_other_sender=len(frames) - len(mine),
        n_other_format=len(mine) - len(keep), n_short=len(keep) - len(ok), truncated=truncated,
    )


def snr_db(snr_raw: np.ndarray) -> np.ndarray:
    """Average SNR field (signed 8 bit) -> dB: 22 + value/4, i.e. -10 dB ... 53.75 dB."""
    return 22.0 + snr_raw.astype(np.float32) / 4.0


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        d = decode_capture(Path(p))
        print(f"{p}: {d['angles'].shape} {d['standard']} {d['feedback']} {d['nr']}x{d['nc']} {d['bw']} MHz "
              f"from {d['beamformee']} ({', '.join(d['angle_names'])})")
