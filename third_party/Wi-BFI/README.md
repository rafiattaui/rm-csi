# Wi-BFI (third-party)

**Source:** <https://github.com/kfoysalhaque/Wi-BFI>, commit `47ca7f842d6efdff2f83b981a7c119327e8dc2d6` (2026-05-16)<br>
**Copyright:** (C) 2023 Khandaker Foysal Haque <haque.k@northeastern.edu><br>
**License:** GNU General Public License v3.0 or later. The full text is in [`LICENSE`](LICENSE), copied verbatim from the repository.

Wi-BFI extracts the IEEE 802.11ac/ax beamforming feedback angles (BFAs) from captured
compressed-beamforming frames and rebuilds the beamforming feedback matrices (V). The
CSI-BFI-HAR dataset's BFI data was extracted with it.

## What is here

[`reference/`](reference/) holds these Wi-BFI files, **unmodified**. They are used as the reference
implementation by `src/verify_bfi_decode.py`:

| File | Content |
|---|---|
| `main.py` | frame parsing (field offsets, codebook, bit order); needs pyshark + tshark, so it isn't run here |
| `bfi_angles.py` | bit string → quantised angles |
| `vmatrices.py` | quantised angles → V-matrix, one case per antenna configuration |
| `utils.py` | hex helpers |

The sample traces, `bfa/` and `vmatrix/` from the Wi-BFI repository aren't copied (136 MB).
Clone the repository to run the comparison against them.

## Derived code in this project

[`src/bfi_decode.py`](../../src/bfi_decode.py) is a modified port of `main.py`, `bfi_angles.py` and
`vmatrices.py`. Its header lists the changes. It is GPL-3.0-or-later, and so are the scripts
that build on it:
- `src/extract_bfi.py`
- `src/preprocess_bfi.py`
- `src/verify_bfi_decode.py`

The decoding is checked against Wi-BFI (`uv run python src/verify_bfi_decode.py --wibfi <clone>`):
- **802.11ac MU 3×1 80 MHz** (this dataset's format), **AC SU 3×1 40 MHz**, **AX SU 4×2 80 MHz** and **AX SU 4×2 160 MHz**:
  the angles are identical to Wi-BFI's published `bfa/*.npy`.
- V agrees with Wi-BFI's `vmatrices()` to within 1e-15.
- On this dataset's own captures (M1, M2, M3), the angles and V are identical to the vendored functions.
- For the two AX samples, Wi-BFI's published `vmatrix/*.npy` files don't match Wi-BFI's own
  `vmatrices()` applied to its own published angles. They appear to come from an earlier
  version of that code, so the check uses `vmatrices()` instead.

## Licence note for this repository

GPL-3.0 code is included and modified here. If you distribute this repository, or a program
built from these files, the files above have to stay under GPL-3.0, with this notice and
the licence text. In practice the combined work is then distributed under GPL-3.0 as well.
The CSI-BFI-HAR dataset is itself published under GPL-3.0.

## Citation

If you use the BFI part, cite Wi-BFI. This entry is copied verbatim from the Wi-BFI README:

```bibtex
@inproceedings{10.1145/3615453.3616514,
author = {Haque, Khandaker Foysal and Meneghello, Francesca and Restuccia, Francesco},
title = {Wi-BFI: Extracting the IEEE 802.11 Beamforming Feedback Information from Commercial Wi-Fi Devices},
year = {2023},
isbn = {9798400703409},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3615453.3616514},
doi = {10.1145/3615453.3616514},
pages = {104–111},
numpages = {8},
keywords = {compressed beamforming feedback, beamforming, Wi-Fi, multiple-input multiple-output (MIMO)},
location = {Madrid, Spain},
series = {WiNTECH '23}
}
```
