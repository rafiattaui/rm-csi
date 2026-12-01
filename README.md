# rm-csi

Wi-Fi human activity recognition (20 activities, A–T) from CSI and BFI on the
[CSI-BFI-HAR dataset](https://huggingface.co/datasets/foysalhaque/CSI-BFI-HAR-Dataset),
with CNN, RNN (LSTM) and Transformer models.

## Setup

```bash
uv sync
export HF_TOKEN=...          # Hugging Face token, only needed to download the data
```

## Pipeline

```bash
uv run python src/download_data.py     # raw captures      -> data/HAR-*/CSI/, data/HAR-*/BFI/
uv run python src/extract_csi.py       # pcap   -> CSI      -> data/HAR-*/CSI_processed/
uv run python src/preprocess_csi.py    # CSI    -> windows  -> data/HAR-*/CSI_preprocessed/
uv run python src/extract_bfi.py       # pcapng -> BFI      -> data/HAR-*/BFI_processed/
uv run python src/preprocess_bfi.py    # BFI    -> windows  -> data/HAR-*/BFI_preprocessed/
```

Each window covers 2 s, with a 1 s stride:

| Modality | Window shape (channels, time, subcarriers) |
|---|---|
| CSI | (2, 200, 242): amplitude and phase at 100 Hz |
| BFI | (5, 100, 234): V-matrix real/imaginary parts at 50 Hz |

## Training and evaluation

| Setup | Scripts | Data | Models |
|---|---|---|---|
| Single-subject | `src/single-subject/train_{cnn,rnn,transformer}.py` | HAR 1–6 | One per subject (P1–P3) |
| Multi-subject | `src/multi-subject/train_{cnn,rnn,transformer}.py` | HAR 10, 11, 12 (three people at once) | One for all the data |

The multi-subject setup leaves out HAR 7–9. HAR-7 and HAR-8 are copies of HAR-9 and HAR-10, and HAR-9 is excluded by choice.

```bash
T="--modality bfi --receiver all --time-split --num-workers 4 --epochs 150"   # or --modality csi

# single-subject (one model per subject)
uv run python src/single-subject/train_cnn.py --har 1-6 --per-subject $T \
    --output checkpoints/single_bfi_cnn.pt --metrics-out results/single_bfi_cnn.json

# multi-subject (one model)
uv run python src/multi-subject/train_cnn.py $T \
    --output checkpoints/multi_bfi_cnn.pt --metrics-out results/multi_bfi_cnn.json
```

To run the RNN or Transformer, replace `train_cnn.py` with `train_rnn.py` or `train_transformer.py`; the options are the same.

To queue several runs overnight, start them in `tmux` and chain them with `;`. Run only one at a time: a full run can use about 30 GB of RAM.

**Method:**
- **Split (`--time-split`):** inside every recording, the first 70% of windows train, the next 15% validate and the last 15% test, with a 1-window gap at each boundary.
- **No test statistics reach the model:** re-centring and normalisation use the training windows only.
- **Training:** AdamW, with early stopping on validation macro-F1 (patience 12). The best checkpoint is evaluated once on the test set.

**Output (`--metrics-out`):** a JSON file with accuracy, macro-F1 and log-loss (chance level ln 20 ≈ 3.00), plus per-receiver results, per-class recall and the confusion matrix.
- **Single-subject:** the summary is mean ± std over P1–P3.
- **Multi-subject:** the summary is a single run.

## Layout

```
src/                    download, extraction, preprocessing (CSI and BFI)
src/single-subject/     training: single-subject models
src/multi-subject/      training: multi-subject models (reuses single-subject code)
third_party/Wi-BFI/     Wi-BFI reference code and licence
results/                metrics JSON        checkpoints/   model weights (not tracked)
```

## Licence

`src/bfi_decode.py` is adapted from [Wi-BFI](https://github.com/kfoysalhaque/Wi-BFI) (GPL-3.0-or-later).
That licence also covers `extract_bfi.py`, `preprocess_bfi.py` and `verify_bfi_decode.py`. See `third_party/Wi-BFI/`.
