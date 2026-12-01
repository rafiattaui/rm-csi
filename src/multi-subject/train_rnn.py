"""
Train a recurrent model (LSTM or GRU) on the multi-subject recordings (HAR 10-12).

Multi-subject counterpart of src/single-subject/train_rnn.py: the model and its options
(--cell, --hidden, --layers, --proj, --unidirectional; gradient clipping at 1.0) come
from that file unchanged, and data selection, splits, training and metrics come from
train_cnn.py in this folder. See train_cnn.py here for the data selection.

    uv run python src/multi-subject/train_rnn.py --modality bfi --receiver all --time-split \\
        --num-workers 4 --epochs 150 --output checkpoints/multi_bfi_rnn.pt \\
        --metrics-out results/multi_bfi_rnn.json
"""

import train_cnn as base          # the multi-subject train_cnn.py in this folder

single = base.load_single_subject("train_rnn", "train_rnn.py")

build_rnn = single.build_rnn
build_parser = single.build_parser

if __name__ == "__main__":
    base.main(build_model=build_rnn, parser=build_parser(), model_name="rnn")
