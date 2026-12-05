"""Train an LSTM/GRU on the multi-subject recordings (HAR 10-12).

    uv run python src/multi-subject/train_rnn.py --modality bfi --receiver all --time-split \\
        --num-workers 4 --epochs 150 --output checkpoints/multi_bfi_rnn.pt \\
        --metrics-out results/multi_bfi_rnn.json
"""

import train_cnn as base  # the multi-subject train_cnn.py in this folder

single = base.load_single_subject("train_rnn", "train_rnn.py")

build_rnn = single.build_rnn
build_parser = single.build_parser

if __name__ == "__main__":
    base.main(build_model=build_rnn, parser=build_parser(), model_name="rnn")
