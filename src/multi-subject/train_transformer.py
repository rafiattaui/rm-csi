"""Train a Transformer on the multi-subject recordings (HAR 10-12).

    uv run python src/multi-subject/train_transformer.py --modality bfi --receiver all --time-split \\
        --num-workers 4 --epochs 150 --output checkpoints/multi_bfi_transformer.pt \\
        --metrics-out results/multi_bfi_transformer.json
"""

import train_cnn as base  # the multi-subject train_cnn.py in this folder

single = base.load_single_subject("train_transformer", "train_transformer.py")

build_transformer = single.build_transformer
build_parser = single.build_parser

if __name__ == "__main__":
    base.main(build_model=build_transformer, parser=build_parser(), model_name="transformer")
