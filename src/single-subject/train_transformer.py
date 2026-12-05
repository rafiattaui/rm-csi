"""Train a Transformer within a single subject (data, splits and metrics from train_cnn.py).

    uv run python src/single-subject/train_transformer.py --modality bfi --har 1-6 --receiver all \\
        --per-subject --time-split --num-workers 4 --epochs 150 \\
        --output checkpoints/single_bfi_transformer.pt --metrics-out results/single_bfi_transformer.json
"""

import torch
from torch import nn

import train_cnn as base

N_CHANNELS = 2  # defaults for CSI (amplitude, phase); the scripts pass the real
N_SUBCARRIERS = 242  # input shape, taken from the data (e.g. BFI: 5 x 234)
WINDOW_FRAMES = 200  # CSI: 2 s at 100 Hz (BFI default: 100)


class CSITransformer(nn.Module):
    """Time patches -> linear embedding + positions + [CLS] -> pre-norm encoder -> linear."""

    def __init__(
        self,
        num_classes=base.NUM_CLASSES,
        d_model=128,
        heads=4,
        layers=4,
        ff_mult=2,
        patch=4,
        dropout=0.1,
        in_channels=N_CHANNELS,
        n_subcarriers=N_SUBCARRIERS,
        max_frames=WINDOW_FRAMES,
    ):
        super().__init__()
        if d_model % heads:
            raise ValueError(f"--d-model ({d_model}) must be divisible by --heads ({heads})")
        self.patch = patch
        self.frame_features = in_channels * n_subcarriers
        self.max_tokens = -(-max_frames // patch)  # ceil
        self.embed = nn.Sequential(
            nn.LayerNorm(patch * self.frame_features),
            nn.Linear(patch * self.frame_features, d_model),
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, self.max_tokens + 1, d_model))
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model,
            heads,
            dim_feedforward=ff_mult * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d_model, num_classes))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x):  # x: (B, C, T, F)
        b, c, t, f = x.shape
        if c * f != self.frame_features:
            raise ValueError(f"expected {self.frame_features} values per frame (C x F), got {c} x {f}")
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)  # (B, T, C*F): one frame per step
        if t % self.patch:  # pad the last patch with zeros
            x = nn.functional.pad(x, (0, 0, 0, self.patch - t % self.patch))
        n = x.shape[1] // self.patch
        if n > self.max_tokens:
            raise ValueError(
                f"window of {t} frames is longer than the {self.max_tokens * self.patch} supported"
            )
        x = self.embed(x.reshape(b, n, self.patch * c * f))  # (B, N, D)
        x = torch.cat([self.cls.expand(b, -1, -1), x], dim=1) + self.pos[:, : n + 1]
        h = self.encoder(self.drop(x))
        z = torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1)
        return self.head(z)


def build_transformer(args):
    return CSITransformer(
        num_classes=base.NUM_CLASSES,
        d_model=args.d_model,
        heads=args.heads,
        layers=args.layers,
        ff_mult=args.ff_mult,
        patch=args.patch,
        dropout=args.dropout,
        in_channels=args.in_channels,
        n_subcarriers=args.n_subcarriers,
        max_frames=args.window_frames,
    )


def build_parser():
    parser = base.build_parser(
        description="Train a Transformer encoder on CSI windows (single subject).",
        default_output="checkpoints/csi_transformer.pt",
    )
    g = parser.add_argument_group("Transformer model")
    g.add_argument("--d-model", type=int, default=128, help="Token width.")
    g.add_argument("--heads", type=int, default=4, help="Attention heads (must divide --d-model).")
    g.add_argument("--layers", type=int, default=4, help="Encoder layers.")
    g.add_argument("--ff-mult", type=int, default=2, help="Feed-forward width as a multiple of --d-model.")
    g.add_argument("--patch", type=int, default=4, help="Frames per token (4 -> 50 tokens of 40 ms).")
    g.add_argument(
        "--warmup-epochs", type=float, default=2.0, help="Linear LR warm-up length in epochs (0 = off)."
    )
    parser.set_defaults(lr=5e-4, dropout=0.1, grad_clip=1.0)
    return parser


if __name__ == "__main__":
    base.main(build_model=build_transformer, parser=build_parser(), model_name="transformer")
