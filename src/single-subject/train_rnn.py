"""
Train a recurrent model (LSTM or GRU) for CSI-based activity recognition, within a
single subject, for comparison with the CNN in train_cnn.py.

Everything except the model is shared with train_cnn.py and imported from it: data
selection (--har, --receiver, --subjects/--per-subject), splits (--time-split, block,
--recording-split), train-only centring, normalisation, augmentation, early stopping
on val macro-F1, bf16 precision and the metrics. With the same options and --seed,
both scripts train and test on exactly the same windows, so the metrics are directly
comparable. Use --metrics-out to save them as JSON:

    uv run python src/single-subject/train_cnn.py --har 1,2 --receiver all --per-subject --time-split \
        --num-workers 4 --output checkpoints/kitchen_cnn.pt --metrics-out results/kitchen_cnn.json
    uv run python src/single-subject/train_rnn.py --har 1,2 --receiver all --per-subject --time-split \
        --num-workers 4 --output checkpoints/kitchen_rnn.pt --metrics-out results/kitchen_rnn.json

Model: each time step is one CSI frame (amplitude and phase of all 242 subcarriers,
2 x 242 = 484 values). A linear layer projects the frame to --proj features, a
(bi)directional multi-layer LSTM/GRU runs over the 200 frames of the window, and the
outputs are mean- and max-pooled over time before a linear classifier.

RNN-specific defaults: gradient clipping at 1.0 (--grad-clip). All other training
options keep the train_cnn.py defaults.
"""

import torch
from torch import nn

import train_cnn as base

N_CHANNELS = 2          # defaults for CSI (amplitude, phase); the scripts pass the real
N_SUBCARRIERS = 242     # input shape, taken from the data (e.g. BFI: 5 x 234)


class CSIRNN(nn.Module):
    """Frame projection -> stacked (bi)LSTM/GRU over time -> mean+max pooling -> linear."""

    def __init__(self, num_classes=base.NUM_CLASSES, cell="lstm", hidden=128, layers=2,
                 bidirectional=True, proj=128, dropout=0.3,
                 in_channels=N_CHANNELS, n_subcarriers=N_SUBCARRIERS):
        super().__init__()
        self.in_features = in_channels * n_subcarriers
        self.frame = nn.Sequential(
            nn.Linear(self.in_features, proj),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(proj, hidden, num_layers=layers, batch_first=True,
                           bidirectional=bidirectional, dropout=dropout if layers > 1 else 0.0)
        out = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * out, num_classes))
        self._initialize_weights(cell)

    def _initialize_weights(self, cell):
        for name, p in self.rnn.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
                if cell == "lstm":                       # forget-gate bias 1: remember by default
                    n = p.numel() // 4
                    p.data[n:2 * n].fill_(1.0)

    def forward(self, x):                                # x: (B, C, T, F)
        b, c, t, f = x.shape
        if c * f != self.in_features:
            raise ValueError(f"expected {self.in_features} values per frame (C x F), got {c} x {f}")
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)  # (B, T, C*F): one frame per time step
        h, _ = self.rnn(self.frame(x))                   # (B, T, hidden * directions)
        z = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=1)
        return self.head(z)


def build_rnn(args):
    return CSIRNN(num_classes=base.NUM_CLASSES, cell=args.cell, hidden=args.hidden, layers=args.layers,
                  bidirectional=args.bidirectional, proj=args.proj, dropout=args.dropout,
                  in_channels=args.in_channels, n_subcarriers=args.n_subcarriers)


def build_parser():
    parser = base.build_parser(description="Train an LSTM/GRU on CSI windows (single subject).",
                               default_output="checkpoints/csi_rnn.pt")
    g = parser.add_argument_group("RNN model")
    g.add_argument("--cell", choices=["lstm", "gru"], default="lstm")
    g.add_argument("--hidden", type=int, default=128, help="Hidden units per direction.")
    g.add_argument("--layers", type=int, default=2)
    g.add_argument("--proj", type=int, default=128, help="Features per frame fed to the RNN.")
    g.add_argument("--unidirectional", dest="bidirectional", action="store_false",
                   help="Run the RNN forward in time only (default: bidirectional).")
    parser.set_defaults(grad_clip=1.0)
    return parser


if __name__ == "__main__":
    base.main(build_model=build_rnn, parser=build_parser(), model_name="rnn")
