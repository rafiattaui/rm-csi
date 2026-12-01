"""
Train a CNN for Wi-Fi activity recognition, within a single subject.
Expected input: *_preprocessed.npz files produced by preprocess_csi.py (CSI, the
default) or preprocess_bfi.py (beamforming feedback, --modality bfi); keys: windows
[N, C, T, F], subject, activity_id. The input shape (C, T, F) is taken from the data.
Each sample is one window from one receiver; recordings from several receivers can be
pooled (--receiver all).

Data selection:
  - --har 1,3,5 --receiver M1   HAR-1/3/5 under --data-dir (default data/), receiver M1 only
  - --data-dir data/HAR-3/CSI_preprocessed/M1   one folder, as before
  - --har 1-6 --receiver all    pool every receiver (LoS M1/M2 and NLoS M3) in one model
  Several receivers in one selection is an error unless --receiver says which.
  When pooled, the recordings of one performance (same HAR, subject, activity) on
  different receivers get the SAME split (same blocks / same time boundary / same
  side of a recording split), so a moment trained on M1 is never tested on M2.
  Multi-subject recordings (subject -1, HAR-9..12) are always skipped.

Subject selection:
  - --subjects 1        train/val/test on subject P1 only (single-subject model)
  - --per-subject       train one model per subject found and print a summary table
  - (neither)           every subject pooled into one model

Split modes:
  - default: within-recording block split (every recording in train, val and test)
  - --time-split: forward-in-time split inside every recording
  - --recording-split: whole recordings held out
  - --test-subjects 5 [--val-subjects 4]: subject-held-out split (cross-subject)

Train-only centring (block / time split): preprocess_csi.py centres every subcarrier
on the median of the WHOLE recording, test part included. With within-recording
splits that leaks test statistics into training. By default this script re-centres
each recording (per stream) on the median of its TRAIN windows only, and applies
that to its val/test windows. This is exact and needs no re-preprocessing:
    amplitude: (w + 1) / median_train(w + 1) - 1     phase: w - median_train(w)
--no-train-centering restores the old behaviour.
"""

import argparse
import copy
import random
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

NUM_CLASSES = 20


class CSIWindowDataset(Dataset):
    """Loads preprocessed CSI windows (one receiver per window, any number of receivers)."""

    def __init__(self, root, activities=None, subjects=None, receiver=None, samples=None, cache_recordings=2, is_train=False, channel=0, use_both_channels=True, demean=False, cache=None):
        # root: one folder or a list of folders, each searched recursively
        self.roots = [Path(r) for r in ([root] if isinstance(root, (str, Path)) else root)]
        if cache is not None:          # dict shared with other datasets over the same recordings
            self._cache = cache
        self.root = ", ".join(str(r) for r in self.roots)
        # None: one receiver expected (error if several), "all": any, else a set like {"M1", "M3"}
        if isinstance(receiver, str) and receiver.strip().lower() != "all":
            receiver = {r.strip().upper() for r in receiver.split(",") if r.strip()}
        elif isinstance(receiver, str):
            receiver = "all"
        self.receiver = receiver
        self.demean = demean   # subtract each window's time-mean: keeps motion, drops the static level
        self.cache_recordings = max(0, int(cache_recordings))
        self.normalization = None
        self.is_train = is_train
        self.channel = int(channel)
        self.use_both_channels = use_both_channels   # True: every channel in the file (CSI: amplitude + phase)
        # stored channel index of each returned channel (None = all, in order)
        self.channel_ids = None if use_both_channels else [self.channel]

        if samples is not None:
            self.samples = samples
        else:
            self.activity_filter = None if activities is None else {int(a) for a in activities}
            self.subject_filter = None if subjects is None else {int(s) for s in subjects}
            self.samples = self._scan_files()

        if not self.samples:
            raise ValueError(f"No matching windows found in {self.root}")

        self.cumulative = np.cumsum([s["n_windows"] for s in self.samples])
        self.total_windows = int(self.cumulative[-1])

    def _scan_files(self):
        found, n_multi = [], 0
        for path in sorted(p for r in self.roots for p in r.rglob("*_preprocessed.npz")):
            with np.load(path, allow_pickle=False) as d:
                subject = int(d["subject"])
                activity_id = int(d["activity_id"])
                receiver = str(d["device"]) if "device" in d.files else ""
                if subject < 0:                  # multi-subject recording: no single subject to assign
                    n_multi += 1
                    continue
                if isinstance(self.receiver, set) and receiver not in self.receiver:
                    continue
                if self.subject_filter is not None and subject not in self.subject_filter:
                    continue
                if self.activity_filter is not None and activity_id not in self.activity_filter:
                    continue
            n_windows = windows_count(path)
            if n_windows == 0:
                continue

            found.append({
                "path": path,
                "subject": subject,
                "activity_id": activity_id,
                "receiver": receiver,
                "har": har_number(path),
                "n_windows": n_windows,
            })
        if n_multi:
            print(f"Skipped {n_multi} multi-subject recordings (no subject id)")
        receivers = sorted({s["receiver"] for s in found})
        if self.receiver is None and len(receivers) > 1:
            raise ValueError(f"Recordings from several receivers {receivers} were found; "
                             "pick one with --receiver (e.g. --receiver M1), or pool them with --receiver all")
        return found

    def __len__(self):
        return self.total_windows

    def preload(self):
        """
        Load every recording into the cache now, in the main process. DataLoader workers
        forked afterwards share these arrays (copy-on-write) instead of each loading its
        own copy, and train/val/test share one cache when built with the same `cache`.
        """
        if not hasattr(self, "_cache"):
            self._cache = {}
        paths = list(dict.fromkeys(str(s["path"]) for s in self.samples))
        items = paths if tqdm is None else tqdm(paths, desc="Loading recordings", leave=False)
        for p in items:
            self._load(p)

    def _load(self, path):
        key = str(path)
        cache = self._cache
        if key not in cache:
            with np.load(path, allow_pickle=False) as d:
                cache[key] = d["windows"].astype(np.float32, copy=True)
        return cache[key]

    def __getitem__(self, index):
        file_idx = int(np.searchsorted(self.cumulative, index, side="right"))
        prev = 0 if file_idx == 0 else int(self.cumulative[file_idx - 1])
        local_idx = index - prev
        sample = self.samples[file_idx]
        if sample.get("idx") is not None:          # window-level split: map to the real window index
            local_idx = int(sample["idx"][local_idx])

        if not hasattr(self, "_cache"):
            self._cache = {}

        windows = self._load(sample["path"])

        chans = slice(None) if self.use_both_channels else slice(self.channel, self.channel + 1)
        xn = windows[local_idx:local_idx + 1, chans].copy()       # (1, C, T, F)
        if sample.get("center") is not None:                      # train-only centring
            apply_centering(xn, sample["center"], np.array([local_idx]), self.channel_ids)
        x = torch.from_numpy(xn[0])                               # (C, T, F)

        if self.cache_recordings > 0 and len(self._cache) > self.cache_recordings:
            self._cache.pop(next(iter(self._cache)))

        if self.demean:
            x = x - x.mean(dim=1, keepdim=True)   # (C, T, F): remove mean over time per subcarrier

        if self.normalization is not None:
            mean, std = self.normalization  # Shapes: (1, C, 1, F)
            # Squeezing dim 0 gives (C, 1, F), which broadcasts over (C, T, F)
            x = (x - mean.squeeze(0)) / std.squeeze(0)

        if self.is_train:
            # Data augmentations
            if random.random() < 0.5:
                x += torch.randn_like(x) * 0.05
            if random.random() < 0.5:
                t_idx = random.randint(0, max(0, x.shape[1] - 15))
                x[:, t_idx:t_idx + 15, :] = 0
            if random.random() < 0.5:
                f_idx = random.randint(0, max(0, x.shape[2] - 20))
                x[:, :, f_idx:f_idx + 20] = 0

        y = torch.tensor(sample["activity_id"], dtype=torch.long)
        return x, y


def windows_shape(path):
    """Shape of 'windows' in a *_preprocessed.npz, read from the .npy header only (no data)."""
    with zipfile.ZipFile(path) as z, z.open("windows.npy") as f:
        version = np.lib.format.read_magic(f)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, _ = reader(f)
    return tuple(int(v) for v in shape)


def windows_count(path):
    return windows_shape(path)[0]


def conv_block(in_ch, out_ch, pool=True):
    layers = [
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class CSICNN(nn.Module):
    """CNN on one receiver's window: three conv blocks, frequency pooling, temporal conv, linear classifier."""

    def __init__(self, num_classes=NUM_CLASSES, dropout=0.3, width=32, in_channels=2):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(in_channels, width),            # (B, w,  T/2, F/2)
            conv_block(width, width * 4),              # (B, 4w, T/4, F/4)
            conv_block(width * 4, width * 8, pool=False),
        )
        self.pool = nn.AdaptiveAvgPool2d((None, 1))
        self.temporal_classifier = nn.Sequential(
            nn.Conv1d(width * 8, width * 4, kernel_size=5, padding=2),
            nn.BatchNorm1d(width * 4),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), # Pool time only AFTER temporal feature extraction
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 4, num_classes)
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):                       # x: (B, 2, T, F)
        f = self.features(x)                    # (B, 8w, T', F')
        f = self.pool(f).squeeze(3)             # (B, 8w, T')  frequency averaged, time kept
        return self.temporal_classifier(f)      # Conv1d over time -> pool -> linear -> (B, classes)


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------

def parse_int_list(value):
    """Accepts ids (0,3,7) or activity letters (A,D,H)."""
    if not value:
        return None
    return [int(p) if p.strip().isdigit() else ord(p.strip().upper()) - ord("A")
            for p in value.split(",")]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(dataset, batch_size, shuffle, num_workers, pin_memory):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=pin_memory,
                      persistent_workers=num_workers > 0)


def compute_train_normalization(dataset):
    """
    Computes per-channel, per-subcarrier mean and std across training windows.
    Returns tensors of shape (1, C, 1, F) for broadcasting across (B, C, T, F).
    """
    total = None      # Accumulator for sums, shape (1, C, 1, F)
    total_sq = None   # Accumulator for squared sums, shape (1, C, 1, F)
    total_frames = 0  # Accumulator for total frames (N * T)

    # Determine channel slice based on dataset settings (e.g., both channels :2 or single channel)
    ch_slice = slice(None) if getattr(dataset, "use_both_channels", False) else slice(dataset.channel, dataset.channel + 1)

    cache = getattr(dataset, "_cache", {})
    for sample in dataset.samples:
        w = cache.get(str(sample["path"]))              # (N_windows, C, T, F), preloaded if possible
        if w is None:
            with np.load(sample["path"], allow_pickle=False) as d:
                w = d["windows"]
        rows = sample["idx"] if sample.get("idx") is not None else np.arange(len(w))
        x = w[rows][:, ch_slice].astype(np.float64)
        if sample.get("center") is not None:            # same transform as in __getitem__
            apply_centering(x, sample["center"], rows, dataset.channel_ids)
        if getattr(dataset, "demean", False):
            x = x - x.mean(axis=2, keepdims=True)       # same transform as in __getitem__

        if x.size == 0:
            continue

        # Sum across sample windows (axis 0) and time frames (axis 2) -> leaves shape (1, C, 1, F)
        sum_x = x.sum(axis=(0, 2), keepdims=True)
        sum_x2 = np.square(x).sum(axis=(0, 2), keepdims=True)

        if total is None:
            total = sum_x
            total_sq = sum_x2
        else:
            total += sum_x
            total_sq += sum_x2

        total_frames += x.shape[0] * x.shape[2]  # N_windows * T

    if total_frames == 0 or total is None:
        raise ValueError("No valid window data found to compute normalization statistics.")

    # Calculate per-subcarrier mean and standard deviation
    mean = total / total_frames
    variance = (total_sq / total_frames) - np.square(mean)
    std = np.sqrt(np.maximum(variance, 1e-12))
    std = np.maximum(std, 1e-6)  # Guard against division by zero for silent/flat subcarriers

    # Convert to PyTorch tensors with shape (1, C, 1, F)
    mean_tensor = torch.tensor(mean, dtype=torch.float32)
    std_tensor = torch.tensor(std, dtype=torch.float32)

    return mean_tensor, std_tensor


def to_device(x, y, device):
    x = x.to(device, non_blocking=True)
    if device.type == "cuda":
        x = x.contiguous(memory_format=torch.channels_last)   # faster convolutions on tensor cores
    return x, y.to(device, non_blocking=True)


def evaluate(model, loader, criterion, device, amp=False):
    model.eval()
    loss_sum, nll_sum, correct, total = 0.0, 0.0, 0, 0
    confusion = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64, device=device)

    with torch.no_grad():
        for x, y in loader:
            x, y = to_device(x, y, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)

            bs = y.size(0)
            loss_sum += loss.item() * bs
            # Plain log-loss (no label smoothing, fp32), comparable across runs whatever criterion trained them.
            nll_sum += nn.functional.cross_entropy(logits.float(), y, reduction="sum").item()
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += bs

            idx = y * NUM_CLASSES + pred
            confusion += torch.bincount(idx, minlength=NUM_CLASSES ** 2).view(NUM_CLASSES, NUM_CLASSES)

    confusion = confusion.cpu().numpy()
    tp = np.diag(confusion)
    fp = confusion.sum(axis=0) - tp
    fn = confusion.sum(axis=1) - tp
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp + fn, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    present = (tp + fn) > 0
    macro_f1 = float(f1[present].mean()) if present.any() else 0.0
    return (loss_sum / max(total, 1), correct / max(total, 1), macro_f1, confusion,
            nll_sum / max(total, 1))


class LinearWarmup:
    """Linear LR warm-up over the first `steps` optimizer steps (from lr/steps up to lr).
    Afterwards it does nothing, so the plateau scheduler in run() takes over."""

    def __init__(self, optimizer, steps):
        self.optimizer, self.steps, self.done = optimizer, max(int(steps), 0), 0
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self.step()

    def step(self):
        if self.done >= self.steps:
            return
        self.done += 1
        for g, lr in zip(self.optimizer.param_groups, self.base_lrs):
            g["lr"] = lr * self.done / self.steps


def train_epoch(model, loader, criterion, optimizer, device, epoch, num_epochs, amp=False, grad_clip=0.0,
                warmup=None):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    bar = tqdm(loader, desc=f"Epoch {epoch}/{num_epochs} [train]", leave=True) if tqdm else loader

    for x, y in bar:
        x, y = to_device(x, y, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
            loss = criterion(logits, y)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if warmup is not None:
            warmup.step()

        bs = y.size(0)
        running_loss += loss.item() * bs
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += bs
        if tqdm:
            bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct / total:.3f}")

    return running_loss / total, correct / total


def block_assignment(n_blocks, rng, frac_val=0.15, frac_test=0.15):
    """Random block -> split assignment (0 train, 1 val, 2 test) for n_blocks blocks."""
    order = list(range(n_blocks))
    rng.shuffle(order)
    n_val = max(1, round(n_blocks * frac_val)) if n_blocks >= 3 else 0
    n_test = max(1, round(n_blocks * frac_test)) if n_blocks >= 3 else 0
    assign = [0] * n_blocks
    for k, b in enumerate(order):
        assign[b] = 1 if k < n_val else 2 if k < n_val + n_test else 0
    return assign


def performance_key(sample):
    """Recordings of the same performance (same HAR, subject, activity) from different receivers."""
    return (sample.get("har"), sample["subject"], sample["activity_id"])


def group_performances(samples):
    groups = {}
    for s in samples:
        groups.setdefault(performance_key(s), []).append(s)
    return [groups[k] for k in sorted(groups, key=lambda k: tuple(-1 if v is None else v for v in k))]


def block_split(n, rng, block=20, gap=1, frac_val=0.15, frac_test=0.15):
    """
    Split window indices 0..n-1 of ONE recording into train/val/test.
    Windows are grouped into contiguous blocks; whole blocks go to one split.
    Windows overlap (50% by default), so `gap` windows are dropped at every edge
    where neighbouring blocks belong to different splits. That keeps the same
    samples out of both train and test.
    """
    n_blocks = int(np.ceil(n / block))
    if isinstance(rng, random.Random):
        assign = block_assignment(n_blocks, rng, frac_val, frac_test)
    else:
        assign = rng                       # precomputed, shared by the receivers of one performance

    out = [[], [], []]
    for b in range(n_blocks):
        lo, hi = b * block, min(n, (b + 1) * block)
        if b > 0 and assign[b - 1] != assign[b]:
            lo += gap
        if b < n_blocks - 1 and assign[b + 1] != assign[b]:
            hi -= gap
        if hi > lo:
            out[assign[b]].extend(range(lo, hi))
    return [np.array(o, dtype=np.int64) for o in out]


def time_split(path, gap=1, frac_val=0.15, frac_test=0.15, n_ref=None):
    """
    Forward-in-time split of ONE recording: the first part of the capture is train,
    the next part val, the last part test. Done per core/stream (the 'stream' key),
    because windows of different streams are stored one stream after another.
    `gap` windows are dropped at each boundary since neighbouring windows overlap.
    n_ref: place the boundaries as if the recording had n_ref windows (the shortest
    receiver of the same performance), so all receivers split at the same window
    index; any extra windows at the end go to test. Used for single-stream files only.
    """
    with np.load(path, allow_pickle=False) as d:
        stream, t_start = d["stream"], d["t_start"]
    values = np.unique(stream)
    out = [[], [], []]
    for v in values:
        ids = np.flatnonzero(stream == v)
        ids = ids[np.argsort(t_start[ids], kind="stable")]
        n = min(len(ids), n_ref) if (n_ref is not None and len(values) == 1) else len(ids)
        n_val, n_test = int(n * frac_val), int(n * frac_test)
        n_train = n - n_val - n_test
        out[0].extend(ids[:n_train])
        out[1].extend(ids[n_train + gap:n_train + n_val])
        out[2].extend(ids[n_train + n_val + gap:])
    return [np.sort(np.array(o, dtype=np.int64)) for o in out]


def train_centering(path, train_idx):
    """
    Per-stream, per-subcarrier medians of ONE recording's TRAIN windows, taken in the
    stored (already recording-centred) space. Returns the parameters apply_centering()
    needs to re-centre every window of that recording on train-only statistics.
    """
    with np.load(path, allow_pickle=False) as d:
        w = d["windows"]
        stream = d["stream"]
        mode = str(d["centering"]) if "centering" in d.files else "csi"
    values = np.unique(stream)
    n_f = w.shape[3]
    if mode == "subtract":
        # BFI (preprocess_bfi.py): every channel was centred as x - median, so re-centring
        # on the train median is a plain subtraction, exact in the stored space.
        offset = np.zeros((len(values), w.shape[1], n_f), dtype=np.float32)
        for k, v in enumerate(values):
            rows = train_idx[stream[train_idx] == v]
            if len(rows):
                offset[k] = np.median(w[rows].transpose(1, 0, 2, 3).reshape(w.shape[1], -1, n_f), axis=1)
        return {"stream_pos": np.searchsorted(values, stream).astype(np.int64), "offset": offset}
    amp = np.ones((len(values), n_f), dtype=np.float32)    # median_train(w_amp + 1)
    ph = np.zeros((len(values), n_f), dtype=np.float32)    # median_train(w_phase)
    for k, v in enumerate(values):
        rows = train_idx[stream[train_idx] == v]
        if len(rows) == 0:                                 # no train windows: keep stored centring
            continue
        amp[k] = np.median(w[rows, 0].reshape(-1, n_f), axis=0) + 1.0
        ph[k] = np.median(w[rows, 1].reshape(-1, n_f), axis=0)
    return {
        "stream_pos": np.searchsorted(values, stream).astype(np.int64),   # window -> row in amp/ph
        "amp": np.maximum(amp, 1e-3),                      # same kind of floor as preprocess_csi.py
        "ph": ph,
    }


def apply_centering(x, center, rows, channel_ids):
    """
    In place. x: (n, C, T, F) windows of one recording, rows: their window indices in
    the file, channel_ids: stored channel index of each of the C channels (None = all, in
    order). CSI: channel 0 amplitude (ratio), 1 phase (difference). BFI: all differences.
    """
    s = center["stream_pos"][rows]
    ids = range(x.shape[1]) if channel_ids is None else channel_ids
    if "offset" in center:
        for j, ch in enumerate(ids):
            x[:, j] -= center["offset"][s, ch][:, None, :]
        return
    for j, ch in enumerate(ids):
        if ch == 0:
            x[:, j] = (x[:, j] + 1.0) / center["amp"][s][:, None, :] - 1.0
        elif ch == 1:
            x[:, j] -= center["ph"][s][:, None, :]


def parse_har_spec(value):
    """'1-6' / '1,3,5' / 'HAR-3' -> {1, ...}; None, '' or 'all' -> None (every HAR folder)."""
    if value is None or str(value).strip().lower() in ("", "all"):
        return None
    out = set()
    for part in str(value).split(","):
        part = re.sub(r"(?i)^har-?", "", part.strip())
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", part)
        if m and int(m.group(1)) <= int(m.group(2)):
            out.update(range(int(m.group(1)), int(m.group(2)) + 1))
        elif part.isdigit():
            out.add(int(part))
        else:
            raise ValueError(f"bad --har value '{part}' (use e.g. 3, 1,3,5 or 1-6)")
    return out


def har_number(path):
    for part in Path(path).parts:
        m = re.fullmatch(r"HAR-(\d+)", part, re.I)
        if m:
            return int(m.group(1))
    return None


def resolve_roots(args):
    """
    Folders to search: data-dir/HAR-N/<MODALITY>_preprocessed for the --har selection.
    Without --har: every <MODALITY>_preprocessed folder under data-dir, or data-dir itself
    if it has none (it is then one such folder, e.g. data/HAR-3/CSI_preprocessed/M1).
    """
    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        raise ValueError(f"--data-dir not found: {data_dir}")
    folder = f"{getattr(args, 'modality', 'csi').upper()}_preprocessed"
    hars = parse_har_spec(args.har)
    if hars is None:
        roots = sorted(d for d in data_dir.rglob(folder) if d.is_dir())
        return roots or [data_dir]
    roots = sorted((d for d in data_dir.rglob(folder)
                    if d.is_dir() and har_number(d.relative_to(data_dir)) in hars),
                   key=lambda d: har_number(d.relative_to(data_dir)))
    missing = sorted(hars - {har_number(d.relative_to(data_dir)) for d in roots})
    if missing:
        print(f"Warning: no {folder} folder for HAR {missing} under {data_dir}")
    if not roots:
        raise ValueError(f"no {folder} folders for --har {args.har} under {data_dir}")
    return roots


def parse_subjects(value):
    """'1,3' or 'P1,P3' -> [1, 3]."""
    if not value:
        return None
    return [int(p.strip().upper().lstrip("P")) for p in value.split(",")]


def prepare_datasets(args):
    all_data = CSIWindowDataset(resolve_roots(args), activities=parse_int_list(args.activities),
                                        subjects=parse_subjects(args.subjects), receiver=args.receiver,
                                        channel=args.channel)
    samples = list(all_data.samples)
    print(f"HAR sets in use: {sorted({s['har'] for s in samples if s['har'] is not None})} | "
          f"receiver: {sorted({s['receiver'] for s in samples})} | "
          f"subjects: {sorted({s['subject'] for s in samples})}")

    test_subs = parse_int_list(args.test_subjects)
    if test_subs:
        # Cross-subject: hold out whole subjects
        val_subs = parse_int_list(args.val_subjects)
        subjects = sorted({s["subject"] for s in samples})
        remaining = [s for s in subjects if s not in test_subs]
        if not val_subs:
            val_subs = remaining[-1:]
        train_subs = [s for s in remaining if s not in val_subs]
        if not train_subs:
            raise ValueError("No training subjects left after holding out val/test subjects.")

        train_samples = [s for s in samples if s["subject"] in train_subs]
        val_samples = [s for s in samples if s["subject"] in val_subs]
        test_samples = [s for s in samples if s["subject"] in test_subs]
        mode = f"Cross-subject (train {train_subs} | val {val_subs} | test {test_subs})"
    else:
        rng = random.Random(args.seed)
        if args.time_split:
            # Forward-in-time split: first 70% of every recording trains, next 15% validates,
            # last 15% tests. Every class is in all three sets, and test is the later part.
            # Boundaries sit at the same window index on every receiver of a performance.
            train_samples, val_samples, test_samples = [], [], []
            for group in group_performances(samples):
                n_ref = min(s["n_windows"] for s in group)
                for s in group:
                    parts = time_split(s["path"], args.gap, n_ref=n_ref)
                    for out, idx in zip((train_samples, val_samples, test_samples), parts):
                        if len(idx):
                            out.append({**s, "idx": idx, "n_windows": len(idx)})
            mode = f"Forward-in-time split (first 70% train | next 15% val | last 15% test, {args.gap}-window gap)"
        elif args.recording_split:
            # Random recording-level split. Whole performances are held out, so the
            # receivers that recorded the same performance always land in the same split.
            groups = group_performances(samples)
            rng.shuffle(groups)
            n_train = max(1, int(len(groups) * 0.70))
            n_val = max(1, int(len(groups) * 0.15))
            g_train, g_val, g_test = groups[:n_train], groups[n_train:n_train + n_val], groups[n_train + n_val:]
            if not g_val and len(g_train) > 1:
                g_val.append(g_train.pop())
            if not g_test and len(g_train) > 1:
                g_test.append(g_train.pop())
            train_samples, val_samples, test_samples = ([s for g in gs for s in g] for gs in (g_train, g_val, g_test))
            mode = "Within-subject (random recording-level split)"
        else:
            # Window-level split: EVERY recording contributes to train, val and test,
            # so every class is seen in all three sets. All receivers of one performance
            # share the same block assignment, so a moment seen in training on one
            # receiver is never tested on another.
            train_samples, val_samples, test_samples = [], [], []
            for group in group_performances(samples):
                n_blocks = int(np.ceil(max(s["n_windows"] for s in group) / args.block))
                assign = block_assignment(n_blocks, rng)
                for s in group:
                    parts = block_split(s["n_windows"], assign, args.block, args.gap)
                    for out, idx in zip((train_samples, val_samples, test_samples), parts):
                        if len(idx):
                            out.append({**s, "idx": idx, "n_windows": len(idx)})
            mode = (f"Within-recording block split (blocks of {args.block} windows, "
                    f"{args.gap}-window gap at split edges)")

    within_recording = not test_subs and not args.recording_split
    if within_recording and args.train_centering:
        # Re-centre each recording on its TRAIN windows only (see module docstring).
        centers = {}
        items = train_samples if tqdm is None else tqdm(train_samples, desc="Train-only centring", leave=False)
        for s in items:
            centers[str(s["path"])] = train_centering(s["path"], s["idx"])
        for group in (train_samples, val_samples, test_samples):
            for s in group:
                s["center"] = centers.get(str(s["path"]))
        mode += " + train-only centring"
    elif within_recording:
        mode += " + whole-recording centring (val/test statistics leak into training)"

    for name, group in (("train", train_samples), ("val", val_samples), ("test", test_samples)):
        counts = {}
        for s in group:
            counts[s["activity_id"]] = counts.get(s["activity_id"], 0) + s["n_windows"]
        print(f"{name:5s} windows per class: {dict(sorted(counts.items()))}")

    shared_cache = {}   # train/val/test are views on the same recordings: load each one once

    def build(s, train):
        return CSIWindowDataset(args.data_dir, samples=s, cache_recordings=args.cache_recordings,
                                is_train=train, channel=args.channel, demean=args.demean,
                                cache=shared_cache)

    return build(train_samples, True), build(val_samples, False), build(test_samples, False), mode


def build_cnn(args):
    return CSICNN(num_classes=NUM_CLASSES, dropout=args.dropout, width=args.width, in_channels=args.in_channels)


def build_parser(description=None, default_output="checkpoints/csi_cnn.pt"):
    """All data / split / training options. Other model scripts (train_rnn.py) extend this."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--modality", choices=["csi", "bfi"], default="csi",
                        help="csi: CSI_preprocessed windows (preprocess_csi.py); bfi: BFI_preprocessed "
                             "windows (preprocess_bfi.py).")
    parser.add_argument("--data-dir", default="data",
                        help="Folder holding the HAR-*/ folders (default: data), or one *_preprocessed "
                             "folder, searched recursively for *_preprocessed.npz.")
    parser.add_argument("--har", default=None,
                        help="HAR sets to use, e.g. 3, 1,3,5 or 1-6 (default: everything under --data-dir).")
    parser.add_argument("--receiver", default=None,
                        help="Receiver(s): M1, M2, M3, a list like M1,M3, or 'all' to pool every receiver. "
                             "Required when the selection contains several.")
    parser.add_argument("--channel", type=int, default=0, help="Channel index in 'windows' (0 = amplitude).")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--subjects", default=None,
                        help="Only use these subjects, e.g. 1 or P1 or 1,3 (single-subject: give one).")
    parser.add_argument("--per-subject", action="store_true",
                        help="Train and test a separate model for every subject found, then print a summary.")
    parser.add_argument("--no-train-centering", dest="train_centering", action="store_false",
                        help="Keep preprocess_csi.py's whole-recording centring (leaks val/test statistics).")
    parser.add_argument("--test-subjects", default=None, help="Comma-separated subject IDs to hold out for testing (cross-subject).")
    parser.add_argument("--val-subjects", default=None, help="Comma-separated subject IDs for validation (cross-subject mode).")
    parser.add_argument("--recording-split", action="store_true",
                        help="Hold out whole recordings instead of the default window-level block split.")
    parser.add_argument("--time-split", action="store_true",
                        help="Forward-in-time split inside each recording (train on the start, test on the end).")
    parser.add_argument("--demean", action="store_true",
                        help="Subtract each window's mean over time (motion-only input, no static level).")
    parser.add_argument("--block", type=int, default=20, help="Windows per block in the window-level split.")
    parser.add_argument("--gap", type=int, default=1, help="Windows dropped at split edges (overlap guard).")
    parser.add_argument("--cache-recordings", type=int, default=10000)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--activities", default=None)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--width", type=int, default=32, help="Base channel width of the CNN.")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=0.0,
                        help="Max gradient norm; 0 disables (CNN default). train_rnn.py defaults to 1.0.")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="DataLoader worker processes. With the default full cache they share the "
                             "preloaded recordings, so more workers cost little memory.")
    parser.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp32"],
                        help="auto: bf16 autocast + channels-last on a GPU that supports it, fp32 otherwise.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=default_output)
    parser.add_argument("--metrics-out", default=None,
                        help="Write the test metrics (per subject, per receiver, per class) to this JSON file, "
                             "e.g. to compare the CNN with the RNN.")
    return parser


def main(build_model=build_cnn, parser=None, model_name="cnn"):
    """
    Entry point shared by every model script. build_model(args) -> nn.Module taking
    (B, C, T, F) windows and returning (B, NUM_CLASSES) logits.
    """
    parser = parser or build_parser()
    args = parser.parse_args()

    if args.per_subject and (args.subjects or args.test_subjects):
        parser.error("--per-subject cannot be combined with --subjects or --test-subjects")

    if not args.per_subject:
        results = {args.subjects or "all": run(args, build_model)}
    else:
        found = CSIWindowDataset(resolve_roots(args), activities=parse_int_list(args.activities),
                                 receiver=args.receiver, channel=args.channel).samples
        subjects = sorted({s["subject"] for s in found if s["subject"] >= 0})
        base = Path(args.output)
        results = {}
        for subj in subjects:
            print(f"\n{'=' * 70}\nSubject P{subj}\n{'=' * 70}")
            sub_args = copy.copy(args)
            sub_args.subjects = str(subj)
            sub_args.output = str(base.with_name(f"{base.stem}_P{subj}{base.suffix}"))
            results[f"P{subj}"] = run(sub_args, build_model)

        print(f"\n{'=' * 70}\nPer-subject summary (test set, {model_name})\n{'=' * 70}")
        for subj, r in results.items():
            extra = "".join(f" | {k} {v['acc']:.4f}" for k, v in r["per_receiver"].items())
            print(f"{subj}: Acc {r['acc']:.4f}  Macro-F1 {r['f1']:.4f}  Log-loss {r['nll']:.4f}"
                  f"  ({r['n_test']} windows){extra}")
        accs = np.array([r["acc"] for r in results.values()])
        f1s = np.array([r["f1"] for r in results.values()])
        nlls = np.array([r["nll"] for r in results.values()])
        print(f"Mean: Acc {accs.mean():.4f} ± {accs.std():.4f}  Macro-F1 {f1s.mean():.4f} ± {f1s.std():.4f}"
              f"  Log-loss {nlls.mean():.4f} ± {nlls.std():.4f} (chance {np.log(NUM_CLASSES):.2f})")

    if args.metrics_out:
        write_metrics(args.metrics_out, model_name, args, results)


def write_metrics(path, model_name, args, results):
    """JSON with everything needed to compare models run on the same selection and seed."""
    import json
    accs = [r["acc"] for r in results.values()]
    f1s = [r["f1"] for r in results.values()]
    nlls = [r["nll"] for r in results.values()]
    out = {
        "model": model_name,
        "args": {k: v for k, v in vars(args).items()},
        "mean": {"acc": float(np.mean(accs)), "acc_std": float(np.std(accs)),
                 "f1": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
                 # Test log-loss (nats, no label smoothing; lower is better, chance = ln(NUM_CLASSES)).
                 "nll": float(np.mean(nlls)), "nll_std": float(np.std(nlls)),
                 "nll_chance": float(np.log(NUM_CLASSES))},
        "results": {
            k: {
                "acc": r["acc"], "f1": r["f1"], "nll": r["nll"], "loss": r["loss"], "n_test": r["n_test"],
                "params": r["params"], "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"],
                "train_time_s": r["train_time_s"],
                "per_receiver": r["per_receiver"],
                "per_class_recall": r["per_class_recall"],
                "confusion": np.asarray(r["confusion"]).tolist(),
            } for k, r in results.items()
        },
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"Metrics written to {path}")


def run(args, build_model=build_cnn):
    """Train on the selected data, early-stop on val, evaluate on test. Returns test metrics."""
    set_seed(args.seed)
    device = torch.device("cuda" if (args.device in ["auto", "cuda"] and torch.cuda.is_available()) else "cpu")

    amp = device.type == "cuda" and (args.precision == "bf16" or
                                     (args.precision == "auto" and torch.cuda.is_bf16_supported()))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True        # fixed input size: let cuDNN pick the fastest kernels

    train_ds, val_ds, test_ds, mode = prepare_datasets(args)
    print(f"Split mode: {mode}")
    print(f"Recordings  train/val/test: {len(train_ds.samples)}/{len(val_ds.samples)}/{len(test_ds.samples)}")
    print(f"Windows     train/val/test: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")
    print(f"Precision: {'bf16 autocast + channels-last' if amp else 'fp32'} on {device}")

    recordings = {str(s["path"]): s for ds in (train_ds, val_ds, test_ds) for s in ds.samples}
    if args.cache_recordings >= len(recordings):
        gb = sum(windows_count(p) for p in recordings) * np.prod(windows_shape(next(iter(recordings)))[1:]) * 4 / 1e9
        print(f"Preloading {len(recordings)} recordings into RAM (~{gb:.1f} GB, shared by train/val/test and workers)")
        train_ds.preload()
        for ds in (val_ds, test_ds):
            ds.preload()      # same shared cache: only loads recordings that have no train windows
    else:
        print(f"Warning: --cache-recordings {args.cache_recordings} < {len(recordings)} recordings; "
              "shuffled training will reload files constantly (slow)")

    pin = device.type == "cuda"
    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers, pin)
    val_loader = make_loader(val_ds, args.batch_size, False, args.num_workers, pin)
    test_loader = make_loader(test_ds, args.batch_size, False, args.num_workers, pin)

    norm = compute_train_normalization(train_ds)
    for ds in (train_ds, val_ds, test_ds):
        ds.normalization = norm

    shapes = {tuple(windows_shape(p)[1:]) for p in recordings}
    if len(shapes) > 1:
        raise ValueError(f"recordings have different window shapes {sorted(shapes)}; "
                         "preprocess them with the same settings")
    c, args.window_frames, args.n_subcarriers = shapes.pop()
    args.in_channels = c if train_ds.use_both_channels else 1
    print(f"Input: {args.in_channels} channels x {args.window_frames} time steps x {args.n_subcarriers} subcarriers")
    model = build_model(args).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)
    warmup_epochs = getattr(args, "warmup_epochs", 0) or 0        # only defined by scripts that use it
    warmup = LinearWarmup(optimizer, warmup_epochs * len(train_loader)) if warmup_epochs > 0 else None

    best_val_f1, best_state, bad_epochs, best_epoch = -1.0, None, 0, 0
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, epoch, args.epochs,
                                            amp, args.grad_clip, warmup)
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, criterion, device, amp)
        scheduler.step(val_f1)

        print(f"Epoch {epoch:03d} | Train Loss {train_loss:.4f} Acc {train_acc:.4f} | "
              f"Val Loss {val_loss:.4f} Acc {val_acc:.4f} F1 {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1, bad_epochs, best_epoch = val_f1, 0, epoch
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"model_state_dict": best_state, "args": vars(args)}, output_path)
        else:
            bad_epochs += 1
            if args.patience > 0 and bad_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch}.")
                break
    train_time = time.time() - t0
    print(f"Training: {epoch} epochs in {train_time / 60:.1f} min, best val F1 {best_val_f1:.4f} at epoch {best_epoch}")

    print("\nEvaluating best model on test set...")
    if best_state:
        model.load_state_dict(best_state)
    t_loss, t_acc, t_f1, confusion, t_nll = evaluate(model, test_loader, criterion, device, amp)
    print(f"Test | Loss {t_loss:.4f} Acc {t_acc:.4f} F1 {t_f1:.4f} Log-loss {t_nll:.4f}")

    per_class_recall = np.diag(confusion) / np.maximum(confusion.sum(axis=1), 1)
    print("Per-class recall:", np.round(per_class_recall, 3).tolist())

    per_receiver = {}
    receivers = sorted({s.get("receiver", "") for s in test_ds.samples})
    if len(receivers) > 1:
        for r in receivers:
            sub = CSIWindowDataset(test_ds.roots, samples=[s for s in test_ds.samples if s.get("receiver") == r],
                                   cache_recordings=args.cache_recordings, channel=args.channel,
                                   demean=args.demean, cache=getattr(test_ds, "_cache", None))
            sub.normalization = norm
            _, r_acc, r_f1, _, r_nll = evaluate(model, make_loader(sub, args.batch_size, False, 0, pin),
                                                criterion, device, amp)
            per_receiver[r] = {"acc": r_acc, "f1": r_f1, "nll": r_nll, "n_test": len(sub)}
            print(f"  Test {r}: Acc {r_acc:.4f} F1 {r_f1:.4f} Log-loss {r_nll:.4f} ({len(sub)} windows)")
    return {"acc": t_acc, "f1": t_f1, "nll": t_nll, "loss": t_loss, "n_test": len(test_ds), "confusion": confusion,
            "per_receiver": per_receiver, "per_class_recall": per_class_recall.tolist(),
            "params": n_params, "epochs_run": epoch, "best_epoch": best_epoch, "train_time_s": train_time}


if __name__ == "__main__":
    main()