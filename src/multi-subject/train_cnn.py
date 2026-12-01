"""
Train a CNN for Wi-Fi activity recognition on the MULTI-SUBJECT recordings, where three
people perform the activity at the same time (one recording = all three, subject -1).

This is the multi-subject counterpart of src/single-subject/train_cnn.py. Everything
except the data selection is imported from that file, unchanged: splits (default block
split, --time-split, --recording-split), train-only centring, normalisation,
augmentation, early stopping on val macro-F1, bf16 precision and the metrics (accuracy,
macro-F1, plain log-loss, per receiver, per class, confusion). With the same options and
--seed, the results JSON has the same layout as a single-subject run, so the two can be
compared directly. The single-subject scripts are not modified.

Data selection (differences from single-subject):
  - Only multi-subject recordings (subject -1) are used; single-subject ones are skipped.
  - HAR sets: 10 (M3), 11 (M1, M2), 12 (M3), for both --modality csi and bfi (default).
    Excluded: HAR-7 and HAR-8 (BFI files byte-identical to HAR-9 / HAR-10; no CSI) and
    HAR-9 (dropped by choice). Asking for any other HAR set is an error.
  - --time-split splits every receiver's recording at its own 70/15/15 (single-subject
    aligns the receivers of one performance to the shortest one's window index).
  - There is one group of people, not three subjects: one model is trained on all the
    data. --subjects, --per-subject, --test-subjects and --val-subjects are not available.

Example (compare with the single-subject run using the same options):
    uv run python src/multi-subject/train_cnn.py --modality bfi --receiver all --time-split \\
        --num-workers 4 --epochs 150 --output checkpoints/multi_bfi_cnn.pt \\
        --metrics-out results/multi_bfi_cnn.json

Memory: HAR 10-12 holds about 64 000 windows (BFI ~25 GB on disk), more than one
single-subject run (~47 000). Do not run it next to another training job.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

_SINGLE = Path(__file__).resolve().parent.parent / "single-subject"


def load_single_subject(name, filename):
    """Import a single-subject script under its own module name (it is not modified)."""
    key = f"single_subject_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, _SINGLE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


ss = load_single_subject("train_cnn", "train_cnn.py")

# Re-export the single-subject API (NUM_CLASSES, build_cnn, run, ...), so the model scripts
# here can use `import train_cnn as base` exactly like the single-subject ones.
globals().update({k: v for k, v in vars(ss).items() if not k.startswith("__")})

ALLOWED_HAR = {10, 11, 12}
EXCLUDED_HAR = {7: "byte-identical copy of HAR-9 (BFI); no CSI",
                8: "byte-identical copy of HAR-10 (BFI); no CSI",
                9: "excluded by choice"}
DEFAULT_HAR = "10-12"


class MultiSubjectWindowDataset(ss.CSIWindowDataset):
    """Same dataset, but keeps ONLY the multi-subject recordings (subject -1)."""

    def _scan_files(self):
        found, n_single = [], 0
        for path in sorted(p for r in self.roots for p in r.rglob("*_preprocessed.npz")):
            har = ss.har_number(path)
            if har not in ALLOWED_HAR:
                continue
            with np.load(path, allow_pickle=False) as d:
                subject = int(d["subject"])
                activity_id = int(d["activity_id"])
                receiver = str(d["device"]) if "device" in d.files else ""
            if subject >= 0:                     # single-subject recording: not part of this setup
                n_single += 1
                continue
            if isinstance(self.receiver, set) and receiver not in self.receiver:
                continue
            if self.activity_filter is not None and activity_id not in self.activity_filter:
                continue
            n_windows = ss.windows_count(path)
            if n_windows == 0:
                continue
            found.append({"path": path, "subject": subject, "activity_id": activity_id,
                          "receiver": receiver, "har": har, "n_windows": n_windows})
        if n_single:
            print(f"Skipped {n_single} single-subject recordings")
        receivers = sorted({s["receiver"] for s in found})
        if self.receiver is None and len(receivers) > 1:
            raise ValueError(f"Recordings from several receivers {receivers} were found; "
                             "pick one with --receiver (e.g. --receiver M1), or pool them with --receiver all")
        return found


_single_resolve_roots = ss.resolve_roots


def resolve_roots(args):
    """HAR 10-12 only; any excluded or single-subject HAR set is an error."""
    hars = ss.parse_har_spec(args.har)
    if hars is None:
        args.har = DEFAULT_HAR
    else:
        bad = sorted(hars - ALLOWED_HAR)
        if bad:
            why = "; ".join(f"HAR-{h}: {EXCLUDED_HAR.get(h, 'single-subject set')}" for h in bad)
            raise ValueError(f"--har {args.har}: only HAR 10, 11, 12 are used here ({why})")
    return _single_resolve_roots(args)


# The single-subject code looks these names up at call time, so its splits, training and
# evaluation now run on the multi-subject data (only inside this process).
ss.CSIWindowDataset = MultiSubjectWindowDataset
ss.resolve_roots = resolve_roots

_single_time_split = ss.time_split


def time_split(path, gap=1, frac_val=0.15, frac_test=0.15, n_ref=None):
    """
    --time-split here: every receiver's recording is split at its OWN 70/15/15, so val and
    test are 15% of each recording (minus the gap). The single-subject version puts the
    boundaries at the shortest receiver's window index, which in HAR-11 (M1/M2 lengths
    differ by up to ~500 windows per activity) pushes ~7% of all BFI windows into test.
    """
    return _single_time_split(path, gap, frac_val, frac_test, n_ref=None)


ss.time_split = time_split
CSIWindowDataset = MultiSubjectWindowDataset

_single_build_parser = ss.build_parser


def build_parser(description=None, default_output="checkpoints/multi_cnn.pt"):
    base_text = (description or "Train a CNN on Wi-Fi windows").replace(" (single subject)", "").rstrip(". ")
    parser = _single_build_parser(description=base_text + " (multi-subject recordings, HAR 10-12).",
                                  default_output=default_output)
    parser.set_defaults(har=DEFAULT_HAR)
    return parser


def main(build_model=ss.build_cnn, parser=None, model_name="cnn"):
    parser = parser or build_parser()
    for action in parser._actions:                       # make the help text match this setup
        if action.dest == "har":
            action.help = "HAR sets, from 10, 11, 12 (default: 10-12)."
        elif action.dest == "output" and action.default and "multi_" not in Path(action.default).name:
            action.default = str(Path(action.default).with_name("multi_" + Path(action.default).name))
            parser.set_defaults(output=action.default)

    real_parse = parser.parse_args

    def parse_args(*a, **kw):
        args = real_parse(*a, **kw)
        for flag in ("subjects", "per_subject", "test_subjects", "val_subjects"):
            if getattr(args, flag, None):
                parser.error(f"--{flag.replace('_', '-')} is not available: the multi-subject recordings "
                             "have no subject ids (one model is trained on all of them)")
        try:
            hars = ss.parse_har_spec(args.har)
        except ValueError as e:
            parser.error(str(e))
        bad = sorted((hars or set()) - ALLOWED_HAR)
        if bad:
            why = "; ".join(f"HAR-{h}: {EXCLUDED_HAR.get(h, 'single-subject set')}" for h in bad)
            parser.error(f"--har {args.har}: only HAR 10, 11, 12 are used here ({why})")
        args.subjects = None
        return args

    parser.parse_args = parse_args
    ss.main(build_model=build_model, parser=parser, model_name=model_name)


if __name__ == "__main__":
    main()
