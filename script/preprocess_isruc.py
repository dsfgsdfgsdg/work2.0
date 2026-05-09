import argparse
import json
import re
from pathlib import Path

import numpy as np


STAGE_MAP = {
    "0": 0,
    "W": 0,
    "WAKE": 0,
    "1": 1,
    "N1": 1,
    "2": 2,
    "N2": 2,
    "3": 3,
    "N3": 3,
    "4": 3,
    "N4": 3,
    "5": 4,
    "R": 4,
    "REM": 4,
}


def zscore_clip(x, clip_value=8.0):
    x = x.astype(np.float32, copy=False)
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    x = (x - mean) / np.maximum(std, 1e-6)
    return np.clip(x, -clip_value, clip_value).astype(np.float32)


def read_stage_labels(label_path):
    labels = []
    with open(label_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            tokens = re.split(r"[\s,;]+", line.strip())
            for token in tokens:
                if not token:
                    continue
                key = token.upper()
                if key in STAGE_MAP:
                    labels.append(STAGE_MAP[key])
                    break
    if not labels:
        raise ValueError(f"No sleep stage labels parsed from {label_path}")
    return np.asarray(labels, dtype=np.int64)


def find_label_file(edf_path, label_dir):
    label_dir = Path(label_dir)
    candidates = [
        label_dir / f"{edf_path.stem}.txt",
        label_dir / f"{edf_path.stem}.csv",
        edf_path.with_suffix(".txt"),
        edf_path.with_suffix(".csv"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No label file found for {edf_path.name}. Tried: {candidates}")


def load_isruc_record(edf_path, label_path, channels, resample, epoch_sec, clip_value):
    try:
        import mne
    except ImportError as exc:
        raise ImportError("preprocess_isruc.py requires mne. Install it in your eeg2rep environment.") from exc

    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    if channels:
        available = set(raw.ch_names)
        selected = [ch for ch in channels if ch in available]
        if not selected:
            raise ValueError(f"None of requested channels {channels} found in {edf_path.name}. Available: {raw.ch_names}")
        raw.pick(selected)
    else:
        raw.pick_types(eeg=True, eog=False, emg=False, stim=False)

    if resample is not None:
        raw.resample(resample, verbose=False)

    labels = read_stage_labels(label_path)
    data = raw.get_data().astype(np.float32)
    sfreq = int(round(raw.info["sfreq"]))
    epoch_len = int(epoch_sec * sfreq)
    n_epochs = min(len(labels), data.shape[1] // epoch_len)
    if n_epochs <= 0:
        raise ValueError(f"No complete epochs found for {edf_path.name}")

    data = data[:, :n_epochs * epoch_len]
    data = data.reshape(data.shape[0], n_epochs, epoch_len).transpose(1, 0, 2)
    labels = labels[:n_epochs]
    data = zscore_clip(data, clip_value=clip_value)
    return data, labels


def preprocess_isruc(
    input_dir,
    output_path,
    label_dir=None,
    channels=None,
    resample=200,
    epoch_sec=30,
    val_subjects=1,
    test_subjects=2,
    seed=1234,
    clip_value=8.0,
):
    input_dir = Path(input_dir)
    label_dir = Path(label_dir) if label_dir else input_dir
    edf_files = sorted(input_dir.rglob("*.edf"))
    if not edf_files:
        raise FileNotFoundError(f"No .edf files found under {input_dir}")

    rng = np.random.default_rng(seed)
    subjects = np.array([p.stem for p in edf_files])
    rng.shuffle(subjects)

    if len(subjects) < val_subjects + test_subjects + 1:
        raise ValueError("Not enough records for requested split.")

    val_ids = subjects[:val_subjects]
    test_ids = subjects[val_subjects:val_subjects + test_subjects]
    train_ids = subjects[val_subjects + test_subjects:]

    buffers = {
        "train": {"data": [], "label": [], "subject_id": []},
        "val": {"data": [], "label": [], "subject_id": []},
        "test": {"data": [], "label": [], "subject_id": []},
    }

    for idx, edf_path in enumerate(edf_files, start=1):
        record_id = edf_path.stem
        split = "train" if record_id in train_ids else "val" if record_id in val_ids else "test"
        label_path = find_label_file(edf_path, label_dir)
        print(f"[{idx}/{len(edf_files)}] {edf_path.name} + {label_path.name} -> {split}", flush=True)
        data, labels = load_isruc_record(edf_path, label_path, channels, resample, epoch_sec, clip_value)
        subject_id = idx
        buffers[split]["data"].append(data)
        buffers[split]["label"].append(labels)
        buffers[split]["subject_id"].append(np.full(len(labels), subject_id, dtype=np.int64))

    def cat(split, key, shape, dtype):
        arrays = buffers[split][key]
        if not arrays:
            return np.empty(shape, dtype=dtype)
        return np.concatenate(arrays, axis=0)

    first_data = next(x for split in buffers.values() for x in split["data"] if len(x) > 0)
    channels_n, time_steps = first_data.shape[1], first_data.shape[2]

    train_data = cat("train", "data", (0, channels_n, time_steps), np.float32)
    train_label = cat("train", "label", (0,), np.int64)
    train_subject_id = cat("train", "subject_id", (0,), np.int64)
    val_data = cat("val", "data", (0, channels_n, time_steps), np.float32)
    val_label = cat("val", "label", (0,), np.int64)
    val_subject_id = cat("val", "subject_id", (0,), np.int64)
    test_data = cat("test", "data", (0, channels_n, time_steps), np.float32)
    test_label = cat("test", "label", (0,), np.int64)
    test_subject_id = cat("test", "subject_id", (0,), np.int64)

    metadata = {
        "dataset": "ISRUC",
        "sampling_rate": resample,
        "epoch_sec": epoch_sec,
        "channels": int(channels_n),
        "num_classes": 5,
        "label_map": {"W": 0, "N1": 1, "N2": 2, "N3": 3, "REM": 4},
        "train_records": train_ids.tolist(),
        "val_records": val_ids.tolist(),
        "test_records": test_ids.tolist(),
        "seed": seed,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        train_data=train_data,
        train_label=train_label,
        train_subject_id=train_subject_id,
        val_data=val_data,
        val_label=val_label,
        val_subject_id=val_subject_id,
        test_data=test_data,
        test_label=test_label,
        test_subject_id=test_subject_id,
        All_train_data=np.concatenate([train_data, val_data], axis=0),
        All_train_label=np.concatenate([train_label, val_label], axis=0),
        All_train_subject_id=np.concatenate([train_subject_id, val_subject_id], axis=0),
        metadata=np.array(json.dumps(metadata, ensure_ascii=True)),
    )
    print(f"Saved to {output_path}")
    print(f"train={train_data.shape}, val={val_data.shape}, test={test_data.shape}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="Dataset/ISRUC")
    parser.add_argument("--label_dir", default=None)
    parser.add_argument("--output_path", default="Dataset/ISRUC/ISRUC.npz")
    parser.add_argument("--channels", nargs="*", default=None)
    parser.add_argument("--resample", type=int, default=200)
    parser.add_argument("--epoch_sec", type=int, default=30)
    parser.add_argument("--val_subjects", type=int, default=1)
    parser.add_argument("--test_subjects", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--clip_value", type=float, default=8.0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preprocess_isruc(
        input_dir=args.input_dir,
        output_path=args.output_path,
        label_dir=args.label_dir,
        channels=args.channels,
        resample=args.resample,
        epoch_sec=args.epoch_sec,
        val_subjects=args.val_subjects,
        test_subjects=args.test_subjects,
        seed=args.seed,
        clip_value=args.clip_value,
    )
