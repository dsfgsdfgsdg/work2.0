import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.io import loadmat


SEED_LABEL_MAP = {-1: 0, 0: 1, 1: 2}
D_TYPE_MAP = {
    "float16": np.float16,
    "float32": np.float32,
}


def collect_windows_from_trial(trial, window_size, stride, out_dtype, clip_value=None):
    channels, time_steps = trial.shape
    if time_steps < window_size:
        return np.empty((0, channels, window_size), dtype=out_dtype)

    windows = []
    for start in range(0, time_steps - window_size + 1, stride):
        window = trial[:, start:start + window_size]
        if clip_value is not None:
            window = np.clip(window, -clip_value, clip_value)
        windows.append(window.astype(out_dtype, copy=False))
    if not windows:
        return np.empty((0, channels, window_size), dtype=out_dtype)
    return np.stack(windows, axis=0)


def concat_or_empty(arrays, shape, dtype):
    if not arrays:
        return np.empty(shape, dtype=dtype)
    return np.concatenate(arrays, axis=0)


def preprocess_seed(
    input_dir,
    output_path,
    window_size=400,
    stride=200,
    val_subjects=1,
    test_subjects=2,
    seed=1234,
    store_dtype="float16",
    clip_value=60000.0,
):
    input_dir = Path(input_dir)
    label_path = input_dir / "label.mat"
    if not label_path.exists():
        raise FileNotFoundError(f"Missing label file: {label_path}")
    if store_dtype not in D_TYPE_MAP:
        raise ValueError(f"Unsupported store_dtype: {store_dtype}")
    out_dtype = D_TYPE_MAP[store_dtype]
    if store_dtype == "float32":
        clip_value = None

    labels_raw = loadmat(label_path)["label"].reshape(-1).tolist()
    trial_labels = [SEED_LABEL_MAP[int(x)] for x in labels_raw]

    mat_files = sorted(
        [p for p in input_dir.glob("*.mat") if p.name.lower() != "label.mat"],
        key=lambda p: (int(p.stem.split("_")[0]), p.stem)
    )
    if not mat_files:
        raise FileNotFoundError(f"No subject .mat files found under {input_dir}")

    rng = np.random.default_rng(seed)
    unique_subjects = np.array(sorted({int(p.stem.split("_")[0]) for p in mat_files}))
    rng.shuffle(unique_subjects)

    if len(unique_subjects) < val_subjects + test_subjects + 1:
        raise ValueError("Not enough subjects for the requested train/val/test split.")

    val_ids = unique_subjects[:val_subjects]
    test_ids = unique_subjects[val_subjects:val_subjects + test_subjects]
    train_ids = unique_subjects[val_subjects + test_subjects:]

    split_buffers = {
        "train": {"data": [], "label": [], "subject_id": []},
        "val": {"data": [], "label": [], "subject_id": []},
        "test": {"data": [], "label": [], "subject_id": []},
    }

    print(
        f"Preparing SEED windows from {len(mat_files)} session files | "
        f"window_size={window_size}, stride={stride}, dtype={store_dtype}, clip_value={clip_value}",
        flush=True,
    )

    for file_idx, mat_path in enumerate(mat_files, start=1):
        subject_id = int(mat_path.stem.split("_")[0])
        if subject_id in train_ids:
            split_name = "train"
        elif subject_id in val_ids:
            split_name = "val"
        else:
            split_name = "test"

        print(
            f"[{file_idx}/{len(mat_files)}] loading {mat_path.name} -> split={split_name}, subject={subject_id}",
            flush=True,
        )

        mat_data = loadmat(mat_path)
        trial_keys = sorted(
            [k for k in mat_data.keys() if not k.startswith("__")],
            key=lambda k: int("".join(ch for ch in k if ch.isdigit()))
        )

        if len(trial_keys) != len(trial_labels):
            raise ValueError(
                f"{mat_path.name} has {len(trial_keys)} trials, expected {len(trial_labels)}"
            )

        for trial_idx, trial_key in enumerate(trial_keys):
            trial = np.asarray(mat_data[trial_key], dtype=np.float32)
            windows = collect_windows_from_trial(trial, window_size, stride, out_dtype, clip_value=clip_value)
            if windows.shape[0] == 0:
                continue

            split_buffers[split_name]["data"].append(windows)
            split_buffers[split_name]["label"].append(
                np.full(windows.shape[0], trial_labels[trial_idx], dtype=np.int64)
            )
            split_buffers[split_name]["subject_id"].append(
                np.full(windows.shape[0], subject_id, dtype=np.int64)
            )

    if not any(split_buffers[name]["data"] for name in split_buffers):
        raise ValueError("No windows were extracted from SEED data.")

    first_non_empty = next(
        windows
        for split in split_buffers.values()
        for windows in split["data"]
        if windows.shape[0] > 0
    )
    channels = int(first_non_empty.shape[1])

    train_data = concat_or_empty(split_buffers["train"]["data"], (0, channels, window_size), out_dtype)
    train_label = concat_or_empty(split_buffers["train"]["label"], (0,), np.int64)
    train_subject_id = concat_or_empty(split_buffers["train"]["subject_id"], (0,), np.int64)

    val_data = concat_or_empty(split_buffers["val"]["data"], (0, channels, window_size), out_dtype)
    val_label = concat_or_empty(split_buffers["val"]["label"], (0,), np.int64)
    val_subject_id = concat_or_empty(split_buffers["val"]["subject_id"], (0,), np.int64)

    test_data = concat_or_empty(split_buffers["test"]["data"], (0, channels, window_size), out_dtype)
    test_label = concat_or_empty(split_buffers["test"]["label"], (0,), np.int64)
    test_subject_id = concat_or_empty(split_buffers["test"]["subject_id"], (0,), np.int64)

    data = {
        "train_data": train_data,
        "train_label": train_label,
        "train_subject_id": train_subject_id,
        "val_data": val_data,
        "val_label": val_label,
        "val_subject_id": val_subject_id,
        "test_data": test_data,
        "test_label": test_label,
        "test_subject_id": test_subject_id,
        "All_train_data": np.concatenate([train_data, val_data], axis=0),
        "All_train_label": np.concatenate([train_label, val_label], axis=0),
        "All_train_subject_id": np.concatenate([train_subject_id, val_subject_id], axis=0),
        "metadata": {
            "dataset": "SEED",
            "sampling_rate": 200,
            "window_size": window_size,
            "stride": stride,
            "channels": channels,
            "num_classes": 3,
            "store_dtype": store_dtype,
            "label_map": {"negative": 0, "neutral": 1, "positive": 2},
            "train_subjects": train_ids.tolist(),
            "val_subjects": val_ids.tolist(),
            "test_subjects": test_ids.tolist(),
            "seed": seed,
        },
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_json = json.dumps(data["metadata"], ensure_ascii=True)
    np.savez(
        output_path,
        train_data=data["train_data"],
        train_label=data["train_label"],
        train_subject_id=data["train_subject_id"],
        val_data=data["val_data"],
        val_label=data["val_label"],
        val_subject_id=data["val_subject_id"],
        test_data=data["test_data"],
        test_label=data["test_label"],
        test_subject_id=data["test_subject_id"],
        All_train_data=data["All_train_data"],
        All_train_label=data["All_train_label"],
        All_train_subject_id=data["All_train_subject_id"],
        metadata=np.array(metadata_json),
    )

    print(f"Saved to: {output_path}")
    print(f"train: {data['train_data'].shape}, val: {data['val_data'].shape}, test: {data['test_data'].shape}")
    print(f"subjects train/val/test: {train_ids.tolist()} / {val_ids.tolist()} / {test_ids.tolist()}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="Dataset/SEED/Preprocessed_EEG")
    parser.add_argument("--output_path", default="Dataset/SEED/SEED.npz")
    parser.add_argument("--window_size", type=int, default=400)
    parser.add_argument("--stride", type=int, default=200)
    parser.add_argument("--val_subjects", type=int, default=1)
    parser.add_argument("--test_subjects", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--store_dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--clip_value", type=float, default=60000.0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preprocess_seed(
        input_dir=args.input_dir,
        output_path=args.output_path,
        window_size=args.window_size,
        stride=args.stride,
        val_subjects=args.val_subjects,
        test_subjects=args.test_subjects,
        seed=args.seed,
        store_dtype=args.store_dtype,
        clip_value=args.clip_value,
    )
