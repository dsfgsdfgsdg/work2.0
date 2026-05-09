import argparse
import json
from pathlib import Path

import numpy as np


EVENT_LABELS = {
    "769": 0,  # left hand
    "770": 1,  # right hand
    "771": 2,  # feet
    "772": 3,  # tongue
}


def zscore_clip(x, clip_value=8.0):
    x = x.astype(np.float32, copy=False)
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    x = (x - mean) / np.maximum(std, 1e-6)
    return np.clip(x, -clip_value, clip_value).astype(np.float32)


def load_subject_gdf(gdf_path, tmin, tmax, resample, clip_value):
    try:
        import mne
    except ImportError as exc:
        raise ImportError("preprocess_bci2a.py requires mne. Install it in your eeg2rep environment.") from exc

    raw = mne.io.read_raw_gdf(gdf_path, preload=True, verbose=False)
    raw.pick_types(eeg=True, eog=False, stim=False)
    if resample is not None:
        raw.resample(resample, verbose=False)

    events, event_id = mne.events_from_annotations(raw, verbose=False)
    event_id = {str(k): v for k, v in event_id.items()}
    selected = {k: event_id[k] for k in EVENT_LABELS if k in event_id}
    if not selected:
        raise ValueError(f"No class events {list(EVENT_LABELS)} found in {gdf_path}")

    epochs = mne.Epochs(
        raw,
        events,
        event_id=selected,
        tmin=tmin,
        tmax=tmax,
        baseline=None,
        preload=True,
        verbose=False,
    )
    data = epochs.get_data().astype(np.float32)

    inverse_event_id = {v: k for k, v in selected.items()}
    labels = np.array([EVENT_LABELS[inverse_event_id[int(event_code)]] for event_code in epochs.events[:, 2]], dtype=np.int64)
    data = zscore_clip(data, clip_value=clip_value)
    return data, labels


def preprocess_bci2a(input_dir, output_path, tmin=0.0, tmax=4.0, resample=250, val_subjects=1, test_subjects=2, seed=1234, clip_value=8.0):
    input_dir = Path(input_dir)
    gdf_files = sorted(input_dir.glob("A*T.gdf"))
    if not gdf_files:
        raise FileNotFoundError(f"No A*T.gdf files found under {input_dir}")

    rng = np.random.default_rng(seed)
    subjects = np.array(sorted({p.stem[1:3] for p in gdf_files}))
    rng.shuffle(subjects)

    if len(subjects) < val_subjects + test_subjects + 1:
        raise ValueError("Not enough subjects for requested split.")

    val_ids = subjects[:val_subjects]
    test_ids = subjects[val_subjects:val_subjects + test_subjects]
    train_ids = subjects[val_subjects + test_subjects:]

    buffers = {
        "train": {"data": [], "label": [], "subject_id": []},
        "val": {"data": [], "label": [], "subject_id": []},
        "test": {"data": [], "label": [], "subject_id": []},
    }

    for idx, gdf_path in enumerate(gdf_files, start=1):
        subject = gdf_path.stem[1:3]
        split = "train" if subject in train_ids else "val" if subject in val_ids else "test"
        print(f"[{idx}/{len(gdf_files)}] {gdf_path.name} -> {split}", flush=True)
        data, labels = load_subject_gdf(gdf_path, tmin=tmin, tmax=tmax, resample=resample, clip_value=clip_value)
        subject_num = int(subject)
        buffers[split]["data"].append(data)
        buffers[split]["label"].append(labels)
        buffers[split]["subject_id"].append(np.full(len(labels), subject_num, dtype=np.int64))

    def cat(split, key, shape, dtype):
        arrays = buffers[split][key]
        if not arrays:
            return np.empty(shape, dtype=dtype)
        return np.concatenate(arrays, axis=0)

    channels = buffers["train"]["data"][0].shape[1]
    time_steps = buffers["train"]["data"][0].shape[2]

    train_data = cat("train", "data", (0, channels, time_steps), np.float32)
    train_label = cat("train", "label", (0,), np.int64)
    train_subject_id = cat("train", "subject_id", (0,), np.int64)
    val_data = cat("val", "data", (0, channels, time_steps), np.float32)
    val_label = cat("val", "label", (0,), np.int64)
    val_subject_id = cat("val", "subject_id", (0,), np.int64)
    test_data = cat("test", "data", (0, channels, time_steps), np.float32)
    test_label = cat("test", "label", (0,), np.int64)
    test_subject_id = cat("test", "subject_id", (0,), np.int64)

    metadata = {
        "dataset": "BCI2A",
        "sampling_rate": resample,
        "tmin": tmin,
        "tmax": tmax,
        "channels": int(channels),
        "num_classes": 4,
        "label_map": {"left_hand": 0, "right_hand": 1, "feet": 2, "tongue": 3},
        "train_subjects": train_ids.tolist(),
        "val_subjects": val_ids.tolist(),
        "test_subjects": test_ids.tolist(),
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
    parser.add_argument("--input_dir", default="Dataset/BCI2A")
    parser.add_argument("--output_path", default="Dataset/BCI2A/BCI2A.npz")
    parser.add_argument("--tmin", type=float, default=0.0)
    parser.add_argument("--tmax", type=float, default=4.0)
    parser.add_argument("--resample", type=int, default=250)
    parser.add_argument("--val_subjects", type=int, default=1)
    parser.add_argument("--test_subjects", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--clip_value", type=float, default=8.0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preprocess_bci2a(
        input_dir=args.input_dir,
        output_path=args.output_path,
        tmin=args.tmin,
        tmax=args.tmax,
        resample=args.resample,
        val_subjects=args.val_subjects,
        test_subjects=args.test_subjects,
        seed=args.seed,
        clip_value=args.clip_value,
    )
