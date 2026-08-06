"""Build an ML-ready Hugging Face dataset from Google's surface code release.

Google's data is excellent and almost unusable from a machine learning workflow. It ships as
bit-packed `.b8` files spread across 130 directories, keyed by a naming convention, with the
detector layout recoverable only by parsing the accompanying stim circuits. Loading it means
knowing what a detector error model is before you can look at a single label.

This converts it into something you can `load_dataset` and train on in five lines, without
losing anything: every shot keeps its ground-truth label, the reshaping metadata needed to
recover the time-series structure, and the predictions from all three decoders Google ran, so
baselines come for free rather than requiring a decoder install.

Source data: Google Quantum AI, "Suppressing quantum errors by scaling a surface code logical
qubit", Nature 614, 676-681 (2023). https://zenodo.org/records/6804040, CC-BY-4.0.
Redistribution is explicitly permitted with attribution; the dataset card carries it.

Splits use the same seed as the rest of this project, so numbers here and in the repo are
directly comparable.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from google_data import available, detector_rounds, load, to_time_series  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "hf_dataset"
SEED = 20260806
TRAIN_FRAC, VAL_FRAC = 0.70, 0.10

PREDICTIONS = {
    "pymatching": "obs_flips_predicted_by_pymatching.01",
    "correlated_matching": "obs_flips_predicted_by_correlated_matching.01",
    "tensor_network": "obs_flips_predicted_by_tensor_network_contraction.01",
}


def read_predictions(directory: Path, n: int) -> dict[str, np.ndarray | None]:
    out: dict[str, np.ndarray | None] = {}
    for name, filename in PREDICTIONS.items():
        path = directory / filename
        if not path.exists():
            out[name] = None
            continue
        arr = np.array([int(x) for x in path.read_text().split()], dtype=np.uint8)
        if arr.shape[0] != n:
            raise ValueError(f"{directory.name}: {name} has {arr.shape[0]} rows, expected {n}")
        out[name] = arr
    return out


def build() -> None:
    OUT.mkdir(exist_ok=True)
    experiments = available("Z") + available("X")
    if not experiments:
        raise SystemExit("no data. Run scripts/get_google_data.sh first.")

    rng = np.random.default_rng(SEED)
    tables: dict[str, list[pa.Table]] = {"train": [], "validation": [], "test": []}
    manifest = []

    for exp in experiments:
        dets, obs = load(exp)
        series, mask = to_time_series(dets, exp)
        widths = [len(g) for g in detector_rounds(exp)]
        flat = series.reshape(series.shape[0], -1)
        preds = read_predictions(exp.directory, len(obs))

        # Shots are shuffled before splitting. Device shots arrive in acquisition order and
        # calibration drifts over a run, so an unshuffled split would put different periods
        # of the experiment in train and test.
        order = rng.permutation(len(obs))
        a = int(len(order) * TRAIN_FRAC)
        b = int(len(order) * (TRAIN_FRAC + VAL_FRAC))

        for split, idx in (("train", order[:a]), ("validation", order[a:b]), ("test", order[b:])):
            columns = {
                "experiment": pa.array([exp.directory.name] * len(idx)),
                "basis": pa.array([exp.basis] * len(idx)),
                "distance": pa.array([exp.distance] * len(idx), type=pa.int8()),
                "rounds": pa.array([exp.rounds] * len(idx), type=pa.int16()),
                "time_steps": pa.array([series.shape[1]] * len(idx), type=pa.int8()),
                "width": pa.array([series.shape[2]] * len(idx), type=pa.int16()),
                "round_widths": pa.array([widths] * len(idx), type=pa.list_(pa.uint8())),
                "syndrome": pa.array(list(flat[idx]), type=pa.list_(pa.uint8())),
                "label": pa.array(obs[idx], type=pa.uint8()),
            }
            for name, arr in preds.items():
                columns[name] = pa.array(
                    arr[idx] if arr is not None else [None] * len(idx), type=pa.uint8()
                )
            tables[split].append(pa.table(columns))

        manifest.append({
            "experiment": exp.directory.name, "basis": exp.basis,
            "distance": exp.distance, "rounds": exp.rounds, "shots": int(len(obs)),
            "detectors": exp.detectors, "time_steps": int(series.shape[1]),
            "width": int(series.shape[2]), "round_widths": widths,
            "padded_slots": int(series.shape[1] * series.shape[2] - exp.detectors),
            "logical_flip_rate": float(obs.mean()),
            "decoders": [k for k, v in preds.items() if v is not None],
        })
        print(f"  {exp.directory.name:<34} d{exp.distance} r{exp.rounds:<3} "
              f"{len(obs):>6,} shots  {series.shape[1]}x{series.shape[2]}")

    total = 0
    for split, parts in tables.items():
        table = pa.concat_tables(parts)
        path = OUT / f"{split}.parquet"
        pq.write_table(table, path, compression="zstd")
        total += path.stat().st_size
        print(f"\n{split:>11}: {table.num_rows:,} rows -> {path.stat().st_size/1e6:.1f} MB")

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\ntotal {total/1e6:.1f} MB across {len(experiments)} experiments")


if __name__ == "__main__":
    build()
