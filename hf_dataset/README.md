---
license: cc-by-4.0
task_categories:
  - tabular-classification
  - time-series-forecasting
language:
  - en
tags:
  - quantum-computing
  - quantum-error-correction
  - surface-code
  - syndrome-decoding
  - physics
  - sequence-classification
pretty_name: "Surface Code Syndromes: Google Sycamore, ML-ready"
size_categories:
  - 1M<n<10M
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.parquet
      - split: validation
        path: validation.parquet
      - split: test
        path: test.parquet
---

# Surface code syndromes from Google Sycamore

This dataset contains measurements of quantum error correction from the Sycamore processor of Google Quantum AI,
in a format that can be used directly to train a model. The measurements are not new. They were published by
Google under CC BY 4.0 together with the 2023 Nature article cited below. The changes made here are a table with
one row for each shot, fixed splits, the information needed to reshape each row, and the predictions of the
decoders published by Google.

The original data is given as bit-packed `.b8` files in 130 folders. In order to recover the order of the
measurements in time, the coordinates of the detectors have to be read from the `stim` circuits. In this version
that step is already done.

## Task

Each row is one shot of an experiment. The input is the syndrome, a binary time series with the parity
measurements of each round. The label says whether the logical qubit was flipped. The task is therefore a binary
classification of sequences.

```python
from datasets import load_dataset
import numpy as np

ds = load_dataset("Bauxitiego/surface-code-syndromes")
row = ds["train"][0]
syndrome = np.array(row["syndrome"], np.uint8).reshape(row["time_steps"], row["width"])
label = row["label"]
```

## Columns

| Column | Type | Description |
|---|---|---|
| `experiment` | string | Name of the original folder, for example `surface_code_bZ_d5_r25_center_5_5` |
| `basis` | string | Memory basis, `X` or `Z` |
| `distance` | int8 | Code distance, 3 or 5 |
| `rounds` | int16 | Number of rounds, odd values from 1 to 25 |
| `time_steps` | int8 | First dimension of the syndrome, equal to `rounds + 1` |
| `width` | int16 | Second dimension of the syndrome, equal to the size of the widest round |
| `round_widths` | list[uint8] | Number of detectors in each time step |
| `syndrome` | list[uint8] | Syndrome as a flat list of size `time_steps * width`, padded with zeros |
| `label` | uint8 | 1 if the logical qubit was flipped |
| `pymatching` | uint8 | Prediction of minimum-weight perfect matching |
| `correlated_matching` | uint8 | Prediction of correlated matching |
| `tensor_network` | uint8 | Prediction of the tensor network decoder, null where it was not run |

### Padding

The rounds do not have the same number of detectors. The first time step only has the stabilisers of the memory
basis, and the last one comes from the measurement of the data qubits. Both have half the width of the other
rounds. For example, the widths at distance 5 with 25 rounds are `[12, 24, 24, ..., 24, 12]`.

The shorter rounds are padded with zeros on the right. These zeros are different from a detector that did not
detect an event, and a model should not use them. The mask can be obtained from `round_widths`:

```python
mask = np.zeros((row["time_steps"], row["width"]), np.uint8)
for t, w in enumerate(row["round_widths"]):
    mask[t, :w] = 1
```

## Reference decoders

Google published the predictions of three decoders for each shot. Their error rates can be calculated without
installing a decoder:

```python
import numpy as np
sub = ds["test"].filter(lambda r: r["distance"] == 5 and r["rounds"] == 25 and r["basis"] == "Z")
label = np.array(sub["label"])
for name in ("pymatching", "correlated_matching"):
    print(name, (np.array(sub[name]) != label).mean())
```

The next table shows the logical error rates at distance 5 with 25 rounds in the Z basis, for the 10,000 shots of
the test split.

| Decoder | Logical error rate |
|---|---|
| Always predict "no flip" | 0.5098 |
| pymatching | 0.4399 |
| Correlated matching | 0.4028 |

The values are high because the errors accumulate during the 25 rounds. The tensor network decoder is close to
optimal for these circuits, and it is a more difficult reference than pymatching.

## Splits

| Split | Rows |
|---|---|
| train | 4,550,000 |
| validation | 650,000 |
| test | 1,300,000 |

The proportions are 70%, 10% and 20% inside each experiment. The shots were shuffled with a fixed seed (20260806)
before the split. The original order is the order of acquisition, and the calibration of the device changes with
time. Without shuffling, the training and test data would come from different periods.

There are 130 experiments: two bases, distances 3 and 5, and odd numbers of rounds from 1 to 25. The distance 3
experiments were made in four positions of the chip.

## Limitations

- The data comes from one device in 2022. The error rates of current devices are lower.
- Only distances 3 and 5 are included. The experiment at distance 7 (2024) is a different release.
- Each experiment has 50,000 shots, which is a small number for training large models.
- The physical error rate cannot be changed, because the data comes from a real device.
- The four positions at distance 3 have different noise. A decoder trained with all of them together can be worse
  than one decoder for each position.

## Citation

The original article should be cited when this data is used.

```bibtex
@article{google2023suppressing,
  title   = {Suppressing quantum errors by scaling a surface code logical qubit},
  author  = {{Google Quantum AI}},
  journal = {Nature},
  volume  = {614},
  pages   = {676--681},
  year    = {2023},
  doi     = {10.1038/s41586-022-05434-1}
}
```

The original data is in [zenodo.org/records/6804040](https://zenodo.org/records/6804040).

## License

CC BY 4.0, the same license as the original data. Attribution to Google Quantum AI is required.

The conversion and training code is on [GitHub](https://github.com/Bauxitiego/qec-neural-decoder), and the trained models are in
[Bauxitiego/surface-code-neural-decoder](https://huggingface.co/Bauxitiego/surface-code-neural-decoder).
