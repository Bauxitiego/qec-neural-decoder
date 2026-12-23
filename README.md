# Neural decoders for the surface code

A quantum computer needs error correction because its physical qubits fail about once in every thousand
operations. The surface code protects one logical qubit by using many physical ones, and a decoder uses
repeated parity measurements to estimate which errors occurred. The standard decoder is minimum-weight
perfect matching (MWPM). It is close to optimal when the errors are independent and their probabilities
are known. In a real device these conditions are not completely fulfilled.

This repository compares MWPM with four neural networks when the noise model given to MWPM is incorrect.
The total amount of noise is kept constant in all the experiments, and only its structure changes.

## Results

The tables show logical error rates at a physical error rate of 0.003. A lower value is better. Two
decoders are considered different only when their 95% confidence intervals do not overlap.

### Simulated noise at distance 3

| Noise | MWPM, correct model | MWPM, uniform model | Best network |
|---|---|---|---|
| Uniform | 0.00652 | 0.00652 | 0.00617 |
| Different rate for each qubit | 0.00639 | 0.00656 | 0.00591 |
| Crosstalk | 0.01531 | 0.02835 | 0.01536 |
| Both, strongest setting | 0.01974 | 0.03949 | 0.02006 |

When the error rate changes between qubits, using the uniform model has a small effect on MWPM. With
crosstalk, its error rate increases by up to a factor of 2.0. The networks do not receive a noise model,
and under crosstalk their error rate is similar to the one of MWPM with the correct model.

### Simulated noise at distance 5

MWPM has a lower error rate than the four networks in all the settings with this distance. The training
data was limited to 400,000 shots. In a separate experiment with the MLP, the ratio between its error rate
and the one of MWPM decreased from 12.1 with 120,000 shots to 3.3 with 800,000, and it was still
decreasing. The results at distance 5 therefore depend on the amount of training data.

### Data from Google Sycamore

| Distance | Rounds | No correction | MWPM | Correlated matching | Best network |
|---|---|---|---|---|---|
| 3 | 5 | 0.2934 | 0.1479 | 0.1376 | 0.1409 (transformer) |
| 3 | 25 | 0.4901 | 0.4302 | 0.4241 | 0.4864 (transformer) |
| 5 | 5 | 0.3869 | 0.1473 | 0.1275 | 0.2643 (GNN) |
| 5 | 25 | 0.5052 | 0.4318 | 0.4065 | 0.5052 (transformer) |

At distance 3 with 5 rounds, the difference between the transformer and MWPM is inside the confidence
intervals. In the other three experiments the networks are worse than MWPM. With 25 rounds, their result is
close to not applying any correction. Each experiment has only 35,000 shots for training.

All the values are in [`notes/RESULTS.md`](notes/RESULTS.md), which is generated from
`runs/RESULTS.json`.

## Method

The circuits and the syndromes were simulated with `stim`. The input of each network is the sequence of
parity measurements, and the output is whether the logical qubit was flipped.

| Decoder | Description |
|---|---|
| MWPM, correct model | Receives the error model of the circuit that generated the data |
| MWPM, uniform model | Receives the uniform error model for all the data |
| MLP | Fully connected network over the complete syndrome |
| ConvGRU | Convolution in each round and recurrence between rounds |
| GNN | Message passing on the detector graph used by MWPM |
| Transformer | Attention between the detectors of a round and recurrence between rounds, based on the idea of AlphaQubit |

The four networks have a similar number of parameters, and they use the same optimiser and number of
training steps.

Two types of noise were simulated. In the uniform case, all the qubits have the same error rate. In the
second case, each qubit has a different rate and correlated errors are added to pairs of neighbouring
qubits. Adding these errors also increases the total noise. In order to correct this, the base error rate
was reduced until the mean number of detection events was within about 2% of the uniform circuit.

Before training, two checks were made. The first one confirms that MWPM reproduces the known threshold of
the code, between 0.005 and 0.01. The second one confirms that the labels correspond to the syndromes.

## Errors found during development

The first and last rounds have fewer detectors than the others. At distance 3 the rounds have 4, 8, 8 and 4
detectors. Dividing the data in equal parts gives a valid shape with the measurements in the wrong round.
The rounds are now obtained from the detector coordinates of `stim`.

Giving more weight to the logical flips during training produced too many false positives. The networks are
now trained without weights, and the decision threshold is selected with the validation data.

The first version of the GNN did not know the position of each detector, and its error rate was close to not
applying any correction (0.063). After adding a learned vector for each position, it decreased to 0.011.

## How to run it

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest tests/ -q
./run_all.sh                   # baseline and label checks, experiments, analysis
```

The simulations do not need quantum hardware. The Sycamore data is downloaded with
`scripts/get_google_data.sh`. The complete experiments take several hours, and
`notebooks/colab_full_study.ipynb` runs them on a GPU in Colab. For a short test, reduce `QEC_MAX_SHOTS`.
`QEC_RUNS_DIR` changes the folder where the results are written.

The seeds are fixed and the versions are in `requirements.txt`. The results of the networks can have small
differences between devices.

## Repository

| Path | Content |
|---|---|
| `src/circuits.py`, `src/dataset.py` | Circuits, sampling and training data |
| `src/baseline.py`, `src/label_check.py` | Checks of MWPM and of the labels |
| `src/models.py`, `src/train.py` | Networks and training |
| `src/noise.py`, `src/regime_b.py` | Noise with different structure and constant total |
| `src/google_data.py`, `src/google_eval.py` | Evaluation with the Sycamore data |
| `runs/` | Results in JSON |
| `notes/` | Results and design notes |

## Limitations

Only distances 3 and 5 were studied, with one code and one model of crosstalk. The simulations do not
include leakage or changes of the device with time. The networks use known architectures.

Neural decoders for topological codes were proposed by Torlai and Melko (2017), and recurrent decoders by
Baireuther et al. (2018). AlphaQubit, from Google DeepMind and Google Quantum AI (2024), was trained with
much more data and obtained better results than matching on Sycamore data.

## License and citation

The code is under the MIT license.

```bibtex
@misc{qecneuraldecoder2026,
  title  = {Neural decoders for the surface code under noise-model mismatch},
  author = {Martínez-Valencia, Diego F.},
  year   = {2026},
  url    = {https://github.com/Bauxitiego/qec-neural-decoder}
}
```
