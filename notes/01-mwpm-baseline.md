# Validation of the MWPM baseline

6 August 2026. Script: `python src/baseline.py`

The networks are compared with minimum-weight perfect matching (MWPM). Before training any network, it was verified that this decoder reproduces the known
behaviour of the surface code. For low physical error rates, a larger distance should decrease the logical error rate. For high rates it should increase it. The
rate where the behaviour changes is the threshold.

## Results

The experiment uses the rotated surface code with memory in the Z basis, a number of rounds equal to the distance, and uniform depolarising noise. The errors were
decoded with `pymatching` 2.4.0. Each configuration was simulated until 200,000 shots or 2,000 logical errors were reached. The intervals are 95% Wilson intervals.

| p | Distance 3 | Distance 5 | Ratio | Larger distance |
|---|---|---|---|---|
| 0.001 | 0.00077 | 0.00013 | 0.16 | lower error |
| 0.002 | 0.00301 | 0.00105 | 0.35 | lower error |
| 0.003 | 0.00665 | 0.00326 | 0.49 | lower error |
| 0.005 | 0.01786 | 0.01401 | 0.78 | lower error |
| 0.007 | 0.03241 | 0.03504 | 1.08 | no clear difference |
| 0.010 | 0.05859 | 0.08310 | 1.42 | higher error |

At p = 0.007 the intervals of both distances overlap. The threshold is therefore between 0.005 and 0.01, which is consistent with the values published for this type of
noise. At p = 0.001, the logical error rate is about 6 times lower with distance 5 than with distance 3.

## Error found in the data

The first version of `to_time_series` divided the detection events in equal parts, assuming the same number of detectors in each round. This is incorrect. The first round
only has the Z stabilisers and the last one comes from the measurement of the data qubits. The rounds have 4, 8, 8 and 4 detectors at distance 3, and 12, 24, 24, 24, 24 and
12 at distance 5.

The total number of detectors can be divided by the number of rounds in both cases, so the program did not give an error. However, the measurements were assigned to incorrect
rounds. The rounds are now obtained from the coordinates of the detectors in `stim`. The shorter rounds are padded with zeros, and a mask identifies the real detectors.

Three assertions verify this step: the padding contains no data, the mask includes all the detectors, and the total number of detection events does not change.
