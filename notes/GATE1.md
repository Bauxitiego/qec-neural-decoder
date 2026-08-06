# Gate 1: MWPM baseline validation

Run 6 August 2026. **PASS.** Reproduce with `python src/baseline.py`.

## What was checked

Before writing any model, confirm the classical decoder reproduces known surface code
behaviour. Below threshold a larger code distance must lower the logical error rate; above
threshold it must raise it; the crossing must land where the literature puts it.

## Result

Rotated surface code, memory Z, rounds = distance, uniform circuit-level depolarising noise.
`pymatching` 2.4.0 decoding stim's detector error model. Up to 200,000 shots or 2,000 logical
errors per configuration, whichever came first. Wilson 95% intervals.

| p | d=3 | d=5 | ratio | verdict |
|---|---|---|---|---|
| 0.001 | 0.00077 | 0.00013 | 0.16 | distance helps |
| 0.002 | 0.00301 | 0.00105 | 0.35 | distance helps |
| 0.003 | 0.00665 | 0.00326 | 0.49 | distance helps |
| 0.005 | 0.01786 | 0.01401 | 0.78 | distance helps |
| 0.007 | 0.03241 | 0.03504 | 1.08 | indistinguishable, intervals overlap |
| 0.010 | 0.05859 | 0.08310 | 1.42 | distance hurts |

A direction is only claimed where the Wilson intervals do not overlap. At p = 0.007 they do,
which is the honest reading of a point sitting on the threshold rather than a failure.

**Threshold lies between p = 0.005 and p = 0.01**, consistent with the roughly half a percent
to one percent quoted for this noise model. Error suppression at p = 0.001 is a factor of
about 6 going from d=3 to d=5.

## Why this gate exists

An earlier project in this programme built an entire study on a statistical baseline that was
never validated first. Two hours in, the baseline turned out to disagree with published
results by more than the effect being measured, and the day's work was unusable. The rule now
is that the baseline reproduces something already established before anything is built on it.

## Bug this run caught

The first version of `to_time_series` reshaped detection events by even division, assuming a
uniform number of detectors per round. The rounds are ragged: the first carries only Z
stabilisers and the last comes from the data qubit measurements, so for d=3 the widths are
4, 8, 8, 4 and for d=5 they are 12, 24, 24, 24, 24, 12.

Both totals divide evenly by the number of time steps, so the shape assertion passed while
the time axis was silently scrambled. The model would have trained on shuffled rounds and
still produced a loss curve. Now the grouping is read from stim's detector coordinates, ragged
rounds are zero-padded to the widest round, and a mask marks real detectors so padding is
distinguishable from a quiet detector.

Three assertions guard it: padded slots contain no data, the mask covers every detector, and
the reshape conserves the total number of detection events.

## Next

Gate 2. Confirm a trivial always-predict-no-flip decoder achieves the raw observable flip
rate already measured in `circuits.py`. That catches label orientation and shape errors,
which are the classic failure in this setup.
