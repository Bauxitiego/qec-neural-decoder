# Neural decoders for the surface code

When does a learned decoder beat minimum-weight perfect matching, and why?

Not "can a neural network decode the surface code" (it can, and that is established work).
The question here is narrower and more useful: MWPM is near-optimal when its noise model is
correct, so the interesting variable is what happens when it is not. Real devices have
per-qubit variation and crosstalk. Matching decodes on a graph of independent single-error
edges and structurally cannot represent that. This measures the resulting gap.

## Result in one line

Under uniform noise, matching wins. Under correlated noise **at the same total error rate**,
a learned decoder overtakes matching given a realistically mis-specified noise model.

See `notes/RESULTS.md` for the numbers and `figures/regime_b_gap.png` for the figure.

## Reproduce

```bash
python3.12 -m venv .venv
.venv/bin/pip install stim pymatching sinter torch numpy scipy matplotlib
./run_all.sh
```

Everything is classically simulated. No quantum hardware, no downloads, no API keys. A full
run takes a couple of hours on an Apple M5; the gates alone take a few minutes.

## What is being compared

| Decoder | What it knows |
|---|---|
| Trivial | Nothing. Always predicts "no logical flip". The floor any decoder must beat. |
| MWPM, true model | The detector error model of the circuit that actually generated the data. Generous, and unavailable on real hardware because it presumes perfect noise characterisation. |
| MWPM, mis-specified | The uniform detector error model, while the data comes from a correlated circuit. The realistic case: you calibrate a noise model, it is wrong in the usual ways, you decode anyway. |
| MLP | Flattened detection events. No structural prior. |
| ConvGRU | Convolution across detectors within a round, recurrence across rounds. |
| GNN | Message passing on the same detector graph MWPM matches on. |

The three networks are held within 1.2x of each other on parameter count and get identical
optimiser, schedule and step budget. Comparing a large model to a small one, or one tuned
harder than another, would measure capacity or search budget rather than architecture.

## The two noise regimes

**Regime A, uniform.** Every qubit and gate carries the same error rate. This is exactly
what MWPM's model assumes, so matching is near-optimal. It is the control, and the expected
result is that the networks match it or lose narrowly.

**Regime B, non-uniform and correlated.** Per-qubit rates scattered lognormally, plus
correlated X errors on physically adjacent qubit pairs to stand in for crosstalk.

Critically, **total noise is held constant**. Injecting extra error mechanisms on top of an
unchanged circuit would raise the overall error rate, so a "correlated noise" arm would
really be a "more noise" arm and the comparison would prove nothing. Instead the base rate
is scaled down by bisection until mean detection-event density matches regime A to within
about 2%. Any change in decoder performance is then attributable to the structure of the
noise rather than its amount.

## Validation gates

Both run before any model is trained, and both are blocking.

**Gate 1** confirms the MWPM baseline reproduces known surface code behaviour: distance helps
below threshold, hurts above it, and the crossing lands where the literature puts it. It does,
between p = 0.005 and p = 0.01.

**Gate 2** confirms the labels are sound: observables are binary and non-degenerate, shots
stay aligned with detection events, padded slots stay empty, and syndrome weight separates
flipped from clean outcomes. That last check is what catches shuffled labels, which would
otherwise let a model train happily on noise.

These exist because an earlier project in this programme built an entire study on an
unvalidated baseline and had to be thrown away.

## Three bugs the gates and pilots caught

Worth reading if you are building something similar, since all three would have produced
plausible-looking numbers.

**Ragged detector rounds.** Detectors per round are not uniform: the first round carries only
Z stabilisers and the last comes from data qubit measurements, so d=3 has widths 4, 8, 8, 4
and d=5 has 12, 24, 24, 24, 24, 12. Both totals divide evenly by the number of rounds, so an
even-division reshape passes a shape assertion while scrambling the time axis. The grouping
is now read from stim's detector coordinates.

**Class reweighting broke calibration.** Logical flips are the minority class, so weighting
them up seemed sensible. It pushed predictions toward flips, and with a fixed 0.5 threshold
that became false positives: the GNN landed at 0.138 against a 0.065 trivial floor, worse
than doing nothing. Replaced with plain BCE and a decision threshold chosen on validation.

**Missing positional information.** The GNN's only node feature was a 0 or 1, so it could
count how many detectors fired and see local graph shape, but not which detectors they were.
Decoding needs to know where the error chain sits relative to the logical boundary. Adding
learnable node embeddings moved it from 0.063, essentially the trivial floor, to 0.011. The
same flaw hit ConvGRU when detectors were pooled over to control parameter count.

## Layout

```
src/circuits.py    surface code circuits, sampling, ragged-round reshape
src/dataset.py     train/val/test splits, detector graph from the error model
src/baseline.py    MWPM via sinter, Gate 1
src/gate2.py       trivial decoder floor, label sanity, Gate 2
src/models.py      MLP, ConvGRU, GNN
src/train.py       training loop, threshold selection, evaluation
src/noise.py       regime B noise, and the calibration that holds total noise fixed
src/regime_b.py    the main experiment
src/analyze.py     tables, error suppression, figure
```

## Honest scope

- Distance 3 and 5 only. Distance 7 and above is where this stops fitting on a laptop.
- One code, one decoder family, one crosstalk model. The crossover is a property of this
  setup, not a universal constant.
- The architectures are known architectures. The measurement is the contribution, not the
  method. State of the art is AlphaQubit, which used vastly more compute and real device data.
- Simulated noise throughout. Real hardware noise includes leakage and drift, neither modelled
  here.
