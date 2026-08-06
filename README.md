# Neural decoders for the surface code

When does a learned decoder beat minimum-weight perfect matching, and why?

Not "can a neural network decode the surface code" (it can, and that is established work).
The question here is narrower and more useful: MWPM is near-optimal when its noise model is
correct, so the interesting variable is what happens when it is not. Real devices have
per-qubit variation and crosstalk. Matching decodes on a graph of independent single-error
edges and structurally cannot represent that. This measures the resulting gap.

## Status

**Infrastructure complete and validated. Final results not in yet.**

| Stage | State |
|---|---|
| Circuits, sampling, data pipeline | Done |
| MWPM baseline, Gate 1 | Passed. Threshold reproduced between p = 0.005 and p = 0.01 |
| Label and alignment checks, Gate 2 | Passed |
| Three architectures, training loop | Done |
| Regime A sweep | Running |
| Regime B sweep | Not started |
| Final tables and figure | Pending |

The hypothesis under test is that matching wins under uniform noise and loses under
correlated noise at matched total error rate. That is what the design predicts and what a
small pilot suggested, but a pilot at a fraction of the training budget is not a result, and
nothing here claims one until the full sweep lands. Run `python src/analyze.py` for whatever
is currently measured.

## What a reader from machine learning needs to know

Quantum bits fail roughly once in a thousand operations. Useful computation needs error rates
near one in 10^15, so the gap is closed by encoding one *logical* qubit across many physical
ones and repeatedly measuring parity checks. Those checks are called the syndrome. They tell
you something went wrong without telling you what, and they are themselves noisy.

A decoder reads the syndrome and infers the error. Framed as machine learning, this is binary
sequence classification: the input is a stack of noisy parity measurements over several time
steps, roughly 24 to 144 binary channels here, and the output is whether the logical qubit
flipped. Labels are exact because the simulator knows the truth.

The classical decoder to beat, minimum-weight perfect matching, treats the syndrome as a graph
and finds the lightest set of edges explaining the observed detections. It is near-optimal
when errors are independent and its noise model is accurate. Both assumptions fail on real
hardware, and that failure is what this project measures.

## Reproduce

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest tests/ -q     # 34 tests, about 35 seconds
./run_all.sh                   # gates, both sweeps, analysis
```

Everything is classically simulated. No quantum hardware, no downloads, no API keys, no
accounts. `requirements.txt` pins every version the reported numbers were produced with.

Runtimes on an Apple M5, 16GB:

| Stage | Time |
|---|---|
| Unit tests | 35 s |
| Gate 1, MWPM baseline | ~3 min |
| Gate 2, label checks | ~1 min |
| Regime A sweep, 8 configs x 3 models | ~1.5 h |
| Regime B sweep, 12 configs x 3 models | ~2 h |

Reduce `QEC_MAX_SHOTS` for a fast smoke run. Set `QEC_RUNS_DIR` to write results somewhere
other than `runs/`, which is what CI does so that a reduced-shot run cannot overwrite
reported results with weaker ones.

### Determinism

Seeds are fixed throughout: training, validation and test splits use distinct fixed seeds,
model initialisation is seeded per run, and the noise realisation in regime B is seeded.
Sampling is drawn fresh from `stim` rather than cached, because a stale cache silently reused
after a circuit change is a worse failure than a few seconds of regeneration.

Exact reproduction of neural results additionally requires the same PyTorch version and
backend. MPS and CUDA differ in floating-point reduction order, so numbers move in the last
digit or two across hardware. The gates, the MWPM baseline and every unit test are fully
deterministic.

### Tests and CI

`tests/test_pipeline.py` covers the invariants that would otherwise fail silently: ragged
round widths, reshape conservation, that padding cannot reach a model's output, detector
graph normalisation, Wilson intervals at zero errors, threshold selection, capacity matching
across architectures, and that regime B calibration actually holds total noise fixed. Every
one corresponds to something that went wrong during development or an assumption whose
violation would produce believable numbers.

GitHub Actions runs the unit tests plus both gates at reduced shot counts on every push.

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
src/circuits.py       surface code circuits, sampling, ragged-round reshape
src/dataset.py        train/val/test splits, detector graph from the error model
src/baseline.py       MWPM via sinter, Gate 1
src/gate2.py          trivial decoder floor, label sanity, Gate 2
src/models.py         MLP, ConvGRU, GNN
src/train.py          training loop, threshold selection, evaluation
src/noise.py          regime B noise, and the calibration that holds total noise fixed
src/regime_b.py       the main experiment
src/analyze.py        tables, error suppression, figure
tests/                invariants that would otherwise fail silently
runs/                 result JSON, committed so numbers are checkable without a rerun
notes/GATE1.md        the baseline validation record
run_all.sh            gates, both sweeps, analysis, in order
requirements.txt      pinned versions the reported numbers came from
```

## Honest scope

- Distance 3 and 5 only. Distance 7 and above is where this stops fitting on a laptop.
- One code, one decoder family, one crosstalk model. The crossover is a property of this
  setup, not a universal constant.
- The architectures are known architectures. The measurement is the contribution, not the
  method. State of the art is AlphaQubit, which used vastly more compute and real device data.
- Simulated noise throughout. Real hardware noise includes leakage and drift, neither modelled
  here.
- No real device data. Google Quantum AI has published surface code experimental data, and
  testing against it would strengthen this considerably. Not done yet.

## Related work

Neural decoding of topological codes goes back to Torlai and Melko (2017) and Baireuther and
colleagues (2018), who introduced recurrent decoders. Varsamopoulos and Chamberland extended
the architectures. The current state of the art is AlphaQubit, from Google DeepMind and
Google Quantum AI, published in Nature in 2024, which trained a transformer decoder on
Sycamore data and beat matching at code distances well beyond anything here.

This project is not competitive with that work and does not try to be. It is a small-scale,
fully reproducible study of one specific question: how the learned-versus-matching gap
responds to noise-model mismatch, with total noise held fixed.

## License and citation

MIT. Simulated data only, no personal or proprietary content.

```bibtex
@misc{qecneuraldecoder2026,
  title  = {Neural decoders for the surface code under noise-model mismatch},
  author = {Martínez-Valencia, Diego F.},
  year   = {2026},
  url    = {https://github.com/Bauxitiego/qec-neural-decoder}
}
```
