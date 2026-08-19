# Fourth decoder: a recurrent syndrome transformer

19 Aug 2026. Extension to the existing MLP / ConvGRU / GNN comparison, not a new project.

## Why

RESULTS.md already shows the gap this targets: on real Sycamore device data at d=5 and at
d=3/25 rounds, MWPM beats every neural decoder here. AlphaQubit (Shutty et al., *Nature*,
Nov 2024, arXiv:2310.05900) is DeepMind's published answer to exactly that regime — a
recurrent, transformer-based decoder that beat prior state-of-the-art specifically on real
Sycamore data at d=3 and d=5. Three ideas in their architecture, none combined here yet:

- **Local structure**: ConvGRU already has this (convolution across neighbouring detectors).
- **Structured spatial message-passing**: the GNN already has this (message passing on the
  detector-error-model graph).
- **Global spatial attention within a round, plus a persistent per-stabilizer state carried
  across rounds**: neither existing model has this. ConvGRU's convolution only reaches nearby
  detectors; the GNN's message-passing only reaches detectors joined by a shared error
  mechanism. A single physical fault can produce a long error chain connecting detectors on
  opposite sides of the lattice, which forces both existing models to relay that correlation
  across several hops or several rounds rather than seeing it directly. This is the specific
  piece AlphaQubit adds, and the specific piece worth testing here.

Honest ceiling: the architecture idea is DeepMind's, and their model is pretrained on far
larger synthetic corpora before fine-tuning on hardware data than this project can match.
What's real: a faithful, smaller-scale version of the same architectural idea, run through
this repo's own honest evaluation (regime A, regime B, real device), directly comparable to
the three models and the MWPM baseline already in RESULTS.md.

## The correctness question that shaped the design

Checked before designing anything, not assumed: does array index `w` in the padded
`[time, width]` tensor mean the same physical stabilizer across rounds? Pulled real detector
coordinates from stim (`circuit.get_detector_coordinates()`, format `[x, y, round]`).

Within same-width rounds it does — round 1 index 1 is `(2,2,1)`, round 2 index 1 is
`(2,2,2)`, same `(x,y)`, next round. But the first and last rounds have fewer detectors
(Z-stabilizers only, then data-qubit measurements), and there index alignment breaks: round 0
index 0 is `(0,4)`, round 1 index 0 is `(2,0)` — different physical locations. A recurrent
state that naively carries "index w" forward across a width change would silently merge the
histories of unrelated stabilizers exactly at the boundary where the code structure changes.
That would train and produce a number without any error message, which is worse than a crash.

Fix: state is indexed by physical `(x, y)` coordinate, not by padded array position. A new
`circuits.py` helper builds the canonical set of every `(x, y)` that appears in any round for
a given config, and a per-round mapping from that round's local detector index to its slot in
the canonical set. The recurrent state has one entry per canonical physical location; a round
only updates the entries for stabilizers it actually measures that round, and leaves the rest
unchanged (not zeroed) — a round that skips a stabilizer isn't evidence that stabilizer's
state should reset, it just wasn't measured this round.

## Architecture

`SyndromeTransformer`, added to `src/models.py` alongside the other three, same interface
(`build()`, `set_mask()`, forward on `[batch, time, width]`, output one logit).

Per round: embed each live detector's 0/1 value, add a learnable per-canonical-slot identity
embedding (same reasoning as the GNN's `position` parameter — attention has no inherent sense
of which detector is which, only what it currently contains), run through a small
`TransformerEncoderLayer` (self-attention + FFN) with padding excluded via
`src_key_padding_mask` so absent detectors can't be attended to or contribute a value. Update
the canonical per-location state with a `GRUCell`, applied per-slot in parallel — pooling
before the recurrent update was already tried and rejected for ConvGRU (its docstring: pooling
"discards which detector fired and the model stalled"), so this doesn't repeat that mistake.
Final readout: mean+max pool over the final state (matching the GNN's pooling choice), into
the same two-layer head shape the other three use.

## Parameter budget

Measured from the existing three, `src/models.py __main__`: 140K-193K depending on config,
held within 1.14x spread. Target: land in the same range, tune channel width / layer count /
feedforward size until `python models.py` reports the new model within the same discipline
the other three already hold each other to. Comparing a bigger model to three smaller ones
would measure capacity, not the architectural idea.

## Gates

- **Gate A** — coordinate-indexed recurrence is correct: unit test that a detector's physical
  `(x,y)` identity is preserved across a width change (round 0 to round 1), not just at
  same-width boundaries where the bug wouldn't show up.
- **Gate B** — parameter budget: new model lands within 2x of the existing three, both d=3
  and d=5 configs, via the existing `__main__` spread check.
- **Gate C** — regime A (uniform noise, the control): full sweep across the same
  distance/error-rate grid already in RESULTS.md, honest comparison including where it loses.
- **Gate D** — regime B (per-qubit spread + correlated errors): same.
- **Gate E** — real Sycamore device data: the regime that actually motivates this, where
  MWPM currently wins. Report honestly whichever way it goes.

## What "done" looks like

`RESULTS.md` regenerated with a fifth column. Blog update (not a new post, an addition to the
existing decoder series) reporting the real outcome at Gate E specifically, since that's the
regime the whole extension exists to test.
