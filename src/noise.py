"""Regime B: non-uniform and correlated noise.

Regime A gives every qubit and gate the same error rate, which is exactly the model MWPM's
detector error model assumes. Matching is near-optimal there, so it is the control.

Real devices are not like that. Error rates vary qubit to qubit by an order of magnitude,
and crosstalk correlates errors between physical neighbours. Matching decodes on a graph of
independent single-mechanism edges, so correlated multi-qubit errors are something it
structurally cannot represent. That mismatch is what a learned decoder can absorb, and
measuring the resulting gap is the point of this project.

Two knobs, both zero at regime A:

- `spread`: lognormal scatter on per-qubit error rates, so rates vary across the device
- `crosstalk`: probability of a correlated X error on a pair of neighbouring qubits
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import stim

from circuits import Config, build_circuit


@dataclass(frozen=True)
class NoiseB:
    spread: float = 0.0
    crosstalk: float = 0.0
    seed: int = 7

    @property
    def label(self) -> str:
        return f"s{self.spread:g}_x{self.crosstalk:g}"

    @property
    def is_uniform(self) -> bool:
        return self.spread == 0.0 and self.crosstalk == 0.0


def neighbour_pairs(circuit: stim.Circuit) -> list[tuple[int, int]]:
    """Physically adjacent qubit pairs, from the circuit's own coordinates.

    Adjacency is Euclidean distance up to sqrt(2) on stim's coordinate grid, which covers
    both edge and diagonal neighbours in the rotated layout. Crosstalk is a nearest-neighbour
    effect, so pairing arbitrary qubits would model something that does not happen.
    """
    coords = circuit.get_final_qubit_coordinates()
    items = sorted(coords.items())
    pairs = []
    for i, (qa, ca) in enumerate(items):
        for qb, cb in items[i + 1 :]:
            d2 = sum((x - y) ** 2 for x, y in zip(ca, cb))
            if 0 < d2 <= 2.0 + 1e-9:
                pairs.append((qa, qb))
    return pairs


def build_circuit_b(cfg: Config, noise: NoiseB) -> stim.Circuit:
    """Uniform circuit with extra per-qubit and correlated error mechanisms injected.

    Extra noise is appended at every TICK, so it applies once per syndrome extraction step
    rather than only at the start. A one-off error at the beginning would be washed out by
    later rounds and would not model a persistently miscalibrated device.
    """
    base = build_circuit(cfg).flattened()
    if noise.is_uniform:
        return base

    coords = base.get_final_qubit_coordinates()
    qubits = sorted(coords)
    rng = np.random.default_rng(noise.seed)

    # Per-qubit rates, lognormal around the base rate, clipped to stay a valid probability.
    # Mean of the multiplier is held at 1 so that raising `spread` changes the shape of the
    # distribution without also raising the average error rate. Otherwise the comparison
    # would confound correlation with simply more noise.
    if noise.spread > 0:
        mult = rng.lognormal(mean=-0.5 * noise.spread**2, sigma=noise.spread, size=len(qubits))
        rates = np.clip(cfg.p * mult, 1e-6, 0.30)
    else:
        rates = np.full(len(qubits), 0.0)

    pairs = neighbour_pairs(base) if noise.crosstalk > 0 else []

    out = stim.Circuit()
    for instruction in base:
        out.append(instruction)
        if instruction.name != "TICK":
            continue
        for q, rate in zip(qubits, rates):
            if rate > 0:
                out.append("DEPOLARIZE1", [q], float(rate))
        for qa, qb in pairs:
            out.append(
                "CORRELATED_ERROR",
                [stim.target_x(qa), stim.target_x(qb)],
                float(noise.crosstalk),
            )
    return out


def syndrome_density(circuit: stim.Circuit, shots: int = 20_000, seed: int = 99) -> float:
    dets, _ = circuit.compile_detector_sampler(seed=seed).sample(
        shots=shots, separate_observables=True
    )
    return float(dets.mean())


def calibrated_circuit(cfg: Config, noise: NoiseB, tol: float = 0.002) -> tuple[stim.Circuit, float]:
    """Scale the base error rate so regime B carries the same total noise as regime A.

    Injecting extra mechanisms on top of an unchanged uniform circuit raises the overall
    error rate, so a "correlated noise" arm would really be a "more noise" arm and the
    comparison would prove nothing. Instead the base rate is scaled down until the mean
    detection event density matches regime A at the same nominal p.

    Returns the circuit and the scale that was applied.
    """
    target = syndrome_density(build_circuit(cfg))
    if noise.is_uniform:
        return build_circuit(cfg), 1.0

    lo, hi = 0.001, 1.0
    best = build_circuit_b(cfg, noise)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        # Scale crosstalk with the base rate too. It is an absolute probability, not a
        # multiple of p, so leaving it fixed puts a floor on total noise that the search
        # cannot get under and the strongest settings never reach the target density.
        scaled = NoiseB(noise.spread, noise.crosstalk * mid, noise.seed)
        candidate = build_circuit_b(Config(cfg.distance, cfg.rounds, cfg.p * mid), scaled)
        density = syndrome_density(candidate)
        best = candidate
        if abs(density - target) / target < tol:
            return candidate, mid
        if density > target:
            hi = mid
        else:
            lo = mid
    return best, 0.5 * (lo + hi)


SWEEP = [
    NoiseB(0.0, 0.0),
    NoiseB(1.0, 0.0),
    NoiseB(1.75, 0.0),
    NoiseB(0.0, 0.0005),
    NoiseB(1.0, 0.0005),
    NoiseB(1.75, 0.0015),
]


if __name__ == "__main__":
    for d in (3, 5):
        cfg = Config(d, d, 0.003)
        base = build_circuit(cfg)
        pairs = neighbour_pairs(base)
        print(f"d={d}  qubits={base.num_qubits}  neighbour pairs={len(pairs)}")
        target = syndrome_density(base)
        print(f"   regime A syndrome density {target:.4f}, matched by every row below")
        for noise in SWEEP:
            c, scale = calibrated_circuit(cfg, noise)
            sampler = c.compile_detector_sampler(seed=11)
            dets, obs = sampler.sample(shots=50_000, separate_observables=True)
            assert c.num_detectors == base.num_detectors, "detector count must not change"
            drift = (dets.mean() - target) / target
            print(
                f"   {noise.label:>16}  scale {scale:>5.3f}  density {dets.mean():.4f} "
                f"({drift:+.1%})  flip {obs[:, 0].mean():.4f}"
            )
        print()
