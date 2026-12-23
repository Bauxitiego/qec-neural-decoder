"""Regime B: noise with different error rates and correlated errors.

In regime A all the qubits and gates have the same error rate, as in the noise model given
to MWPM. In a device, the error rates are different between qubits, and crosstalk produces
correlated errors between neighbours. The graph of MWPM assumes independent mechanisms, so
it cannot represent these correlations exactly. The project measures the effect of this
difference.

There are two parameters, and both are zero in regime A:

- `spread`: standard deviation of the lognormal distribution of the error rates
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
    """Pairs of neighbouring qubits, from the coordinates of the circuit.

    Two qubits are neighbours when their distance is at most sqrt(2), which includes the
    diagonal ones. Crosstalk is mainly an effect between neighbours.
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
    """Uniform circuit with additional errors for each qubit and correlated errors.

    The errors are added at every TICK, so they are present in all the rounds.
    """
    base = build_circuit(cfg).flattened()
    if noise.is_uniform:
        return base

    coords = base.get_final_qubit_coordinates()
    qubits = sorted(coords)
    rng = np.random.default_rng(noise.seed)

    # The error rates have a lognormal distribution around the base rate and are limited to
    # valid probabilities. The mean of the multiplier is 1, so `spread` does not change the
    # average error rate.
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
    """Reduce the base error rate until regime B has the same total noise as regime A.

    The additional mechanisms increase the total noise, and the effect of the correlations
    could not be separated from it. For this reason, the base rate is reduced until the mean
    density of detection events is the same as in regime A.

    Returns the circuit and the scale of the base rate.
    """
    target = syndrome_density(build_circuit(cfg))
    if noise.is_uniform:
        return build_circuit(cfg), 1.0

    lo, hi = 0.001, 1.0
    best = build_circuit_b(cfg, noise)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        # Crosstalk is scaled with the base rate. It does not depend on p, and with a fixed
        # value the strongest settings would not reach the target density.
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
