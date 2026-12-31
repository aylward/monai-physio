"""Compare live insertion with full runs that contain the sphere, in the aorta.

All runs use the same lattice spacing and outlets. The baselines have the sphere as
vessel wall from the start; the live runs insert it into a warm flow. Twelve beats
of every run are averaged by phase. Differences are relative to the change that the
sphere itself makes, so ignoring it scores 1.

The wake varies from beat to beat, and a run remembers its start for many beats, so
two runs of the same kind differ as well. Each kind therefore runs several times
from differently disturbed flows::

  python compare_aorta.py none 0      # no sphere
  python compare_aorta.py there 0     # baseline, sphere 30 mm away
  python compare_aorta.py baseline 0  # also 1 and 2
  python compare_aorta.py live 0      # also 1 and 2
  python compare_aorta.py             # compares the records
"""

from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import warp as wp
from device import DevicePrototype, sphere
from run import DIAMETER, OUTPUT, Aorta

#: Beats before the insertion, before the averages, and in them.
WARM, START, BEATS, BINS = 5, 8, 12, 20
HERE_MM, THERE_MM = 175.0, 205.0
KINDS = ("none", "there", "baseline", "live")


def advance(case: Aorta, device: DevicePrototype, start: int, stop: int) -> None:
    """Step from beat *start* to beat *stop* without recording."""
    for index in range(start * case.beat, stop * case.beat):
        device.launch(case.flow[index])
        if index % 10 == 9:
            device.sync()


def disturb(device: DevicePrototype, seed: int) -> None:
    """Change every population by up to 0.1%, except for seed 0."""
    if seed == 0:
        return
    state = device.solver.state()
    populations = state["populations"].numpy()
    noise = np.random.default_rng(seed).uniform(-1e-3, 1e-3, populations.shape)
    state["populations"] = wp.array(populations * (1 + noise), dtype=wp.float32)
    device.restore(state)


def record(kind: str, seed: int) -> None:
    """Run one case and write its phase means near the sphere."""
    points, faces = sphere(DIAMETER)
    case = Aorta()
    here = case.at(HERE_MM)
    if kind in ("there", "baseline"):
        center = here if kind == "baseline" else case.at(THERE_MM)
        case = Aorta((points + center, faces))
    solver, beat = case.solver, case.beat
    device = DevicePrototype(solver, points, faces)
    advance(case, device, 0, 1)
    disturb(device, seed)
    advance(case, device, 1, WARM)
    if kind == "live":
        device.set_target(here)
    advance(case, device, WARM, START)

    means = np.zeros((BINS, solver.n, 3), dtype=np.float32)
    phases = np.linspace(0, beat, BINS, endpoint=False).astype(int).tolist()
    for index in range(BEATS * beat):
        device.launch(case.flow[START * beat + index])
        if index % 10 == 9:
            device.sync()
        if index % beat in phases:
            means[phases.index(index % beat)] += solver.velocity() / BEATS

    # From one diameter upstream of the sphere to five downstream.
    position = solver.origin + solver.nodes * solver.spacing
    nearest = np.concatenate(
        [
            np.linalg.norm(part[:, None] - case.centerline[None], axis=2).argmin(axis=1)
            for part in np.array_split(position, 50)
        ]
    )
    distance = (case.arc[nearest] - HERE_MM) * 1e-3
    region = (distance > -1.5 * DIAMETER) & (distance < 5.5 * DIAMETER)
    region &= solver.fluid_nodes()
    np.savez(
        OUTPUT / f"compare_{kind}_{seed}.npz",
        nodes=solver.nodes[region],
        mean=means[:, region],
    )


def compare() -> None:
    """Compare all records on the nodes that they share."""
    data = {
        kind: [np.load(path) for path in sorted(OUTPUT.glob(f"compare_{kind}_*.npz"))]
        for kind in KINDS
    }
    keys = {id(d): d["nodes"] @ [1_000_000, 1_000, 1] for v in data.values() for d in v}
    common = np.array(
        sorted(set.intersection(*(set(k.tolist()) for k in keys.values())))
    )
    fields = {}
    for kind, runs in data.items():
        fields[kind] = np.array(
            [run["mean"][:, np.isin(keys[id(run)], common)] for run in runs]
        )
        order = [k[np.isin(k, common)] for k in (keys[id(run)] for run in runs)]
        if any(not np.array_equal(o, order[0]) for o in order):
            raise RuntimeError("The records list their nodes in different orders")
    norm = np.linalg.norm
    none, there = fields["none"][0], fields["there"][0]
    baseline, live = fields["baseline"], fields["live"]
    change = norm(baseline.mean(axis=0) - none)

    def pairs(runs: np.ndarray) -> list[float]:
        """Return the differences between runs of one kind."""
        return [float(norm(a - b) / change) for a, b in itertools.combinations(runs, 2)]

    # Were the kinds equal, any split of the runs would part as far as this one.
    if len(baseline) != len(live):
        raise RuntimeError("Give as many live runs as baselines")
    runs = np.concatenate([baseline, live])
    count = len(baseline)
    splits = []
    # Each split appears once: its half with the first run is chosen.
    for others in itertools.combinations(range(1, len(runs)), count - 1):
        chosen = (0, *others)
        rest = [i for i in range(len(runs)) if i not in chosen]
        means = runs[list(chosen)].mean(axis=0) - runs[rest].mean(axis=0)
        splits.append(float(norm(means) / change))
    result = {
        "nodes_compared": len(common),
        "sphere_change_over_flow": float(change / norm(none)),
        "between_baselines": pairs(baseline),
        "between_live_runs": pairs(live),
        "live_vs_baseline": [
            float(norm(a - b) / change) for a in live for b in baseline
        ],
        "live_vs_other_position": [float(norm(a - there) / change) for a in live],
        "mean_live_vs_mean_baseline": splits[0],
        "same_for_other_splits": sorted(splits[1:]),
    }
    text = json.dumps(result, indent=2)
    (OUTPUT / "aorta_comparison.json").write_text(text, encoding="utf-8")
    print(text)


def main() -> None:
    """Run one case, or compare the records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", nargs="?", choices=KINDS)
    parser.add_argument("seed", nargs="?", type=int, default=0)
    arguments = parser.parse_args()
    if arguments.kind:
        record(arguments.kind, arguments.seed)
    else:
        compare()


if __name__ == "__main__":
    main()
