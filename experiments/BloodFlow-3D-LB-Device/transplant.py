"""Step the same developed flow in the live and in the merged-surface solver.

If the two treat the sphere alike, they part only as fast as the live solver parts
from itself after a tiny change (the control), because the wake is chaotic.
"""

from __future__ import annotations

import json

import numpy as np
import warp as wp
from device import DevicePrototype, sphere
from run import DIAMETER, OUTPUT, Aorta

TIMES_MS = (1, 10, 50, 100, 200, 400, 700, 1000, 1500, 2000)


def trace(case: Aorta, device: DevicePrototype, start: int) -> list[np.ndarray]:
    """Return the velocity at each of TIMES_MS after *start*."""
    fields = []
    for index in range(max(TIMES_MS)):
        device.launch(case.flow[start + index])
        if (index + 1) % 10 == 0 or index + 1 in TIMES_MS:
            device.sync()
        if index + 1 in TIMES_MS:
            fields.append(case.solver.velocity())
    return fields


def main() -> None:
    """Develop the flow past an inserted sphere, then step it three ways."""
    points, faces = sphere(DIAMETER)
    live = Aorta()
    solver = live.solver
    device = DevicePrototype(solver, points, faces)
    center = live.at(175.0)
    start = 5 * live.beat
    for index in range(start):
        if index == 3 * live.beat:
            device.set_target(center)
        device.launch(live.flow[index])
        if index % 10 == 9:
            device.sync()
    state = solver.state()
    reference = trace(live, device, start)

    populations = state["populations"].numpy()
    noise = np.random.default_rng(0).uniform(-1, 1, populations.shape)
    changed = dict(state)
    changed["populations"] = wp.array(
        populations * (1 + 1e-5 * noise), dtype=wp.float32
    )
    device.restore(changed)
    control = trace(live, device, start)
    device.restore(state)
    repeat = trace(live, device, start)

    merged = Aorta((points + center, faces))
    index = {tuple(node): i for i, node in enumerate(solver.nodes.tolist())}
    match = np.array([index[tuple(node)] for node in merged.solver.nodes.tolist()])
    moved = dict(state)
    moved["populations"] = wp.array(populations[:, match], dtype=wp.float32)
    moved["rho"] = wp.array(state["rho"].numpy()[match], dtype=wp.float32)
    moved["velocity"] = wp.array(state["velocity"].numpy()[match], dtype=wp.vec3)
    moved["wall_start"] = merged.solver.state()["wall_start"]
    merged.solver.restore(moved)
    other = DevicePrototype(merged.solver, points, faces)
    baseline = trace(merged, other, start)

    def apart(fields: list[np.ndarray], nodes: np.ndarray | slice) -> list[float]:
        """Return the relative L2 distance from the reference at each time."""
        return [
            float(np.linalg.norm(a - b[nodes]) / np.linalg.norm(b[nodes]))
            for a, b in zip(fields, reference, strict=True)
        ]

    every = slice(None)
    result = {
        "times_ms": TIMES_MS,
        "merged": apart(baseline, match),
        "perturbed": apart(control, every),
        "repeated": apart(repeat, every),
    }
    (OUTPUT / "transplant.json").write_text(json.dumps(result, indent=2), "utf-8")
    for name, values in result.items():
        print(f"{name:10s}", *(f"{value:9.2g}" for value in values))


if __name__ == "__main__":
    main()
