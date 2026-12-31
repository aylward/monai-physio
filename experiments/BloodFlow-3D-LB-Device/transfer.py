"""Check how a finer flow continues the live flow it starts from.

The live flow of the Tutorial 22 aorta at 1 mm, with the sphere placed 175 mm from the
root, is continued at 0.5 mm from late filling and from peak inflow, and beside it at
1 mm. Directly after the start the two flows are compared; then the root pressure of
both for as many milliseconds as the limit applies to. Writes
``output/transfer.json`` in about a minute::

  python transfer.py
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from compare_spacing import ARC_MM, MMHG, load
from device import sphere
from run import DIAMETER, OUTPUT

from monai_physio.aorta import AortaProcessFlowLiveLB

#: Sections in mm from the root, at least two diameters from the sphere and clear of
#: the arch branches.
SECTIONS_MM = (50.0, 150.0, 200.0, 230.0, 270.0, 310.0)
#: Moments: name -> (time steps compared, limit of the root pressure in mmHg).
MOMENTS = {"late filling": (30, 0.1), "peak inflow": (10, 0.5)}


def section_flows(flow: AortaProcessFlowLiveLB) -> np.ndarray:
    """Return the flow in mL/s through slabs of 6 mm across the vessel."""
    solver = flow.solver
    assert solver is not None
    points, velocity = solver.node_points * 1e3, solver.velocity()
    flows = []
    for arc_mm in SECTIONS_MM:
        center = flow.centerline_point_mm(arc_mm)
        axis = flow.centerline_point_mm(arc_mm + 1) - center
        axis /= np.linalg.norm(axis)
        offset = points - center
        # The slab leaves out other parts of the vessel.
        inside = (np.abs(offset @ axis) < 3) & (np.linalg.norm(offset, axis=1) < 18)
        flows.append((velocity[inside] @ axis).sum() * solver.spacing**3 / 6e-3)
    return np.array(flows) * 1e6


def root_mmhg(flow: AortaProcessFlowLiveLB) -> float:
    """Return the root pressure in mmHg, now."""
    assert flow.solver is not None
    return flow.solver.weighted_pressure(flow._root_nodes, flow._root_weights) / MMHG


def check(live: AortaProcessFlowLiveLB, steps: int, limit_mmhg: float) -> Any:
    """Continue the live flow at both spacings and compare them."""
    solver = live.solver
    assert solver is not None
    live_flows, live_root = section_flows(live), root_mmhg(live)
    same, finer = live.refined(solver.spacing * 1e3), live.refined(0.5)
    assert same.solver is not None
    fluid = solver.fluid_nodes()
    exact = {
        "velocity_m_s": float(
            np.abs(same.solver.velocity() - solver.velocity()[fluid]).max()
        ),
        "pressure_pa": float(
            np.abs(same.solver.pressure() - solver.pressure()[fluid]).max()
        ),
        "outlets_and_inflow_equal": same.solver.outlets == solver.outlets
        and same.solver._previous_inflow == solver._previous_inflow,
    }
    same.close()
    # Late filling has almost no flow: there the change is relative to peak inflow.
    scale = np.abs(live_flows)
    if live.inlet_flow_m3_s < 0.1 * live.inflow_m3_s.max():
        scale = np.full(len(SECTIONS_MM), live.inflow_m3_s.max() * 1e6)
    sections = (section_flows(finer) - live_flows) / scale
    jump, residual = root_mmhg(finer) - live_root, 0.0
    difference = []
    for _ in range(steps):
        a, b = finer.advance(1), live.advance(1)
        if a["recovered"] or b["recovered"]:
            raise RuntimeError("The flow diverged")
        difference.append((a["root_pressure_pa"] - b["root_pressure_pa"]) / MMHG)
        residual = max(residual, a["residual"])
    later = (section_flows(finer) - section_flows(live)) / scale
    finer.close()
    largest = float(np.abs(difference).max())
    return {
        "same_spacing_largest_difference": exact,
        "section_flow_change": {
            "sections_mm": SECTIONS_MM,
            "at_start": sections.tolist(),
            "after_the_steps_compared": later.tolist(),
        },
        "root_change_at_start_mmhg": jump,
        "root_difference_mmhg": difference,
        "largest_root_difference_mmhg": largest,
        "largest_residual": residual,
        "within_limits": {
            "root_pressure": largest <= limit_mmhg,
            "residual": residual < 1e-3,
            "section_flows": bool(np.abs(sections).max() < 0.01),
        },
    }


def main() -> None:
    """Check both moments and write the record."""
    workflow, inputs, center_mm = load(0.1)
    live = AortaProcessFlowLiveLB(log_level="WARNING")
    live.start(workflow, **inputs)
    points, faces = sphere(DIAMETER)
    live.set_device(points * 1e3, faces)
    live.place(center_mm)
    period, beat = len(live.inflow_m3_s), live.steps_per_beat
    peak = int(np.argmax(live.inflow_m3_s[:beat]))
    result = {"sphere_arc_length_mm": ARC_MM}
    for name, index in (("late filling", 0), ("peak inflow", peak + 1)):
        if live.advance((index - live._index) % period)["recovered"]:
            raise RuntimeError("The live flow diverged")
        result[name] = check(live, *MOMENTS[name])
    text = json.dumps(result, indent=2)
    (OUTPUT / "transfer.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
