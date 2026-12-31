"""Measure the error of the lattice in the aorta, and of where a run starts.

The vessel, with and without the sphere of Tutorial 26 as part of its wall, runs on
several lattices. Each run discards three beats, one period of the stored inflow, and
records whole periods after them: the velocity around the sphere, the force on it and
the pressure from 1.5 diameters upstream of it to 3 downstream::

  python compare_spacing.py 0.5                    # sphere, six beats after three
  python compare_spacing.py 0.5 --empty            # vessel alone
  python compare_spacing.py 0.25 --smagorinsky 0   # without eddy viscosity
  python compare_spacing.py 0.5 --empty --sound 40   # double the sound speed
  python compare_spacing.py 0.5 --beats 12 --start live   # refined from 1 mm
  python compare_spacing.py 0.5 --beats 12 --start high   # outlets 3 mmHg too high
  python compare_spacing.py                        # compares the records

Each run writes ``output/spacing_<name>.npz``.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Optional

import numpy as np
import pyvista as pv
from device import sphere
from run import DIAMETER, FLOW_USD, OUTPUT
from sampling import RefinedSampler, rms_mm_s, systole

from monai_physio.aorta import AortaProcessFlowLiveLB, AortaProcessFlowUSD
from monai_physio.process_flow_boundaries import ProcessFlowBoundaries, Windkessel
from monai_physio.warp_flow_lb import WarpFlowLB

MMHG = ProcessFlowBoundaries.MMHG_PA
#: Beats of a period of the stored inflow; as many are discarded.
PERIOD = 3
#: Records of a beat: force and pressures, and velocities.
SAMPLES, PHASES = 100, 25
ARC_MM = 175.0
#: Sections between which the pressure falls, relative to the sphere.
UPSTREAM_MM, DOWNSTREAM_MM = -15.0, 30.0
#: Ends of the parts of the vessel compared one by one, in mm from the sphere's center.
PARTS_MM = (-15, -5, 5, 15, 25, 40, 55)


def load(smagorinsky: float) -> tuple[Any, dict[str, Any], np.ndarray]:
    """Return the workflow and inputs of Tutorial 22 and the sphere's center in mm."""
    workflow, inputs = AortaProcessFlowUSD(log_level="WARNING").load_run(str(FLOW_USD))
    workflow.set_smagorinsky(smagorinsky)
    line = inputs["geometry"]["centerline"]
    arc = np.asarray(line.point_data["arc_length_mm"])
    center = [np.interp(ARC_MM, arc, line.points[:, k]) for k in range(3)]
    return workflow, inputs, np.array(center)


def raise_outlets(workflow: Any, change_pa: float) -> None:
    """Start the outlets of a loaded workflow at another pressure than its own."""
    stored = workflow.flow_tools.windkessels

    def windkessels(*arguments: Any) -> dict[str, Windkessel]:
        """Return the stored outlets with their pressure changed."""
        models: dict[str, Windkessel] = stored(*arguments)
        for model in models.values():
            model.pressure += change_pa
        return models

    workflow.flow_tools.windkessels = windkessels


def start_flow(
    spacing_mm: float,
    smagorinsky: float,
    empty: bool,
    start: str,
    sound_m_s: float = 20.0,
    flow: Optional[AortaProcessFlowLiveLB] = None,
) -> tuple[AortaProcessFlowLiveLB, np.ndarray]:
    """Return a flow after one period, and the wall triangles of the sphere.

    *flow* is a session to start instead of a new one.
    """
    workflow, inputs, center_mm = load(smagorinsky)
    workflow.set_sound_speed_m_s(sound_m_s)
    points, faces = sphere(DIAMETER)
    vessel_faces = inputs["geometry"]["surface"].n_cells
    flow = flow or AortaProcessFlowLiveLB(log_level="WARNING")
    if start == "live":
        flow.start(workflow, **inputs)
        if not empty:
            flow.set_device(points * 1e3, faces)
            flow.place(center_mm)
        # A developed wake at the start of a period of the inflow.
        period = len(flow.inflow_m3_s)
        steps = [flow.advance(2 * period - flow._index % period)]
        live, flow = flow, flow.refined(spacing_mm)
        live.close()
        steps.append(flow.advance(period))
        if any(step["recovered"] for step in steps):
            raise RuntimeError("The flow diverged before the record")
    else:
        if start == "high":
            raise_outlets(workflow, 3 * MMHG)
        if not empty:
            inputs["geometry"] = flow.with_device(
                inputs["geometry"], points * 1e3 + center_mm, faces
            )
        flow.set_spacing_mm(spacing_mm)
        flow.set_warm_beats(PERIOD)
        flow.start(workflow, **inputs)
    return flow, np.arange(vessel_faces, vessel_faces + len(faces))


def section(flow: AortaProcessFlowLiveLB, offset_mm: float) -> np.ndarray:
    """Return points in m of a disc of 8 mm radius across the vessel."""
    ends = [flow.centerline_point_mm(ARC_MM + offset_mm + d) for d in (-1.0, 0.0, 1.0)]
    axis = (ends[2] - ends[0]) / np.linalg.norm(ends[2] - ends[0])
    side = np.cross(axis, [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    grid = np.stack(np.meshgrid(*[np.arange(-8.0, 8.1, 0.5)] * 2), axis=-1)
    grid = grid[np.linalg.norm(grid, axis=2) <= 8.0]
    return (ends[1] + grid @ np.stack([side, np.cross(axis, side)])) * 1e-3


def region(line: pv.PolyData) -> tuple[np.ndarray, np.ndarray]:
    """Return a 1 mm grid from 1 diameter upstream of the sphere to 5 downstream.

    Args:
        line: Centerline of the vessel.

    Returns:
        The points in m, and their distance along the vessel from the sphere in mm.
    """
    arc = np.asarray(line.point_data["arc_length_mm"])
    offset = (arc - ARC_MM) / (DIAMETER * 1e3)
    near = np.asarray(line.points)[(offset > -1.5) & (offset < 5.5)]
    axes = [
        np.arange(np.floor(a) - 15, a_max + 15)
        for a, a_max in zip(near.min(axis=0), near.max(axis=0), strict=True)
    ]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    nearest = np.concatenate(
        [
            np.linalg.norm(part[:, None] - line.points, axis=2).argmin(axis=1)
            for part in np.array_split(points, 200)
        ]
    )
    inside = (offset[nearest] > -1.5) & (offset[nearest] < 5.5)
    return points[inside] * 1e-3, (arc - ARC_MM)[nearest][inside]


def record(
    name: str,
    flow: AortaProcessFlowLiveLB,
    wall: Optional[np.ndarray],
    beats: int,
    lattices: Optional[list[WarpFlowLB]] = None,
) -> None:
    """Write the records of a flow, beat by beat, and close it.

    Args:
        name: Name of the records.
        flow: A flow after one period.
        wall: The wall triangles of the sphere; None without it.
        beats: Beats to record.
        lattices: The lattices of a refined flow, the coarsest first.
    """
    assert flow.solver is not None
    lattices = lattices or [flow.solver]
    around = RefinedSampler(lattices, region(flow.geometry["centerline"])[0])
    sections = [
        RefinedSampler(lattices, section(flow, s)) for s in (UPSTREAM_MM, DOWNSTREAM_MM)
    ]
    links = [] if wall is None else [x.wall_links(wall) for x in lattices]
    velocity = np.zeros((beats, PHASES, around.valid.sum(), 3), dtype=np.float32)
    force = np.zeros((beats, SAMPLES, 3))
    root, loss = np.zeros((beats, SAMPLES)), np.zeros((beats, SAMPLES))
    residual, mach, balance = 0.0, 0.0, 0.0
    jump = np.zeros((len(lattices) - 1, 2))
    tic = time.perf_counter()
    for beat in range(beats):
        for index in range(SAMPLES):
            step = flow.advance(flow.steps_per_beat // SAMPLES)
            if step["recovered"]:
                raise RuntimeError("The flow diverged")
            residual, mach = max(residual, step["residual"]), max(mach, step["mach"])
            balance += step.get("balance_m3", 0.0)
            for level, lattice in enumerate(lattices[1:]):
                own = np.abs(lattice.pressure_steps()).max(axis=1)
                jump[level] = np.maximum(jump[level], own)
            root[beat, index] = step["root_pressure_pa"]
            loss[beat, index] = np.subtract(*[s.pressure().mean() for s in sections])
            for lattice, own in zip(lattices, links, strict=False):
                force[beat, index] += lattice.link_force(*own)
            phase, rest = divmod(index, SAMPLES // PHASES)
            if rest == 0:
                velocity[beat, phase] = around.velocity()
        seconds = (time.perf_counter() - tic) / (beat + 1)
        print(f"{name}: beat {beat + 1} of {beats}, {seconds:.1f} s each", flush=True)
    axis = np.subtract(*[flow.centerline_point_mm(ARC_MM + d) for d in (1.0, -1.0)])
    np.savez(
        OUTPUT / f"spacing_{name}.npz",
        valid=around.valid,
        velocity=velocity,
        force=force @ (axis / np.linalg.norm(axis)),
        root=root,
        loss=loss,
        residual=residual,
        mach=mach,
        seconds_per_beat=seconds,
        nodes=sum(getattr(x, "computed", x.n) for x in lattices),
        balance_of_inflow=balance
        / (flow.inflow_m3_s.mean() * flow.time_step_s)
        / (beats * flow.steps_per_beat),
        pressure_step_pa=jump,
    )
    flow.close()


class Case:
    """The records of one run, as means of the periods of its inflow."""

    def __init__(self, name: str) -> None:
        """Read ``output/spacing_<name>.npz``."""
        self.data = dict(np.load(OUTPUT / f"spacing_{name}.npz"))

    def periods(self, key: str) -> np.ndarray:
        """Return the mean over the beats of every period, by phase."""
        values = self.data[key].astype(np.float64)
        return values.reshape(-1, PERIOD, *values.shape[1:]).mean(axis=1)

    def velocity(self, valid: np.ndarray) -> np.ndarray:
        """Return the velocity of every period at the points *valid* in all runs."""
        return self.periods("velocity")[:, :, valid[self.data["valid"]]]


def scatter(periods: np.ndarray) -> float:
    """Return the standard error of the mean of the periods, as a norm."""
    count = len(periods)
    spread = np.sum((periods - periods.mean(axis=0)) ** 2)
    return float(np.sqrt(spread / (count - 1) / count))


def summarize(
    names: list[str], reference: str, empty: dict[str, str], distance_mm: np.ndarray
) -> dict[str, Any]:
    """Compare runs with a reference.

    Args:
        names: Runs to compare.
        reference: Run to compare with.
        empty: The run without a sphere for each of them.
        distance_mm: Distance of the sampled points from the sphere along the vessel.
    """
    cases = {n: Case(n) for n in {*names, reference, *empty.values()}}
    valid = np.all([c.data["valid"] for c in cases.values()], axis=0)
    fine = cases[reference].velocity(valid).mean(axis=0)
    none = cases[empty[reference]].velocity(valid).mean(axis=0)
    change, norm = np.linalg.norm(fine - none), np.linalg.norm
    early = systole(none)
    early_change = norm((fine - none)[early])

    part = np.digitize(distance_mm[valid], PARTS_MM)
    parts = [part == number for number in range(1, len(PARTS_MM))]

    def loss(name: str) -> np.ndarray:
        """Return the pressure loss that the sphere adds, by period and phase."""
        return cases[name].periods("loss") - cases[empty[name]].periods("loss").mean(0)

    rows = {}
    for name in names:
        case = cases[name]
        velocity, force = case.velocity(valid), case.periods("force") * 1e3
        own = cases[empty[name]].velocity(valid).mean(axis=0)
        # What the sphere changes on each lattice by itself.
        missed = velocity.mean(axis=0) - own - (fine - none)
        force_reference = cases[reference].periods("force").mean(axis=0) * 1e3
        rows[name] = {
            "nodes": int(case.data["nodes"]),
            "seconds_per_beat": float(case.data["seconds_per_beat"]),
            "velocity": float(norm(velocity.mean(axis=0) - fine) / change),
            "velocity_scatter": float(scatter(velocity) / change),
            "velocity_systole": float(
                norm((velocity.mean(axis=0) - fine)[early]) / early_change
            ),
            "velocity_systole_scatter": float(
                scatter(velocity[:, early]) / early_change
            ),
            "velocity_mm_s": rms_mm_s(velocity.mean(axis=0) - fine, early),
            "velocity_by_phase": (
                norm(velocity.mean(axis=0) - fine, axis=(1, 2))
                / norm(fine - none, axis=(1, 2))
            ).tolist(),
            "sphere_left_out": float(norm(own - fine) / change),
            "sphere_left_out_systole": float(norm((own - fine)[early]) / early_change),
            "sphere_change": float(norm(missed) / change),
            "sphere_change_by_part": [
                float(norm(missed[:, p]) / norm((fine - none)[:, p])) for p in parts
            ],
            "empty_over_flow": float(norm(own - none) / norm(none)),
            "peak_force_mN": float(force.mean(axis=0).max()),
            "peak_force_periods_mN": force.max(axis=1).tolist(),
            "force_curve": float(
                norm(force.mean(axis=0) - force_reference) / norm(force_reference)
            ),
            "peak_loss_pa": float(loss(name).mean(axis=0).max()),
            "peak_loss_periods_pa": loss(name).max(axis=1).tolist(),
            "mean_loss_pa": float(loss(name).mean()),
            "root_mmhg": float(case.data["root"].mean() / MMHG),
            "residual": float(case.data["residual"]),
            "mach": float(case.data["mach"]),
        }
    return {
        "reference": reference,
        "points": int(valid.sum()),
        "sphere_change_over_flow": float(change / norm(none)),
        "flow_mm_s": rms_mm_s(none, early),
        "sphere_change_mm_s": rms_mm_s(fine - none, early),
        "parts_mm": PARTS_MM,
        "runs": rows,
    }


def compare() -> None:
    """Compare the spacings, the finer boxes and the starts at 0.5 mm.

    Differences of the velocity are relative to the change that the sphere makes in the
    reference: both are summed over all phases first, so that no phase with little flow
    is a denominator by itself. The same differences are given in mm/s.
    """

    def has(name: str) -> bool:
        return (OUTPUT / f"spacing_{name}.npz").exists()

    names = ("1", "0.75", "0.5", "0.375", "0.25", "0.25_s0.05", "0.25_s0")
    ladder = [name for name in names if has(name) and has(f"{name}_empty")]
    empty = {n: f"{n}_empty" for n in ladder}
    distance_mm = region(load(0.1)[1]["geometry"]["centerline"])[1]
    result = {"spacings": summarize(ladder, ladder[-1], empty, distance_mm)}
    boxes = [n for n in ("refined_1_1", "refined_0.5_1_f0") if has(f"{n}_empty")]
    if boxes:
        boxes.append("0.25_s0")
        empty = {n: f"{n}_empty" for n in boxes}
        result["boxes"] = summarize(boxes, "0.25_s0", empty, distance_mm)
    if has("0.5_b12_live"):
        starts = ["0.5_b12", "0.5_b12_live"]
        starts += ["0.5_b12_high"] if has("0.5_b12_high") else []
        result["starts"] = summarize(
            starts, "0.5_b12", dict.fromkeys(starts, "0.5_empty"), distance_mm
        )
    text = json.dumps(result, indent=2)
    (OUTPUT / "spacing_comparison.json").write_text(text, encoding="utf-8")
    print(text)


def main() -> None:
    """Run one case, or compare the records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spacing_mm", nargs="?", type=float)
    parser.add_argument("--empty", action="store_true", help="without the sphere")
    parser.add_argument("--smagorinsky", type=float, default=0.1)
    parser.add_argument("--sound", type=float, default=20.0, help="speed in m/s")
    parser.add_argument("--beats", type=int, default=6, help="6, 9, 12, ...")
    parser.add_argument("--start", choices=("rest", "live", "high"), default="rest")
    arguments = parser.parse_args()
    if arguments.spacing_mm is None:
        compare()
        return
    if arguments.beats < 2 * PERIOD or arguments.beats % PERIOD:
        parser.error("--beats must be a multiple of three, at least six")
    name = f"{arguments.spacing_mm:g}"
    if arguments.smagorinsky != 0.1:
        name += f"_s{arguments.smagorinsky:g}"
    name += f"_c{arguments.sound:g}" if arguments.sound != 20.0 else ""
    name += f"_b{arguments.beats}" if arguments.beats != 6 else ""
    name += f"_{arguments.start}" if arguments.start != "rest" else ""
    name += "_empty" if arguments.empty else ""
    flow, wall = start_flow(
        arguments.spacing_mm,
        arguments.smagorinsky,
        arguments.empty,
        arguments.start,
        arguments.sound,
    )
    record(name, flow, None if arguments.empty else wall, arguments.beats)


if __name__ == "__main__":
    main()
