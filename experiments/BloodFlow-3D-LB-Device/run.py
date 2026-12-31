"""Measure a live lattice-Boltzmann aorta flow with an inserted sphere.

Each case writes ``output/<case>.json``. Run the timing case alone on the GPU::

  python run.py links          # device links against a merged-surface lattice
  python run.py speed 1.0      # launches without readback, with and without motion
  python run.py aorta 1.0      # insert, hold, drag 30 mm and remove
  python run.py tube 1.0       # sphere in a tube with the descending-aorta flow
  python run.py tube 1.0 --empty
  python run.py tube 0.25 --smagorinsky 0 --magic 0.1875

README.rst lists the runs that ``compare_tubes.py`` needs.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv
import warp as wp
from device import DevicePrototype, sphere
from sampling import Sampler

from monai_physio import warp_flow_lb
from monai_physio.aorta import AortaProcessFlow, AortaProcessFlowUSD
from monai_physio.process_flow_boundaries import ProcessFlowBoundaries, Windkessel
from monai_physio.warp_flow_lb import WarpFlowLB

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
TUTORIALS = Path(
    os.environ.get("MONAI_PHYSIO_OUTPUT_DATA_DIR")
    or ROOT.parents[1] / "tutorials/output"
)
FLOW_USD = (
    TUTORIALS / "tutorial_22_simulate_aorta_flow_3d_lb_chest_3d_ct/aorta_flow.usd"
)
OUTPUT.mkdir(exist_ok=True)
MMHG = ProcessFlowBoundaries.MMHG_PA
DIAMETER = 0.010
#: Position of the sphere along the tube.
CENTER_Z = 0.045


class Aorta:
    """The Tutorial 22 aorta, its inflow and a new solver at rest."""

    def __init__(
        self,
        device: tuple[np.ndarray, np.ndarray] | None = None,
        spacing_mm: float = 1.0,
    ) -> None:
        """Build the solver, with *device* (points in m, faces) as vessel wall."""
        workflow, inputs = AortaProcessFlowUSD(log_level="WARNING").load_run(
            str(FLOW_USD)
        )
        workflow.set_spacing_mm(spacing_mm)
        geometry, self.workflow = inputs["geometry"], workflow
        series, interval = inputs["inflow_m3_s"], inputs["inflow_interval_s"]
        self.dt = workflow.dt_s
        self.beat = round(60.0 / workflow.flow_parameters.heart_rate_bpm / self.dt)
        start = AortaProcessFlow.beat_start_s(series, interval)
        self.flow = ProcessFlowBoundaries.inlet_flow(
            np.arange(1, 20 * self.beat + 1) * self.dt + start,
            series,
            interval,
            workflow.flow_parameters.inflow_smoothing_s,
        )[0]
        ports = geometry["ports"]
        outlets = [name for name, port in ports.items() if port["role"] == "outlet"]
        domain = workflow._prepare_domain(geometry)
        if device is not None:
            count = len(domain["surface_points_mm"])
            points, faces = device
            domain["surface_points_mm"] = np.vstack(
                [domain["surface_points_mm"], points * 1e3]
            )
            # The fluid is outside the device: reverse its faces.
            domain["surface_faces"] = np.vstack(
                [domain["surface_faces"], faces[:, ::-1] + count]
            )
            domain["surface_regions"] = np.append(
                domain["surface_regions"], np.zeros(len(faces), dtype=int)
            )
        self.solver, _, _ = workflow._build_stepper(
            geometry,
            domain,
            outlets,
            (series, interval),
            dt_s=self.dt,
            calibrate_outlets=False,
        )
        weights = self.solver.port_weights(ports["root"]["label_id"])
        self.root_nodes = np.flatnonzero(weights)
        self.root_weights = weights[self.root_nodes]
        line = geometry["centerline"]
        self.centerline = np.asarray(line.points) * 1e-3
        self.arc = np.asarray(line.point_data["arc_length_mm"])

    def at(self, arc_mm: float) -> np.ndarray:
        """Return the centerline point in m at an arc length."""
        return np.array(
            [np.interp(arc_mm, self.arc, self.centerline[:, k]) for k in range(3)]
        )

    def root_mmhg(self) -> float:
        """Return the root pressure in mmHg."""
        return self.solver.weighted_pressure(self.root_nodes, self.root_weights) / MMHG


def percentiles(seconds: list[float]) -> dict[str, float]:
    """Return the median and 95th percentile in ms."""
    return {
        "median_ms": float(np.median(seconds) * 1e3),
        "p95_ms": float(np.percentile(seconds, 95) * 1e3),
    }


def difference(left: np.ndarray, right: np.ndarray) -> float:
    """Return the relative L2 difference of two fields."""
    return float(np.linalg.norm(left - right) / np.linalg.norm(right))


def links() -> dict[str, Any]:
    """Compare the device's links and early flow with a merged surface."""
    local, faces = sphere(DIAMETER)
    live = Aorta()
    center = live.at(190.0)
    merged = Aorta((local + center, faces))
    a, b = live.solver, merged.solver
    device = DevicePrototype(a, local, faces)
    # Place the device in one step: the flow is at rest.
    device.center, device.scale, device.target = center, 1.0, center
    device._apply()

    shape = np.maximum(a.nodes.max(axis=0), b.nodes.max(axis=0)) + 1
    grid = np.full(shape, -1)
    grid[tuple(a.nodes.T)] = np.arange(a.n)
    match = grid[tuple(b.nodes.T)]
    fluid = a.fluid_nodes()
    result: dict[str, Any] = {
        "same_origin": bool(np.allclose(a.origin, b.origin, atol=1e-9)),
        "same_fluid_nodes": bool(
            np.all(match >= 0) and fluid[match].all() and fluid.sum() == b.n
        ),
        "device_nodes": int(a.n - fluid.sum()),
    }
    cut_a = a.neighbor.numpy()[1:, match] < 0
    cut_b = b.neighbor.numpy()[1:] < 0
    result["cut_links_differing"] = int((cut_a != cut_b).sum())
    both = cut_a & cut_b
    q = np.abs(a.fraction.numpy()[1:, match] - b.fraction.numpy()[1:])[both]
    result["fraction_max_difference"] = float(q.max())
    result["interpolated_differing"] = int(
        (a.interpolated.numpy()[match] != b.interpolated.numpy()).sum()
    )
    # Start at peak inflow to set the sphere in moving blood quickly.
    peak = int(np.argmax(live.flow[: live.beat]))
    for index in range(50):
        inlet = live.flow[peak] * min(1.0, (index + 1) / 30)
        device.launch(inlet)
        b.step(inlet)
    device.sync()
    result["velocity_l2_after_50_ms"] = difference(a.velocity()[match], b.velocity())
    result["force_mN"] = (device.force() * 1e3).tolist()
    return result


def speed(spacing_mm: float) -> dict[str, Any]:
    """Time steps with readback, launches without, and launches with motion."""
    aorta = Aorta(spacing_mm=spacing_mm)
    solver = aorta.solver
    local, faces = sphere(DIAMETER)
    device = DevicePrototype(solver, local, faces)
    for index in range(100):
        solver.step(aorta.flow[index])
    state = solver.state()

    # The same 100 ms by both routes.
    for index in range(100, 200):
        solver.step(aorta.flow[index])
    stepped = solver.velocity()
    pressures = {r: m.pressure for r, m in solver.outlets.items()}
    solver.restore(state)
    for index in range(100, 200):
        device.launch(aorta.flow[index])
        if index % 10 == 9:
            device.sync()
    result: dict[str, Any] = {
        "nodes": solver.n,
        "launch_vs_step_velocity_l2": difference(solver.velocity(), stepped),
        "launch_vs_step_outlet_pa": max(
            abs(solver.outlets[r].pressure - p) for r, p in pressures.items()
        ),
    }

    wp.synchronize()
    seconds = []
    for index in range(1000):
        tic = time.perf_counter()
        solver.step(aorta.flow[index])
        seconds.append(time.perf_counter() - tic)
    result["step"] = percentiles(seconds)

    centers = [aorta.at(175.0), aorta.at(205.0)]
    for name, moving in (("still", False), ("moving", True)):
        device.set_target(centers[0])
        while not device.placed:
            device.launch(0.0)
        if device.launches:
            device.sync()
        for batch in (1, 4, 8, 12):
            seconds = []
            for frame in range(120):
                tic = time.perf_counter()
                for _ in range(batch):
                    if moving and device.placed:
                        near = np.allclose(device.center, centers[0])
                        device.set_target(centers[int(near)])
                    device.launch(aorta.flow[frame])
                device.sync()
                seconds.append(time.perf_counter() - tic)
            timing = percentiles(seconds)
            timing["ms_per_launch"] = timing["median_ms"] / batch
            timing["flow_ms_per_33_ms"] = 33.3 / timing["ms_per_launch"]
            result[f"{name}_{batch}"] = timing
    result["gpu_memory_gb"] = wp.get_device().total_memory / 2**30 - (
        wp.get_device().free_memory / 2**30
    )
    return result


def aorta(tag: str, spacing_mm: float, halfway: bool) -> dict[str, Any]:
    """Insert, hold, drag and remove the sphere beside an undisturbed run."""
    case = Aorta(spacing_mm=spacing_mm)
    solver, beat = case.solver, case.beat
    local, faces = sphere(DIAMETER)
    device = DevicePrototype(solver, local, faces, halfway=halfway)
    warm = 5 * beat
    for index in range(warm):
        device.launch(case.flow[index])
        if index % 10 == 9:
            device.sync()
    state = solver.state()

    def run(plan: dict[int, Any], beats: int) -> dict[str, Any]:
        """Step *beats* beats, applying the device targets in *plan*."""
        root, mach, force, residual, moving = [], [], [], [], []
        for index in range(beats * beat):
            if index in plan:
                device.set_target(plan[index])
            moving.append(not device.placed)
            device.launch(case.flow[warm + index])
            step = device.sync()
            root.append(case.root_mmhg())
            mach.append(step["mach"])
            force.append(device.force() * 1e3)
            residual.append(step["residual"])
            if not np.isfinite(step["mass"]):
                raise RuntimeError(f"Diverged at {index} ms")
        return {
            "root": np.array(root),
            "mach": np.array(mach),
            "force": np.array(force),
            "residual": np.array(residual),
            "moving": np.array(moving),
        }

    beats = 5
    plain = run({}, beats)
    device.restore(state)
    here, there = case.at(175.0), case.at(205.0)
    # Every change starts just before or at peak inflow, the hardest moment.
    peak = int(np.argmax(case.flow[:beat]))
    plan = {
        peak - 60: here,
        2 * beat + peak - 30: there,
        3 * beat + peak - 30: here,
        4 * beat + peak: None,
    }
    moved = run(plan, beats)
    change = moved["root"] - plain["root"]
    inserted = slice(0, 2 * beat)
    dragged = slice(2 * beat, 4 * beat + peak)
    removed = slice(4 * beat + peak, None)
    np.savez(
        OUTPUT / f"{tag}.npz",
        **{f"plain_{k}": v for k, v in plain.items()},
        **{f"moved_{k}": v for k, v in moved.items()},
    )
    size = np.linalg.norm(moved["force"], axis=1)
    return {
        "halfway": halfway,
        "largest_root_change_mmhg": {
            "inserted": float(np.abs(change[inserted]).max()),
            "dragged": float(np.abs(change[dragged]).max()),
            "removed": float(np.abs(change[removed]).max()),
        },
        "largest_mach": {
            "plain": float(plain["mach"].max()),
            "with_device": float(moved["mach"].max()),
        },
        "largest_still_residual": float(np.nanmax(moved["residual"])),
        "force_mN": {
            "still": float(size[~moved["moving"]].max()),
            "inserting": float(size[inserted][moved["moving"][inserted]].max()),
            "dragging": float(size[dragged][moved["moving"][dragged]].max()),
        },
        "solid_nodes_left": int(solver.n - solver.fluid_nodes().sum()),
        "links_restored": bool(
            np.array_equal(solver.neighbor.numpy(), solver.lattice_neighbor.numpy())
        ),
    }


def tube(
    spacing_mm: float, tag: str, halfway: bool, empty: bool, smagorinsky: float
) -> dict[str, Any]:
    """Average the pulsatile flow past a sphere in a 20 mm tube by phase."""
    radius, length = 0.010, 0.120
    surface = (
        pv.Cylinder(
            center=(0, 0, length / 2),
            direction=(0, 0, 1),
            radius=radius,
            height=length,
            resolution=128,
        )
        .triangulate()
        .clean()
        .compute_normals(auto_orient_normals=True, point_normals=False)
    )
    points = np.asarray(surface.points, dtype=np.float64)
    faces = np.asarray(surface.regular_faces)
    z = points[faces].mean(axis=1)[:, 2]
    regions = np.zeros(len(faces), dtype=int)
    regions[np.abs(z) < 1e-6], regions[np.abs(z - length) < 1e-6] = 1, 2

    workflow, inputs = AortaProcessFlowUSD(log_level="WARNING").load_run(str(FLOW_USD))
    # The descending aorta carries about 70% of the inflow.
    flow = (
        0.7
        * (
            ProcessFlowBoundaries.inlet_flow(
                np.arange(1, 1001) * 1e-3,
                inputs["inflow_m3_s"],
                inputs["inflow_interval_s"],
                workflow.flow_parameters.inflow_smoothing_s,
            )[0]
        )
    )
    # A resistance alone: the pressure level does not matter here.
    solver = WarpFlowLB(
        points,
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(1e7, 0.0, 1.0, 0.0)},
        dt=1e-3,
        spacing=spacing_mm * 1e-3,
        smagorinsky=smagorinsky,
    )
    local, sphere_faces = sphere(DIAMETER, 4)
    device = DevicePrototype(solver, local, sphere_faces, halfway=halfway)
    if not empty:
        # Off the axis: a centered sphere would keep an artificially symmetric wake.
        device.set_target(np.array([0.0013, 0.0007, CENTER_Z]))
    bins, skip, beats = 20, 2, 6
    # A 1 mm grid from one diameter upstream of the sphere to five downstream.
    grid = [np.arange(-9.5, 10) * 1e-3] * 2 + [CENTER_Z + np.arange(-14.5, 55) * 1e-3]
    grid_points = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, 3)
    around: Sampler | None = None
    velocity = np.zeros(0)
    force = np.zeros((beats, 200, 3))
    residual = 0.0
    tic = time.perf_counter()
    for number in range(beats):
        for index in range(1000):
            device.launch(flow[index])
            if index % 5 == 4:
                step = device.sync()
                if not np.isfinite(step["mass"]):
                    raise RuntimeError(f"Diverged in beat {number + 1} at {index} ms")
                if number >= 1:
                    residual = max(residual, step["residual"])
                force[number, index // 5] = device.force() * 1e3
            if number >= skip and index % 50 == 24:
                if around is None:
                    around = Sampler(solver, grid_points)
                    velocity = np.zeros((beats - skip, bins, around.valid.sum(), 3))
                velocity[number - skip, index // 50] = around.velocity()
        print(f"{tag}: beat {number + 1} of {beats}", flush=True)
    seconds = time.perf_counter() - tic
    assert around is not None
    np.savez(
        OUTPUT / f"{tag}.npz",
        valid=around.valid,
        velocity=velocity.astype(np.float32),
        force=force,
    )
    axial = force[skip:, :, 2].mean(axis=0)
    return {
        "spacing_mm": spacing_mm,
        "nodes": solver.n,
        "seconds_per_beat": seconds / beats,
        "residual": residual,
        "peak_drag_mN": float(axial.max()),
        "mean_drag_mN": float(axial.mean()),
        "beat_to_beat_drag_std_mN": float(force[skip:, :, 2].std(axis=0).mean()),
    }


def main() -> None:
    """Run one case and write its record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("links", "speed", "aorta", "tube"))
    parser.add_argument("spacing_mm", nargs="?", type=float, default=1.0)
    parser.add_argument("--halfway", action="store_true")
    parser.add_argument("--empty", action="store_true", help="tube without the sphere")
    parser.add_argument("--smagorinsky", type=float, default=0.1, help="of the tube")
    parser.add_argument(
        "--magic", type=float, help="wall collision parameter instead of the solver's"
    )
    arguments = parser.parse_args()
    if arguments.magic is not None:
        # The kernels read this constant when they are compiled, at the first launch.
        warp_flow_lb.MAGIC = arguments.magic
    spacing_mm, halfway = arguments.spacing_mm, arguments.halfway
    name = arguments.case
    if name != "links":
        name += f"_{spacing_mm:g}"
        name += "_halfway" if halfway else ""
        if arguments.smagorinsky != 0.1:
            name += f"_s{arguments.smagorinsky:g}"
        name += "" if arguments.magic is None else f"_m{arguments.magic:g}"
        name += "_empty" if arguments.empty else ""
    if arguments.case == "tube":
        result = tube(spacing_mm, name, halfway, arguments.empty, arguments.smagorinsky)
    elif arguments.case == "aorta":
        result = aorta(name, spacing_mm, halfway)
    elif arguments.case == "speed":
        result = speed(spacing_mm)
    else:
        result = links()
    result["gpu"] = wp.get_device().name
    if arguments.case == "speed":
        # Timings vary with the load, so every record is kept.
        name += f"_run{len(list(OUTPUT.glob(name + '_run*.json'))) + 1}"
    text = json.dumps(result, indent=2)
    (OUTPUT / f"{name}.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
