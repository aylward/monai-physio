"""
Tutorial 26: A Sphere Inserted Into the Running Blood Flow of the Tutorial 13 Aorta

Purpose
-------
Continue the lattice-Boltzmann (LB) flow of Tutorial 22 interactively, put a
rigid sphere into the middle of the aorta while the blood flows, move it and
take it out again, and check the result against full simulations that contain
the sphere from the start.

1. **Live flow.** :class:`monai_physio.aorta.AortaProcessFlowLiveLB` opens
   Tutorial 22's ``aorta_flow.usd``, simulates a few beats from rest on the
   same 1 mm lattice and then advances the flow by as many 1 ms time steps as
   the caller asks for.  The LB solver itself is fast enough for a slow-motion
   view, so no approximate particle solver replaces it; particles only show
   the flow (:class:`~monai_physio.view.process_flow_tracers.ProcessFlowTracers`).
2. **Device.** :class:`monai_physio.WarpFlowDeviceLB` makes the lattice nodes
   inside the sphere solid and links its surface to the flow like the vessel's
   wall.  A 10 mm sphere is placed at two positions in the descending aorta.
3. **Reference.** :meth:`AortaProcessFlowLiveLB.with_device` adds the same
   sphere to the vessel's wall, and the solver starts from rest with it.
4. **Comparison.** The wake of the sphere is unsteady: it differs from beat to
   beat and between two runs of the same kind.  Several differently disturbed
   runs of each kind are therefore averaged by the phase of the beat, and the
   means are compared.  The error is relative to the change that the sphere
   makes, so ignoring the sphere would score 1.

What the comparison does not show: at 1 mm the wake of the sphere is not
resolved.  In ``experiments/BloodFlow-3D-LB-Device`` the mean flow around the
sphere differed from that on a 0.25 mm lattice almost as much as a flow without
the sphere does (0.91 of it).  The peak force on the sphere was 13.8 against
6.8 mN, and the peak pressure loss that it causes 87 against 26 Pa.  Live and
reference runs share this error.  Nor does the comparison cover the first beats
after an insertion, or a moving sphere, whose surface does not push the blood.
The view shows roughly how the flow is diverted beside the sphere.  More than one
diameter behind it, the pattern is not that of a finer lattice.  It is for
research and education, not for choosing or placing a device.

Prerequisites
-------------
Tutorial 22, whose USD file this tutorial opens, and a CUDA GPU.

Data Required
-------------
Requires the ``[aorta]`` and ``[view]`` extras (``monai-physio[aorta,view]``).
The size and positions of the sphere come from ``parameters_chest_3d_ct.py``.

  * ``output/tutorial_22_simulate_aorta_flow_3d_lb_chest_3d_ct/aorta_flow.usd``

Outputs
-------
Under ``output/tutorial_26_insert_device_aorta_flow_lb_chest_3d_ct/``:

  * ``comparison.json``     - errors, drag, limits, outlet shares, speed
  * ``device_speed.png``    - mean speed at peak inflow without the sphere, with
    it in the reference and with it inserted live, at both positions
  * ``device_drag.png``     - size of the force on the sphere over a beat
  * ``live_device.png``     - particles flowing around the inserted sphere
  * ``live_device.mp4``     - the sphere inserted, moved and removed
    (``save_movie``; skipped with a warning when imageio-ffmpeg is missing)

Set ``show_window = True`` in the script to drag the sphere yourself.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import time
from collections.abc import Sequence
from itertools import combinations
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import warp as wp
from parameters_chest_3d_ct import CHEST_3D_CT

from monai_physio import MONAIPhysioBase, ProcessFlowBoundaries, ProcessTests
from monai_physio.aorta import AortaProcessFlowLiveLB, AortaProcessFlowUSD
from monai_physio.view.process_flow_tracers import ProcessFlowTracers

# Samples of a beat, and beats before them. Runs that start 0.1% apart take seven
# to eight beats to part as far as any two beats of the wake do.
PHASES = 50
SETTLING_BEATS = 8
# Relative change of the populations that sets the runs of one kind apart.
DISTURBANCE = 1e-3
# The compared part of the vessel, in sphere diameters from the center.
UPSTREAM, DOWNSTREAM = 1.5, 5.5
# Limits: the error of the mean flow, and of the drag, or this many times what
# the scatter of the runs explains; the flow at the other position; the mass.
VELOCITY_LIMIT, DRAG_LIMIT, NOISE_FACTOR = 0.15, 0.05, 1.5
OTHER_POSITION_LIMIT, RESIDUAL_LIMIT = 0.5, 1e-3
# Largest speed of the colors in m/s, and particles drawn.
SPEED_LIMIT_M_S, PARTICLES = 0.8, 30000
FRAME_S = 0.033


def sphere(diameter_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Return points about the origin in mm and the outward faces of a sphere."""
    surface = pv.Icosphere(radius=diameter_mm / 2, nsub=3)
    return np.asarray(surface.points, np.float64), np.asarray(surface.regular_faces)


def disturb(live: AortaProcessFlowLiveLB, seed: int) -> None:
    """Return to the warm flow and change every population a little."""
    live.reset()
    assert live.solver is not None
    state = live.solver.state()
    populations = state["populations"].numpy()
    noise = np.random.default_rng(seed).uniform(-1, 1, populations.shape)
    state["populations"] = wp.array(
        populations * (1 + DISTURBANCE * noise), dtype=wp.float32
    )
    live.solver.restore(state)


def advance(live: AortaProcessFlowLiveLB, launches: int) -> dict[str, Any]:
    """Advance the flow; a run that diverged and was reset is not a result."""
    step = live.advance(launches)
    if step["recovered"]:
        raise RuntimeError("The flow diverged")
    return step


def sample_ends(steps_per_beat: int) -> np.ndarray:
    """Return the time steps of a beat at which its samples end, after a 0."""
    ends = np.arange(PHASES + 1) * steps_per_beat / PHASES
    return np.round(ends).astype(int)


def record(
    live: AortaProcessFlowLiveLB, beats: int, wall_faces: Optional[np.ndarray] = None
) -> dict[str, Any]:
    """Advance some beats and return their means by phase.

    Args:
        live: Session, settled, at the start of a beat.
        beats: Beats to average.
        wall_faces: Triangles of the sphere when it is part of the vessel's wall.
    """
    solver = live.solver
    assert solver is not None
    launches = np.diff(sample_ends(live.steps_per_beat))
    velocity = np.zeros((PHASES, solver.n, 3), dtype=np.float32)
    force = np.zeros((PHASES, 3))
    pressure, residual, leaving = 0.0, 0.0, {region: 0.0 for region in solver.outlets}
    for index in range(beats * PHASES):
        phase = index % PHASES
        step = advance(live, int(launches[phase]))
        velocity[phase] += solver.velocity() / beats
        if wall_faces is not None:
            force[phase] += solver.wall_force(wall_faces) / beats
        elif live.device is not None and live.device.scale > 0:
            force[phase] += live.device.force() / beats
        pressure += step["root_pressure_pa"] / (beats * PHASES)
        residual = max(residual, step["residual"])
        for region in leaving:
            leaving[region] += step["flows_m3_s"][region]
    total = sum(leaving.values())
    return {
        "nodes": solver.nodes,
        "fluid": solver.fluid_nodes(),
        "velocity": velocity,
        "force_n": force,
        "root_mean_mmhg": pressure / ProcessFlowBoundaries.MMHG_PA,
        "outlet_flow_shares": {
            name: leaving[port["label_id"]] / total
            for name, port in live.geometry["ports"].items()
            if port["role"] == "outlet"
        },
        "residual": residual,
    }


def on_lattice(run: dict[str, Any], nodes: np.ndarray) -> dict[str, Any]:
    """Return a run with its fields at *nodes*, those of the vessel's lattice."""
    if len(run["nodes"]) == len(nodes):
        return run
    index = np.full(nodes.max(axis=0) + 1, -1)
    index[tuple(nodes.T)] = np.arange(len(nodes))
    place = index[tuple(run["nodes"].T)]
    velocity = np.zeros((PHASES, len(nodes), 3), dtype=np.float32)
    velocity[:, place] = run["velocity"]
    fluid = np.zeros(len(nodes), dtype=bool)
    fluid[place] = run["fluid"]
    return {**run, "nodes": nodes, "velocity": velocity, "fluid": fluid}


def scatter(runs: Sequence[np.ndarray]) -> float:
    """Return the root-mean-square difference between runs of one kind."""
    squares = [np.sum((a - b) ** 2) for a, b in combinations(runs, 2)]
    return float(np.sqrt(np.mean(squares))) if squares else 0.0


def difference(
    live: Sequence[np.ndarray], reference: Sequence[np.ndarray], scale: float
) -> dict[str, float]:
    """Return how far two means part, and how far their scatter alone would put them.

    Both are relative to *scale*. The mean of n equal runs varies by 1 / sqrt(n) of
    one run, and the difference of two runs by sqrt(2) of one.
    """
    error = np.linalg.norm(np.mean(live, axis=0) - np.mean(reference, axis=0))
    noise = np.sqrt((scatter(live) ** 2 + scatter(reference) ** 2) / 2 / len(live))
    return {"error": float(error / scale), "noise": float(noise / scale)}


class LiveScene:
    """The lumen, the sphere and particles that follow the live flow."""

    # Direction to the camera, and half the thickness in mm of the slice.
    VIEW = (0.9, -0.44, 0.0)
    SLICE_MM = 2.0

    def __init__(
        self, live: AortaProcessFlowLiveLB, focus_mm: np.ndarray, off_screen: bool
    ) -> None:
        """Set the scene up for a session that has a device.

        Args:
            live: The session.
            focus_mm: Center of the slice until the device is in the flow.
            off_screen: Draw without a window.
        """
        solver, device = live.solver, live.device
        assert solver is not None
        assert device is not None
        self.live, self.device = live, device
        self.tracers = ProcessFlowTracers(solver.origin.tolist(), solver.spacing)
        x, y, z = (int(count) + 1 for count in solver.nodes.max(axis=0))
        self.lattice = (
            solver.node_index,
            solver.fluid_flag,
            solver.u,
            solver.speed_unit,
            (x, y, z),
        )
        rng = np.random.default_rng(0)
        points = solver.node_points.astype(np.float32)
        self.seeds = self.tracers.seeds(points[rng.integers(len(points), size=50000)])
        self.positions = self.tracers.seeds(
            points[rng.integers(len(points), size=PARTICLES)]
        )
        self.lookup = self.tracers.lookup("turbo")
        self.tracers.load_lattice(*self.lattice)
        self.count = 0

        # Left the whole vessel, right a slice of particles around the device.
        self.plotter = pv.Plotter(
            off_screen=off_screen, window_size=[1280, 960], shape=(1, 2)
        )
        self.ball = pv.PolyData.from_regular_faces(device.points, device.faces)
        self.cloud = self._cloud(PARTICLES)
        self.slice = self._cloud(1)
        self.balls = []
        for side, cloud, size in ((0, self.cloud, 3), (1, self.slice, 6)):
            self.plotter.subplot(0, side)
            self.plotter.set_background("black")
            self.plotter.add_mesh(
                live.geometry["surface"],
                color="mistyrose",
                opacity=0.12,
                smooth_shading=True,
            )
            self.balls.append(
                self.plotter.add_mesh(self.ball, color="silver", smooth_shading=True)
            )
            self.plotter.add_mesh(
                cloud, scalars="colors", rgb=True, point_size=size, lighting=False
            )
            # From the patient's left and front, the head up.
            self.plotter.view_vector(self.VIEW, viewup=(0, 0, 1))
        self.plotter.enable_parallel_projection()
        self.plotter.camera.parallel_scale = 40.0
        # A bar for the particles' colors, which are not a scalar field.
        self.plotter.subplot(0, 0)
        bar = pv.PolyData(self.cloud.points[:2])
        bar["Speed [m/s]"] = np.array([0.0, SPEED_LIMIT_M_S])
        self.plotter.add_mesh(
            bar,
            cmap="turbo",
            opacity=0.0,
            scalar_bar_args={"color": "white", "fmt": "%.1f"},
        )
        self.caption = self.plotter.add_text("", font_size=9, color="white")
        self.plotter.camera.zoom(1.2)
        self.focus = np.asarray(focus_mm)
        self.update()

    @staticmethod
    def _cloud(count: int) -> pv.PolyData:
        """Return points with colors, to be set later."""
        cloud = pv.PolyData(np.zeros((count, 3), dtype=np.float32))
        cloud["colors"] = np.zeros((count, 3), dtype=np.uint8)
        return cloud

    def _follow(self) -> None:
        """Move the particles by the time step just launched."""
        self.tracers.load_lattice(*self.lattice)
        self.tracers.advect(
            self.positions, self.seeds, self.live.time_step_s, self.count, respawn=2e-3
        )
        self.count += 1

    def advance(self, launches: int, note: str = "") -> dict[str, Any]:
        """Advance the flow with its particles and update the scene."""
        step = self.live.advance(launches, self._follow)
        self.update(note)
        return step

    def update(self, note: str = "") -> None:
        """Show the particles and the device where they are now."""
        points = self.positions.numpy() * 1e3
        colors = self.tracers.colors(
            self.positions, self.lookup, (0.0, SPEED_LIMIT_M_S)
        )
        rgb = (255 * colors.numpy()).astype(np.uint8)
        self.cloud.points = points
        self.cloud["colors"] = rgb
        center, scale = self.device.center * 1e3, self.device.scale
        self.ball.points = center + scale * self.device.points * 1e3
        for actor in self.balls:
            actor.visibility = scale > 0
        if scale > 0:
            self.focus = center
        near = np.abs((points - self.focus) @ np.array(self.VIEW)) < self.SLICE_MM
        # A new object: its number of points changes from frame to frame.
        shown = pv.PolyData(points[near])
        shown["colors"] = rgb[near]
        self.slice.copy_from(shown)
        self.plotter.subplot(0, 1)
        self.plotter.camera.focal_point = self.focus
        self.plotter.camera.position = self.focus + 300.0 * np.array(self.VIEW)
        self.plotter.subplot(0, 0)
        self.caption.set_text(
            "upper_left",
            f"Live lattice-Boltzmann flow, slow motion; 1 mm lattice\n"
            f"Phase of the beat {self.live.phase:.2f}, inflow "
            f"{self.live.inlet_flow_m3_s * 1e6:.0f} mL/s\n{note}",
        )


def drag_in_window(live: AortaProcessFlowLiveLB, center_mm: np.ndarray) -> None:
    """Open a window in which the sphere is dragged through the flow."""
    scene = LiveScene(live, center_mm, off_screen=False)
    plotter, note = scene.plotter, ""

    def move(center: Sequence[float]) -> None:
        """Send the device to the handle, unless it does not fit there."""
        nonlocal note
        note = live.placement_problem(np.asarray(center)) or ""
        if not note:
            live.place(np.asarray(center))

    live.place(center_mm)
    assert live.device is not None
    # The handle is in the close-up, whose camera follows the sphere.
    plotter.subplot(0, 1)
    handle = plotter.add_sphere_widget(
        move,
        center=center_mm,
        radius=1.1e3 * live.device.radius,
        style="wireframe",
        color="white",
        interaction_event="always",
    )
    handle.ScaleOff()
    plotter.show(interactive_update=True, auto_close=False)
    launches = 4
    window = plotter.iren
    assert window is not None
    while True:
        started = time.perf_counter()
        scene.advance(launches, note)
        # Not plotter.update(), which draws in a window that was just closed.
        window.process_events()
        if window.interactor.GetDone():
            break
        plotter.render()
        # As much flow as fits in a frame, from the time that the last one took.
        share = FRAME_S / (time.perf_counter() - started)
        launches = int(np.clip(round(launches * share), 1, 20))
    plotter.close()


if __name__ == "__main__":
    log_level = logging.INFO
    class_name = "tutorial_26_insert_device_aorta_flow_lb_chest_3d_ct"
    logger = MONAIPhysioBase(class_name=class_name, log_level=log_level)

    # ---- Inputs ------------------------------------------------------------
    test_mode = ProcessTests.running_as_test()
    flow_usd = (
        CHEST_3D_CT.output_directory(test_mode)
        / "tutorial_22_simulate_aorta_flow_3d_lb_chest_3d_ct"
        / "aorta_flow.usd"
    )
    output_dir = CHEST_3D_CT.output_directory(test_mode) / class_name

    # ---- Parameters --------------------------------------------------------
    diameter_mm = CHEST_3D_CT.device_diameter_mm
    arc_lengths_mm = CHEST_3D_CT.device_arc_lengths_mm
    runs, beats = CHEST_3D_CT.device_runs, CHEST_3D_CT.device_beats
    # Record the insertion, a drag and the removal as an MP4 (needs
    # imageio-ffmpeg).
    save_movie = True
    # Drag the sphere in a window before the comparison.
    show_window = False

    if save_movie and importlib.util.find_spec("imageio_ffmpeg") is None:
        logger.log_warning("imageio-ffmpeg is not installed; the movie is skipped")
        save_movie = False
    if not flow_usd.exists():
        raise FileNotFoundError(
            f"Tutorial 22 output not found: {flow_usd}\n"
            "Run tutorial_22_simulate_aorta_flow_3d_lb_chest_3d_ct.py first."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    # ---- Start the live flow -----------------------------------------------
    # The file holds the aorta, the inflow, the calibrated outlets and the
    # settings; the session simulates five beats from rest and keeps that state.
    workflow, inputs = AortaProcessFlowUSD(log_level=log_level).load_run(str(flow_usd))
    live = AortaProcessFlowLiveLB(log_level=log_level)
    live.start(workflow, **inputs)
    points_mm, faces = sphere(diameter_mm)
    live.set_device(points_mm, faces)
    centers_mm = [live.centerline_point_mm(arc) for arc in arc_lengths_mm]
    for center_mm in centers_mm:
        problem = live.placement_problem(center_mm)
        if problem is not None:
            raise ValueError(f"{problem}; change device_arc_lengths_mm")
    if show_window:
        drag_in_window(live, centers_mm[0])
        live.reset()

    # ---- Insert, move and remove the sphere --------------------------------
    # Eight time steps a frame. The sphere appears after half a beat, moves to
    # the second position during half a beat and disappears after 2.5 beats.
    scene = LiveScene(live, centers_mm[0], off_screen=True)
    picture_file = output_dir / "live_device.png"
    movie_file = output_dir / "live_device.mp4"
    if save_movie:
        scene.plotter.open_movie(str(movie_file), framerate=30, quality=7)
    beat = live.steps_per_beat
    launches, frame_seconds = 8, []
    # The picture is taken at the peak inflow of the second beat.
    peak = beat + int(np.argmax(live.inflow_m3_s[:beat]))
    pictured = False
    for first in range(0, 3 * beat, launches):
        if 0.5 * beat <= first < 2.5 * beat:
            part = float(np.clip((first / beat - 1.5) / 0.5, 0.0, 1.0))
            arc_mm = arc_lengths_mm[0] + part * (arc_lengths_mm[1] - arc_lengths_mm[0])
            live.place(live.centerline_point_mm(arc_mm))
        elif first >= 2.5 * beat:
            live.remove()
        frame_started = time.perf_counter()
        step = scene.advance(launches)
        frame_seconds.append(time.perf_counter() - frame_started)
        if step["recovered"]:
            raise RuntimeError("The flow diverged")
        if save_movie:
            scene.plotter.write_frame()
        if first >= peak and not pictured:
            scene.plotter.screenshot(str(picture_file))
            pictured = True
    scene.plotter.close()
    flow_ms_per_frame = (
        launches * live.time_step_s * FRAME_S / float(np.median(frame_seconds)) * 1e3
    )
    logger.log_info(
        "%.1f ms of flow, with %d particles, in %.0f ms without the drawing",
        flow_ms_per_frame,
        PARTICLES,
        FRAME_S * 1e3,
    )

    # ---- Runs without, with an inserted and with a built-in sphere ---------
    assert live.solver is not None
    nodes, node_points_mm = live.solver.nodes, live.solver.node_points * 1e3
    records: dict[str, list[dict[str, Any]]] = {}
    seeds = iter(range(1, 1000))
    for name, center in (("none", None), *zip(("live 1", "live 2"), centers_mm)):
        records[name] = []
        for _ in range(runs):
            disturb(live, next(seeds))
            if center is not None:
                live.place(center)
            for _ in range(SETTLING_BEATS):
                advance(live, beat)
            records[name].append(record(live, beats))
        logger.log_info("Recorded %d runs of kind %s", runs, name)
    line = live.geometry["centerline"]
    live.close()
    for name, center in zip(("reference 1", "reference 2"), centers_mm):
        # The same solver, inflow and outlets, in a vessel that has the sphere.
        geometry = live.with_device(inputs["geometry"], points_mm + center, faces)
        reference = AortaProcessFlowLiveLB(log_level=log_level)
        reference.start(workflow, **{**inputs, "geometry": geometry})
        count = geometry["surface"].n_cells
        records[name] = []
        for _ in range(runs):
            disturb(reference, next(seeds))
            for _ in range(SETTLING_BEATS):
                advance(reference, beat)
            result = record(reference, beats, np.arange(count - len(faces), count))
            records[name].append(on_lattice(result, nodes))
        reference.close()
        logger.log_info("Recorded %d runs of kind %s", runs, name)

    # ---- Compare -----------------------------------------------------------
    arc = np.asarray(line.point_data["arc_length_mm"])
    nearest = np.concatenate(
        [
            np.linalg.norm(part[:, None] - np.asarray(line.points), axis=2).argmin(1)
            for part in np.array_split(node_points_mm, 50)
        ]
    )
    fluid = np.all([run["fluid"] for kind in records.values() for run in kind], axis=0)
    comparison: dict[str, Any] = {
        "runs": runs,
        "beats_per_run": beats,
        "device_diameter_mm": diameter_mm,
        "flow_ms_per_33_ms_without_drawing": flow_ms_per_frame,
        "positions": {},
        "root_mean_mmhg": {
            name: float(np.mean([run["root_mean_mmhg"] for run in kind]))
            for name, kind in records.items()
        },
        "outlet_flow_shares": {
            name: {
                outlet: float(np.mean([r["outlet_flow_shares"][outlet] for r in kind]))
                for outlet in kind[0]["outlet_flow_shares"]
            }
            for name, kind in records.items()
        },
    }
    residual = max(run["residual"] for kind in records.values() for run in kind)
    for number, other in ((1, 2), (2, 1)):
        offset = (arc[nearest] - arc_lengths_mm[number - 1]) / diameter_mm
        near = fluid & (offset > -UPSTREAM) & (offset < DOWNSTREAM)
        fields = {
            name: [run["velocity"][:, near] for run in kind]
            for name, kind in records.items()
        }
        inserted, built_in = fields[f"live {number}"], fields[f"reference {number}"]
        change = float(
            np.linalg.norm(np.mean(built_in, axis=0) - np.mean(fields["none"], axis=0))
        )
        velocity = difference(inserted, built_in, change)
        drags = {
            kind: [run["force_n"] for run in records[f"{kind} {number}"]]
            for kind in ("live", "reference")
        }
        drag = difference(
            drags["live"],
            drags["reference"],
            float(np.linalg.norm(np.mean(drags["reference"], axis=0))),
        )
        elsewhere = difference(inserted, fields[f"reference {other}"], change)["error"]
        limits = {
            "velocity": max(VELOCITY_LIMIT, NOISE_FACTOR * velocity["noise"]),
            "drag": max(DRAG_LIMIT, NOISE_FACTOR * drag["noise"]),
        }
        comparison["positions"][f"{arc_lengths_mm[number - 1]:g} mm"] = {
            "velocity": velocity,
            "velocity_against_other_position": elsewhere,
            "drag": drag,
            "peak_drag_mn": {
                kind: float(np.linalg.norm(np.mean(d, axis=0), axis=1).max() * 1e3)
                for kind, d in drags.items()
            },
            "limits": limits,
            "passed": {
                "velocity": velocity["error"] <= limits["velocity"],
                "other_position": elsewhere > OTHER_POSITION_LIMIT,
                "drag": drag["error"] <= limits["drag"],
            },
        }
    comparison["max_mass_residual"] = residual
    comparison["passed"] = residual < RESIDUAL_LIMIT and all(
        all(position["passed"].values())
        for position in comparison["positions"].values()
    )
    comparison_file = output_dir / "comparison.json"
    with open(comparison_file, "w", encoding="utf-8") as file:
        json.dump(comparison, file, indent=2)
    for place, position in comparison["positions"].items():
        logger.log_info(
            "Sphere at %s: velocity error %.3f (limit %.3f; %.2f against the other "
            "position), drag error %.3f (limit %.3f), peak drag %.1f mN live and "
            "%.1f mN in the reference",
            place,
            position["velocity"]["error"],
            position["limits"]["velocity"],
            position["velocity_against_other_position"],
            position["drag"]["error"],
            position["limits"]["drag"],
            position["peak_drag_mn"]["live"],
            position["peak_drag_mn"]["reference"],
        )
    logger.log_info(
        "The live flow %s the reference within the limits; the wake is not "
        "resolved at this spacing in either",
        "matches" if comparison["passed"] else "DOES NOT match",
    )

    # ---- Pictures ----------------------------------------------------------
    peak_phase = int(np.argmax(live.inflow_m3_s[sample_ends(beat)[1:] - 1]))
    figure, axes = plt.subplots(2, 3, figsize=(9, 8.5), constrained_layout=True)
    for row, center_mm in enumerate(centers_mm):
        # The sagittal lattice plane through the sphere: y across, z up.
        plane = (
            nodes[:, 0] == nodes[np.abs(node_points_mm - center_mm).sum(1).argmin(), 0]
        )
        across, up = nodes[plane][:, 1], nodes[plane][:, 2]
        shape = (nodes[:, 2].max() + 1, nodes[:, 1].max() + 1)
        extent = [
            node_points_mm[:, 1].min() - center_mm[1],
            node_points_mm[:, 1].max() - center_mm[1],
            node_points_mm[:, 2].min() - center_mm[2],
            node_points_mm[:, 2].max() - center_mm[2],
        ]
        kinds = (
            ("none", "No sphere"),
            (f"reference {row + 1}", "Reference: sphere from the start"),
            (f"live {row + 1}", "Live: sphere inserted"),
        )
        for axis, (name, title) in zip(axes[row], kinds):
            mean = np.mean([r["velocity"][peak_phase, plane] for r in records[name]], 0)
            speed = np.linalg.norm(mean, axis=1)
            speed[~records[name][0]["fluid"][plane]] = np.nan
            image = np.full(shape, np.nan)
            image[up, across] = speed
            shown = axis.imshow(
                image,
                origin="lower",
                extent=extent,
                cmap="turbo",
                vmin=0,
                vmax=SPEED_LIMIT_M_S,
            )
            axis.set(title=title, xlim=(-25, 25), ylim=(-60, 25), facecolor="0.85")
        axes[row, 0].set_ylabel("Along the body from the sphere [mm]")
    figure.colorbar(shown, ax=axes, label="Mean speed at peak inflow [m/s]", shrink=0.6)
    speed_file = output_dir / "device_speed.png"
    figure.savefig(speed_file, dpi=120)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    phases = np.arange(1, PHASES + 1) / PHASES
    for number, axis in enumerate(axes, start=1):
        # Dashed, because the two curves nearly coincide.
        for kind, color, style in (
            ("reference", "0.3", "-"),
            ("live", "tab:red", "--"),
        ):
            drag_mn = 1e3 * np.array(
                [
                    np.linalg.norm(r["force_n"], axis=1)
                    for r in records[f"{kind} {number}"]
                ]
            )
            axis.plot(phases, drag_mn.T, color=color, lw=0.6, alpha=0.5)
            mean_mn = drag_mn.mean(axis=0)
            axis.plot(phases, mean_mn, style, color=color, lw=2, label=kind)
        axis.set(
            title=f"Sphere at {arc_lengths_mm[number - 1]:g} mm",
            xlabel="Phase of the beat",
            ylabel="Size of the force on the sphere [mN]",
        )
        axis.legend()
    drag_file = output_dir / "device_drag.png"
    figure.savefig(drag_file, dpi=120)
    plt.close(figure)
    logger.log_info("Tutorial 26 took %.1f s", time.perf_counter() - started)

    files = {
        "comparison": str(comparison_file),
        "speed": str(speed_file),
        "drag": str(drag_file),
        "picture": str(picture_file),
    }
    if save_movie:
        files["movie"] = str(movie_file)
    tutorial_results = {
        "summary": comparison,
        "files": files,
        "screenshots": [picture_file, speed_file, drag_file],
    }
