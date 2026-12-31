"""Compare the lattice with a Navier-Stokes solver, with the sphere in the aorta.

Both solvers get the same vessel surface with the sphere of Tutorial 26 as part of the
wall, the same inflow, viscosity and outlets. The blood on the lattice is slightly
compressible, so the Navier-Stokes outlets get that much more compliance. This does not
match the flow past the sphere: the lattice stores blood along the vessel while the
pressure rises, so less of it passes the sphere then. ``--sound 40`` doubles its sound
speed, which leaves a quarter of that. The lattice also has an eddy viscosity, which
``--smagorinsky 0`` removes. ``--magic 0.1875`` changes its collision at walls::

  python compare_solvers.py mesh medium             # also coarse and fine
  python compare_solvers.py mesh medium --empty     # without the sphere
  python compare_solvers.py systole ns medium       # first systole from rest
  python compare_solvers.py systole lb 0.25 --smagorinsky 0   # also --sound 40
  python compare_solvers.py beats medium            # six beats after three
  python compare_solvers.py beats coarse --empty --vessel 1.4
  python compare_solvers.py                         # compares the records

A level sets the elements around the sphere and in its wake, and the time step. The
meshes come close to the element sizes asked for; ``output/mesh_<name>.json`` has those
that they have. The options of ``systole ns`` change one thing at a time: ``--steps
2000`` the time steps of a second, ``--order 1`` the time scheme, and ``--vessel 1.4``
(also for ``mesh``) the elements of the rest of the vessel.

``systole`` writes ``output/systole_<name>.npz``, and ``beats`` the records of
``compare_spacing.py``, ``output/spacing_ns_<level>.npz``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import numpy as np
import pyvista as pv
from compare_spacing import (
    ARC_MM,
    DOWNSTREAM_MM,
    PERIOD,
    PHASES,
    SAMPLES,
    UPSTREAM_MM,
    Case,
    load,
    region,
    section,
    start_flow,
    summarize,
)
from device import sphere
from run import DIAMETER, OUTPUT
from sampling import MeshSampler, Sampler
from scipy.spatial import cKDTree

from monai_physio import warp_flow_lb
from monai_physio.aorta import (
    AortaProcessFlow,
    AortaProcessFlowLiveLB,
    AortaProcessGeometry,
    AortaWorkflowSimulateFlow3DNS,
)
from monai_physio.process_flow_boundaries import ProcessFlowBoundaries, Windkessel
from monai_physio.process_volumetric_mesh import ProcessVolumetricMesh
from monai_physio.warp_flow_ns import WarpFlowNS

#: Level -> element size asked for on the sphere and in its wake in mm, and time steps
#: per second.
LEVELS = {
    "coarse": (0.5, 1.0, 1000),
    "medium": (0.35, 0.7, 1400),
    "fine": (0.25, 0.5, 2000),
}
#: Element size asked for in the rest of the vessel.
VESSEL_MM = 2.0
#: The wake: from and to this distance from the sphere's center, and the distance from
#: the centerline, which takes in the wall of the vessel.
WAKE_MM, WAKE_RADIUS_MM = (-7.5, 60.0), 12.0
#: The first systole: from this time of the beat, and for how long, in ms.
SYSTOLE_START_MS, SYSTOLE_MS, SAMPLE_MS = 200, 420, 10


def prepare(empty: bool) -> tuple[Any, dict[str, Any], np.ndarray]:
    """Return the workflow and inputs of the lattice, and the center of the sphere.

    The sphere is part of the vessel wall unless *empty*.
    """
    workflow, inputs, center_mm = load(0.1)
    if not empty:
        points, faces = sphere(DIAMETER)
        inputs["geometry"] = AortaProcessFlowLiveLB.with_device(
            inputs["geometry"], points * 1e3 + center_mm, faces
        )
    return workflow, inputs, center_mm


def grid_near(centers: np.ndarray, reach_mm: float, step_mm: float) -> np.ndarray:
    """Return the points of a grid that are within a distance of some centers."""
    axes = [
        np.arange(low - reach_mm, high + reach_mm + step_mm, step_mm)
        for low, high in zip(centers.min(axis=0), centers.max(axis=0), strict=True)
    ]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return points[
        cKDTree(centers).query(points, distance_upper_bound=reach_mm)[0] < 1e9
    ]


def surface_area(points: np.ndarray, faces: np.ndarray) -> float:
    """Return the area of some triangles."""
    corners = points[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return float(np.linalg.norm(normals, axis=1).sum() / 2)


def mesh_name(level: str, empty: bool, vessel_mm: float) -> str:
    """Return the name of a mesh, and of the runs on it."""
    name = level + (f"_vessel{vessel_mm:g}" if vessel_mm != VESSEL_MM else "")
    return name + ("_empty" if empty else "")


def make_mesh(level: str, empty: bool, vessel_mm: float) -> None:
    """Mesh the vessel and write the mesh, with a check of it."""
    _, inputs, center_mm = prepare(empty)
    geometry = inputs["geometry"]
    on_sphere_mm, wake_mm, _ = LEVELS[level]
    line = geometry["centerline"]
    offset = np.asarray(line.point_data["arc_length_mm"]) - ARC_MM
    near = np.asarray(line.points)[(offset > WAKE_MM[0]) & (offset < WAKE_MM[1])]
    wake = grid_near(near, WAKE_RADIUS_MM, wake_mm)
    rows = [np.column_stack([wake, np.full(len(wake), wake_mm)])]
    radius_mm = DIAMETER * 500
    if not empty:
        shell = grid_near(center_mm[None], radius_mm + 0.8, on_sphere_mm)
        distance = np.linalg.norm(shell - center_mm, axis=1)
        shell = shell[distance > radius_mm - on_sphere_mm]
        rows.append(np.column_stack([shell, np.full(len(shell), on_sphere_mm)]))
    tic = time.perf_counter()
    mesh = AortaProcessGeometry(log_level="WARNING").surface_mesh(
        geometry, vessel_mm, size_points_mm=np.concatenate(rows)
    )
    seconds = time.perf_counter() - tic
    points, tetrahedra = mesh["points_mm"], mesh["tetrahedra"]
    faces = mesh["boundary_faces"]
    bodies = pv.PolyData.from_regular_faces(points, faces).connectivity()
    body = np.asarray(bodies.cell_data["RegionId"])
    distance = np.linalg.norm(points[faces] - center_mm, axis=2).max(axis=1)
    on_sphere = np.zeros(len(faces), dtype=bool)
    if not empty:
        on_sphere = body == body[np.argmin(distance)]
    corners = points[tetrahedra]
    volumes = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6
    lengths = sum(
        np.sum((corners[:, a] - corners[:, b]) ** 2, axis=1)
        for a in range(4)
        for b in range(a)
    )
    edge_ends = points[ProcessVolumetricMesh.tetrahedron_edges(tetrahedra)]
    edge_mm = np.linalg.norm(edge_ends[:, 0] - edge_ends[:, 1], axis=1)
    apart = cKDTree(near).query(edge_ends.mean(axis=1))[0]
    in_wake = apart < WAKE_RADIUS_MM - 2
    surface = geometry["surface"]
    wall = np.asarray(surface.points), np.asarray(surface.regular_faces)
    report: dict[str, Any] = {
        "seconds": seconds,
        "tetrahedra": len(tetrahedra),
        "wake_edge_mm": float(np.median(edge_mm[in_wake])),
        "other_edge_mm": float(np.median(edge_mm[apart > 2 * WAKE_RADIUS_MM])),
        "bodies": len(np.unique(body)),
        "inverted": int(np.sum(volumes <= 0)),
        "smallest_quality": float((12 * (3 * volumes) ** (2 / 3) / lengths).min()),
        "volume_over_surface": float(
            volumes.sum() / ProcessVolumetricMesh.enclosed_volume(*wall)
        ),
        "area_over_surface": surface_area(points, faces) / surface_area(*wall),
    }
    if not empty:
        tiles = faces[on_sphere]
        edges = np.linalg.norm(
            points[tiles] - points[np.roll(tiles, 1, axis=1)], axis=2
        )
        given_points, given_faces = sphere(DIAMETER)
        report["sphere_radius_mm"] = float(distance[on_sphere].max())
        report["sphere_area_over_surface"] = surface_area(points, tiles) / surface_area(
            given_points * 1e3, given_faces
        )
        report["sphere_edge_mm"] = float(np.median(edges))
    name = mesh_name(level, empty, vessel_mm)
    np.savez(OUTPUT / f"mesh_{name}.npz", on_sphere=on_sphere, **mesh)
    text = json.dumps(report, indent=2)
    (OUTPUT / f"mesh_{name}.json").write_text(text, encoding="utf-8")
    print(name, text)


class Flow:
    """A Navier-Stokes solver on one of the meshes, and what is read from it."""

    def __init__(
        self, name: str, empty: bool, steps_per_second: int, order: int = 2
    ) -> None:
        """Build the solver at rest."""
        workflow, inputs, _ = prepare(empty)
        geometry, parameters = inputs["geometry"], workflow.flow_parameters
        self.geometry, self.steps_per_second = geometry, steps_per_second
        self.line = geometry["centerline"]
        # The blood on the finest lattice stores a little volume, like an outlet.
        workflow.set_spacing_mm(0.25)
        self.stored = workflow.lattice_compliance_m3_pa(
            workflow._prepare_domain(geometry), workflow.dt_s, parameters.density_kg_m3
        )
        outlets = workflow.flow_tools.windkessels

        def windkessels(*arguments: Any) -> dict[str, Windkessel]:
            """Return the outlets with the compliance of the lattice added."""
            models: dict[str, Windkessel] = outlets(*arguments)
            total = sum(model.compliance for model in models.values())
            for model in models.values():
                model.compliance *= 1 + self.stored / total
            return models

        workflow.flow_tools.windkessels = windkessels
        rigid = AortaWorkflowSimulateFlow3DNS(parameters, log_level="WARNING")
        rigid.flow_tools = workflow.flow_tools
        with np.load(OUTPUT / f"mesh_{name}.npz", allow_pickle=True) as data:
            mesh = {key: data[key] for key in rigid.MESH_KEYS}
            self.on_sphere = data["on_sphere"]
        ports = geometry["ports"]
        rigid._check_mesh(mesh, ports)
        names = [name for name, port in ports.items() if port["role"] == "outlet"]
        self.solver: WarpFlowNS = rigid._navier_stokes(
            mesh, ports, names, parameters, 1 / steps_per_second, "float32", order
        )
        self.root = rigid._root_pressure_weights(self.solver, mesh, ports)
        self.sphere_nodes = np.unique(self.solver.face_dofs[self.on_sphere])
        series, interval = inputs["inflow_m3_s"], inputs["inflow_interval_s"]
        self._inflow = (series, interval, parameters.inflow_smoothing_s)
        self._start = AortaProcessFlow.beat_start_s(series, interval)
        self.residual, self.iterations, self.unconverged = 0.0, 0, 0
        self.net_flow = 0.0

    def inflow(self, first: int, count: int) -> np.ndarray:
        """Return the inflow of some steps, counted from the start of the period."""
        times = np.arange(first + 1, first + count + 1) / self.steps_per_second
        return ProcessFlowBoundaries.inlet_flow(self._start + times, *self._inflow)[0]

    def step(self, inflow_m3_s: float) -> dict[str, Any]:
        """Advance one time step and keep its worst figures."""
        step = self.solver.step(inflow_m3_s)
        self.residual = max(self.residual, step["residual"])
        self.iterations = max(self.iterations, step["iterations"])
        self.unconverged += not step["residual"] <= self.solver.tolerance
        self.net_flow = max(self.net_flow, abs(sum(step["flows_m3_s"].values())))
        return step

    def force(self) -> np.ndarray:
        """Return the force on the sphere in N."""
        return np.asarray(self.solver.wall_force()[self.sphere_nodes].sum(axis=0))


def axis_at_sphere(line: pv.PolyData) -> np.ndarray:
    """Return the direction of the vessel at the sphere."""
    arc = np.asarray(line.point_data["arc_length_mm"])
    ends = [
        np.array([np.interp(ARC_MM + d, arc, line.points[:, k]) for k in range(3)])
        for d in (-1.0, 1.0)
    ]
    return np.asarray((ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0]))


def systole_ns(name: str, empty: bool, steps_per_second: int, order: int) -> dict:
    """Return the first systole from rest on a mesh."""
    flow = Flow(name, empty, steps_per_second, order)
    around = MeshSampler(flow.solver, region(flow.line)[0])
    first = SYSTOLE_START_MS * steps_per_second // 1000
    count = SYSTOLE_MS * steps_per_second // 1000
    every = SAMPLE_MS * steps_per_second // 1000
    force, velocity = np.zeros((count, 3)), []
    tic = time.perf_counter()
    for index, inflow in enumerate(flow.inflow(first, count)):
        flow.step(float(inflow))
        if not empty:
            force[index] = flow.force()
        if (index + 1) % every == 0:
            velocity.append(around.velocity().astype(np.float32))
    seconds = time.perf_counter() - tic
    record = {
        "valid": around.valid,
        "velocity": np.array(velocity),
        "force": force,
        "force_times_s": (np.arange(count) + 1) / steps_per_second,
        "residual": flow.residual,
        "iterations": flow.iterations,
        "unconverged": flow.unconverged,
        "net_flow": flow.net_flow / flow.inflow(0, steps_per_second).max(),
        "seconds": seconds,
        "nodes": len(flow.solver.dof_points),
    }
    flow.solver.close()
    return record


def systole_lb(
    spacing_mm: float, smagorinsky: float, sound_m_s: float, empty: bool
) -> dict:
    """Return the first systole from rest on a lattice."""
    workflow, inputs, _ = prepare(empty)
    geometry, parameters = inputs["geometry"], workflow.flow_parameters
    workflow.set_spacing_mm(spacing_mm)
    workflow.set_smagorinsky(smagorinsky)
    workflow.set_sound_speed_m_s(sound_m_s)
    series, interval = inputs["inflow_m3_s"], inputs["inflow_interval_s"]
    ports = geometry["ports"]
    solver, _, _ = workflow._build_stepper(
        geometry,
        workflow._prepare_domain(geometry),
        [name for name, port in ports.items() if port["role"] == "outlet"],
        (series, interval),
        dt_s=1e-3,
        calibrate_outlets=False,
    )
    times = (SYSTOLE_START_MS + np.arange(1, SYSTOLE_MS + 1)) * 1e-3
    inflow = ProcessFlowBoundaries.inlet_flow(
        AortaProcessFlow.beat_start_s(series, interval) + times,
        series,
        interval,
        parameters.inflow_smoothing_s,
    )[0]
    around = Sampler(solver, region(geometry["centerline"])[0])
    links = None
    if not empty:
        faces, count = geometry["surface"].n_cells, len(sphere(DIAMETER)[1])
        links = solver.wall_links(np.arange(faces - count, faces))
    force, velocity, residual = np.zeros((SYSTOLE_MS, 3)), [], 0.0
    tic = time.perf_counter()
    for index, value in enumerate(inflow):
        step = solver.step(float(value))
        residual = max(residual, step["residual"])
        if links is not None:
            force[index] = solver.link_force(*links)
        if (index + 1) % SAMPLE_MS == 0:
            velocity.append(around.velocity().astype(np.float32))
    record = {
        "valid": around.valid,
        "velocity": np.array(velocity),
        "force": force,
        "force_times_s": (np.arange(SYSTOLE_MS) + 1) * 1e-3,
        "residual": residual,
        "seconds": time.perf_counter() - tic,
        "nodes": solver.n,
    }
    solver.close()
    if not np.isfinite(record["velocity"]).all():
        raise RuntimeError("The flow diverged")
    return record


def lattice_start(flow: Flow, empty: bool) -> None:
    """Give a solver the flow and outlet pressures of a lattice after three beats."""
    lattice, _ = start_flow(0.5, 0.1, empty, "rest")
    source, solver = lattice.solver, flow.solver
    assert source is not None
    points = solver.dof_points
    fluid = source.fluid_nodes()
    nearest = cKDTree(source.node_points[fluid]).query(points)[1]
    velocity = source.velocity()[fluid][nearest]
    sampler = Sampler(source, points)
    velocity[sampler.valid] = sampler.velocity()
    velocity[solver.wall_dofs] = 0.0
    solver.reset(velocity)
    for label, model in source.outlets.items():
        solver.outlets[label].pressure = model.pressure
    lattice.close()


def beats_ns(name: str, empty: bool, steps_per_second: int) -> dict:
    """Return the records of two periods, as ``compare_spacing.record`` makes them."""
    beats = 2 * PERIOD
    flow = Flow(name, empty, steps_per_second)
    solver = flow.solver
    lattice_start(flow, empty)
    around = MeshSampler(solver, region(flow.line)[0])
    view = AortaProcessFlowLiveLB(log_level="WARNING")
    view.geometry = flow.geometry
    sections = [
        MeshSampler(solver, section(view, s)) for s in (UPSTREAM_MM, DOWNSTREAM_MM)
    ]
    every = steps_per_second // SAMPLES
    velocity = np.zeros((beats, PHASES, around.valid.sum(), 3), dtype=np.float32)
    force = np.zeros((beats, SAMPLES, 3))
    root, loss = np.zeros((beats, SAMPLES)), np.zeros((beats, SAMPLES))
    axis = axis_at_sphere(flow.line)
    tic = time.perf_counter()
    # A beat lasts a second, and the inflow repeats after PERIOD beats.
    for beat in range(-PERIOD, beats):
        first = beat % PERIOD * steps_per_second
        for index, inflow in enumerate(flow.inflow(first, steps_per_second)):
            flow.step(float(inflow))
            if beat < 0 or (index + 1) % every:
                continue
            sample = index // every
            pressure = solver.pressure()
            root[beat, sample] = flow.root @ pressure
            loss[beat, sample] = np.subtract(
                *[s.pressure(pressure).mean() for s in sections]
            )
            if not empty:
                force[beat, sample] = flow.force()
            phase, rest = divmod(sample, SAMPLES // PHASES)
            if rest == 0:
                velocity[beat, phase] = around.velocity()
        done = beat + PERIOD + 1
        seconds = (time.perf_counter() - tic) / done
        print(
            f"{name}: beat {done} of {beats + PERIOD}, {seconds:.0f} s each, "
            f"{flow.unconverged} unconverged",
            flush=True,
        )
    record = {
        "valid": around.valid,
        "velocity": velocity,
        "force": force @ axis,
        "root": root,
        "loss": loss,
        "residual": flow.residual,
        "mach": 0.0,
        "seconds_per_beat": seconds,
        "nodes": len(solver.dof_points),
        "unconverged": flow.unconverged,
        "net_flow": flow.net_flow / flow.inflow(0, steps_per_second).max(),
    }
    solver.close()
    return record


def compare_systole(
    reference: str = "lb_0.25_s0", finest: str = "ns_fine"
) -> Optional[dict[str, Any]]:
    """Compare all records of the first systole with each other.

    Differences are relative to the change that the sphere makes in the reference at
    the same time. Those from the finest elements are also given over time.
    """
    records: dict[str, Mapping[str, np.ndarray]] = {
        path.stem.removeprefix("systole_"): dict(np.load(path))
        for path in sorted(OUTPUT.glob("systole_*.npz"))
    }
    if reference not in records or f"{reference}_empty" not in records:
        return None
    valid = np.all([r["valid"] for r in records.values()], axis=0)
    velocity = {n: r["velocity"][:, valid[r["valid"]]] for n, r in records.items()}
    norm = np.linalg.norm
    line = load(0.1)[1]["geometry"]["centerline"]
    axis, distance_mm = axis_at_sphere(line), region(line)[1][valid]
    change = velocity[reference] - velocity[f"{reference}_empty"]
    speed = norm(velocity[f"{reference}_empty"], axis=(1, 2))
    # The samples at peak flow and at the end, in deceleration.
    peak, last = int(speed.argmax()), len(speed) - 1
    behind = distance_mm > 10.0
    # The flow that comes to the sphere, as the mean speed of the points before it.
    before = (distance_mm > -15.0) & (distance_mm < -7.0)
    coming = {n: (v[:, before] @ axis).mean(axis=1) for n, v in velocity.items()}

    def difference(a: str, b: str, sample: int, points: Any = slice(None)) -> float:
        """Return the difference of two velocities at one time."""
        apart = (velocity[a] - velocity[b])[sample, points]
        return float(norm(apart) / norm(change[sample, points]))

    def over_time(values: Sequence[float]) -> dict[str, float]:
        """Return some of the values of all samples, by their time."""
        return {
            f"{(SYSTOLE_START_MS + (k + 1) * SAMPLE_MS) * 1e-3:.2f} s": round(
                float(values[k]), 3
            )
            for k in range(9, len(speed), 2)
        }

    runs = {}
    for name, record in records.items():
        force = record["force"]
        if name.endswith("_empty"):
            force = np.zeros((1, 3))
        axial, size = force @ axis * 1e3, norm(force, axis=1) * 1e3
        runs[name] = {
            "nodes": int(record["nodes"]),
            "seconds": float(record["seconds"]),
            "peak_force_mN": float(axial.max()),
            "peak_force_size_mN": float(size.max()),
            "peak_force_time_s": float(
                record["force_times_s"][axial.argmax()] + SYSTOLE_START_MS * 1e-3
            ),
            "flow_over_reference": over_time(coming[name] / coming[reference]),
            "residual": float(record["residual"]),
            **{
                key: float(record[key])
                for key in ("iterations", "unconverged", "net_flow")
                if key in record
            },
        }
        if finest in records:
            runs[name][f"velocity_from_{finest}"] = over_time(
                [difference(name, finest, k) for k in range(len(speed))]
            )

    def table(sample: int, points: Any = slice(None)) -> dict[str, dict[str, float]]:
        """Return the differences of all pairs at one time."""
        return {
            a: {b: round(difference(a, b, sample, points), 3) for b in records}
            for a in records
        }

    return {
        "reference": reference,
        "points": int(valid.sum()),
        "times_s": {
            "peak flow": (SYSTOLE_START_MS + (peak + 1) * SAMPLE_MS) * 1e-3,
            "deceleration": (SYSTOLE_START_MS + (last + 1) * SAMPLE_MS) * 1e-3,
        },
        "runs": runs,
        "peak flow": table(peak),
        "deceleration": table(last),
        "peak flow, more than a diameter behind": table(peak, behind),
    }


def compare_empty(names: Sequence[str], reference: str) -> dict[str, Any]:
    """Compare the averaged beats without the sphere.

    Args:
        names: Runs to compare, without ``_empty``.
        reference: Run whose sphere's change is the unit, and which leads the table.

    Returns:
        The differences between any two runs, of the mean and of each period.
    """
    cases = {name: Case(f"{name}_empty") for name in (reference, *names)}
    sphere_case = Case(reference)
    valid = np.all([c.data["valid"] for c in (*cases.values(), sphere_case)], axis=0)
    velocity = {name: case.velocity(valid) for name, case in cases.items()}
    change = np.linalg.norm(
        sphere_case.velocity(valid).mean(axis=0) - velocity[reference].mean(axis=0)
    )

    def apart(a: np.ndarray, b: np.ndarray) -> float:
        return round(float(np.linalg.norm(a - b) / change), 3)

    return {
        a: {
            b: [
                apart(velocity[a].mean(axis=0), velocity[b].mean(axis=0)),
                *(apart(*pair) for pair in zip(velocity[a], velocity[b], strict=True)),
            ]
            for b in cases
            if b != a
        }
        for a in cases
    }


def compare() -> None:
    """Compare the first systoles and the averaged beats, and write the tables."""
    result = {"systole": compare_systole()}

    def has(name: str) -> bool:
        return (OUTPUT / f"spacing_{name}.npz").exists()

    lattices = ["1", "0.75", "0.5", "0.375", "0.25", "0.25_s0"]
    solvers: Sequence[str] = [
        n for n in ("ns_coarse", "ns_medium", "ns_fine") if has(n) and has(f"{n}_empty")
    ]
    if solvers:
        distance_mm = region(load(0.1)[1]["geometry"]["centerline"])[1]
        names = [*lattices, *solvers]
        empty = {n: f"{n}_empty" for n in names}
        for reference in ("0.25_s0", "0.25", solvers[-1]):
            result[f"beats against {reference}"] = summarize(
                names, reference, empty, distance_mm
            )
        others = ["0.5", "0.5_c40", "0.25", *solvers, "ns_coarse_vessel1.4"]
        result["beats without the sphere: mean, and each period"] = compare_empty(
            [name for name in others if has(f"{name}_empty")], "0.25_s0"
        )
    text = json.dumps(result, indent=2)
    (OUTPUT / "solver_comparison.json").write_text(text, encoding="utf-8")
    print(text)


def main() -> None:
    """Make a mesh, run one case, or compare the records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=("mesh", "systole", "beats"))
    parser.add_argument("case", nargs="*", help="a level, or 'lb' and a spacing")
    parser.add_argument("--empty", action="store_true", help="without the sphere")
    parser.add_argument("--vessel", type=float, default=VESSEL_MM, help="in mm")
    parser.add_argument("--steps", type=int, help="time steps of a second")
    parser.add_argument("--order", type=int, default=2, help="of the time scheme")
    parser.add_argument("--smagorinsky", type=float, default=0.1, help="of the lattice")
    parser.add_argument("--sound", type=float, default=20.0, help="speed in m/s")
    parser.add_argument("--magic", type=float, help="wall collision of the lattice")
    arguments = parser.parse_args()
    if arguments.task is None:
        compare()
        return
    empty, level = arguments.empty, arguments.case[-1]
    if arguments.task == "systole" and arguments.case[0] == "lb":
        name = f"lb_{level}"
        if arguments.smagorinsky != 0.1:
            name += f"_s{arguments.smagorinsky:g}"
        name += f"_c{arguments.sound:g}" if arguments.sound != 20.0 else ""
        if arguments.magic is not None:
            name += f"_m{arguments.magic:g}"
            warp_flow_lb.MAGIC = arguments.magic
        name += "_empty" if empty else ""
        record = systole_lb(float(level), arguments.smagorinsky, arguments.sound, empty)
        np.savez(OUTPUT / f"systole_{name}.npz", **record)
        print(f"{name}: {record['seconds']:.0f} s")
        return
    if level not in LEVELS:
        parser.error(f"The level must be one of {list(LEVELS)}")
    mesh = mesh_name(level, empty, arguments.vessel)
    steps = arguments.steps or LEVELS[level][2]
    if steps % 100:
        parser.error("--steps must be a multiple of 100")
    if arguments.task == "beats" and (arguments.steps or arguments.order != 2):
        parser.error("--steps and --order are for the first systole")
    if arguments.task == "mesh":
        make_mesh(level, empty, arguments.vessel)
    elif arguments.task == "beats":
        np.savez(OUTPUT / f"spacing_ns_{mesh}.npz", **beats_ns(mesh, empty, steps))
    else:
        name = f"ns_{mesh_name(level, False, arguments.vessel)}"
        name += f"_n{steps}" if steps != LEVELS[level][2] else ""
        name += "_first" if arguments.order == 1 else ""
        name += "_empty" if empty else ""
        record = systole_ns(mesh, empty, steps, arguments.order)
        np.savez(OUTPUT / f"systole_{name}.npz", **record)
        print(f"{name}: {record['seconds']:.0f} s, {record['unconverged']} unconverged")


if __name__ == "__main__":
    main()
