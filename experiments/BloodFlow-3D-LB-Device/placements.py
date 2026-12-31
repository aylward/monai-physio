"""Peak force and pressure loss of a sphere from one ejection, at several placements.

A run starts from rest shortly before an ejection of the strongest of the three heart
beats of the inflow, with the sphere as part of the vessel wall, and ends after the
force and the pressure loss have peaked. The ``quick`` setting has a lattice of 1.2 mm
with 0.6 mm in a box around the sphere and 0.3 mm in a smaller one; ``reference`` has
0.25 mm everywhere. ``one_box`` and ``coarse`` are controls that must miss the limits,
and the other settings show what the errors depend on.

The pressure loss that a sphere causes is the pressure difference over it minus that of
the empty vessel on the same lattices. The boxes stand at stations every 5 mm along the
vessel and are made for the next even diameter, so that one empty run serves every sphere
near a station. It keeps the pressure all along the box. ``--centered`` puts the boxes
at the sphere instead, which shows what the shared empty run costs.

    python placements.py run mid quick            # one sphere
    python placements.py run mid quick --empty    # the vessel without it
    python placements.py run between quick --centered   # also with --empty
    python placements.py compare    # all records against 0.25 mm, or 0.2 mm without it
    python placements.py reach 10                 # where the boxes fit, for a diameter
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import product
from typing import Any, NamedTuple
from unittest.mock import patch

import numpy as np
import pyvista as pv
import warp as wp
from compare_spacing import DOWNSTREAM_MM, UPSTREAM_MM, load
from device import sphere
from refinement import WarpFlowRefinedLB
from run import OUTPUT
from sampling import RefinedSampler
from scipy.spatial import cKDTree

from monai_physio.aorta import (
    AortaProcessFlow,
    AortaProcessFlowLiveLB,
    workflow_simulate_flow_3d_lb,
)
from monai_physio.process_flow_boundaries import ProcessFlowBoundaries


class Placement(NamedTuple):
    """A sphere: its place along the vessel, distance from the axis, and diameter."""

    arc_mm: float
    off_axis_mm: float
    diameter_mm: float


class Setting(NamedTuple):
    """The lattices of a run, coarsest first, and how it is run."""

    spacing_mm: float
    boxes: int
    smagorinsky: float
    #: Eddy viscosity constant of the smaller box.
    inner_smagorinsky: float
    #: The solver rounds its steps up to an even number, so it takes at least this.
    sound_m_s: float
    #: Start in ms after the late filling before the beat.
    start_ms: int


PLACEMENTS = {
    "mid": Placement(175.0, 0.0, 10.0),
    "low": Placement(205.0, 0.0, 10.0),
    "side": Placement(175.0, -2.5, 10.0),
    # 2.1 mm from the wall, as near as the largest sphere.
    "near": Placement(175.0, -3.25, 10.0),
    # 1.4 mm from the wall, nearer than the live flow allows.
    "narrow": Placement(175.0, 2.5, 10.0),
    "small": Placement(175.0, 0.0, 6.0),
    "large": Placement(175.0, 0.0, 12.0),
    "largest": Placement(175.0, 0.0, 13.5),
    # As far from a station as a sphere can be.
    "between": Placement(177.4, 0.0, 10.0),
    "small_between": Placement(177.4, 0.0, 6.0),
    "largest_between": Placement(177.4, 0.0, 13.5),
    # The first station behind the arch where no box reaches a port.
    "arch": Placement(125.0, 0.0, 10.0),
    "largest_arch": Placement(125.0, 0.0, 13.5),
    # Where the vessel is narrowest among the stations that boxes for 10 mm fit.
    "waist": Placement(245.0, 0.0, 10.0),
    "large_waist": Placement(245.0, 0.0, 12.0),
}
SETTINGS = {
    "reference": Setting(0.25, 0, 0.0, 0.0, 20.0, 200),
    # The reference where 0.25 mm blows up.
    "finer": Setting(0.2, 0, 0.0, 0.0, 20.0, 200),
    "quick": Setting(1.2, 2, 0.1, 0.07, 14.0, 250),
    "quick05": Setting(1.2, 2, 0.1, 0.05, 14.0, 250),
    "quick10": Setting(1.2, 2, 0.1, 0.1, 14.0, 250),
    "one_box": Setting(1.2, 1, 0.1, 0.0, 14.0, 250),
    "coarse": Setting(1.0, 0, 0.1, 0.0, 14.0, 250),
    # 0.25 mm around the sphere.
    "fine_box": Setting(1.0, 2, 0.1, 0.07, 14.0, 250),
    # 0.3 mm in the wider box and 0.6 mm outside, without a lattice of 1.2 mm.
    "wide_box": Setting(0.6, 1, 0.07, 0.0, 14.0, 250),
}
#: The strongest of the three beats of the inflow, counted from zero.
BEAT = 1
#: End of a run in ms, and when its start no longer disturbs the results.
END_MS, SETTLED_MS = 530, 450
#: Time between two values in ms.
EVERY_MS = 5
STATION_MM = 5.0
#: Distance in mm that a box keeps from the lumen beside it.
BESIDE_MM = 2.4


def spans_mm(diameter_mm: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the ends of both boxes along the vessel, from their station.

    The wider one holds both discs of the pressure loss, and the smaller one resolves
    the sphere and the beginning of its wake.
    """
    size, slack = 2 * np.ceil(diameter_mm / 2), STATION_MM / 2
    return (
        (min(-1.5 * size, -20.0) - slack, max(6.5 * size, 36.0) + slack),
        (-0.8 * size - slack, 2.0 * size + slack),
    )


class Vessel:
    """Places along the centerline of the vessel."""

    def __init__(self, geometry: dict[str, Any]) -> None:
        """Take the vessel without a sphere."""
        line: pv.PolyData = geometry["centerline"]
        self.points = np.asarray(line.points, dtype=np.float64)
        self.arc = np.asarray(line.point_data["arc_length_mm"])
        self.lumen = np.asarray(geometry["surface"].points, dtype=np.float64)
        self.lumen_arc = self.arc[cKDTree(self.points).query(self.lumen)[1]]

    def point_mm(self, arc_mm: float) -> np.ndarray:
        """Return a point of the centerline."""
        return np.array([np.interp(arc_mm, self.arc, x) for x in self.points.T])

    def across(self, arc_mm: float) -> np.ndarray:
        """Return two directions across the vessel."""
        axis = self.point_mm(arc_mm + 1.0) - self.point_mm(arc_mm - 1.0)
        side = np.cross(axis / np.linalg.norm(axis), [1.0, 0.0, 0.0])
        side /= np.linalg.norm(side)
        return np.stack([side, np.cross(axis / np.linalg.norm(axis), side)])

    def disc_m(self, arc_mm: float) -> np.ndarray:
        """Return the points of a disc of 8 mm radius across the vessel."""
        grid = np.stack(np.meshgrid(*[np.arange(-8.0, 8.1, 0.5)] * 2), axis=-1)
        grid = grid[np.linalg.norm(grid, axis=2) <= 8.0]
        return (self.point_mm(arc_mm) + grid @ self.across(arc_mm)) * 1e-3

    def box_m(self, low_mm: float, high_mm: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the corners of the box around a piece of the lumen."""
        part = self.lumen[(self.lumen_arc >= low_mm) & (self.lumen_arc <= high_mm)]
        return (
            (part.min(axis=0) - BESIDE_MM) * 1e-3,
            (part.max(axis=0) + BESIDE_MM) * 1e-3,
        )


def record_name(name: str, setting: str, empty: bool, centered: bool) -> str:
    """Return the name of a record; empty runs are shared by several spheres."""
    if not empty:
        return f"placement_{name}_{setting}{'_centered' if centered else ''}"
    if not SETTINGS[setting].boxes:
        return f"placement_empty_{setting}"
    place = PLACEMENTS[name]
    size = 2 * np.ceil(place.diameter_mm / 2)
    return f"placement_empty_{setting}_{station_mm(place, centered):g}_{size:g}"


def station_mm(place: Placement, centered: bool) -> float:
    """Return where the boxes stand: at the sphere, or at the station next to it."""
    if centered:
        return place.arc_mm
    return float(STATION_MM * np.floor(place.arc_mm / STATION_MM + 0.5))


def build(
    workflow: Any, inputs: dict[str, Any], geometry: dict[str, Any], how: Setting
) -> WarpFlowRefinedLB:
    """Return the solver with the coarsest lattice only."""
    outlets = [n for n, port in geometry["ports"].items() if port["role"] == "outlet"]
    with patch.object(workflow_simulate_flow_3d_lb, "WarpFlowLB", WarpFlowRefinedLB):
        solver, _, _ = workflow._build_stepper(
            geometry,
            workflow._prepare_domain(geometry),
            outlets,
            (inputs["inflow_m3_s"], inputs["inflow_interval_s"]),
            dt_s=1e-3,
            calibrate_outlets=False,
        )
    return solver


def refine(
    solver: WarpFlowRefinedLB,
    vessel: Vessel,
    how: Setting,
    station: float,
    diameter_mm: float,
) -> None:
    """Add the boxes of a setting at a station."""
    constants = (how.smagorinsky, how.inner_smagorinsky)
    for ends, constant in zip(
        spans_mm(diameter_mm)[: how.boxes], constants, strict=False
    ):
        low, high = (station + end for end in ends)
        solver.refine([vessel.box_m(low, high)], constant)


def run(name: str, setting: str, empty: bool, centered: bool) -> dict[str, Any]:
    """Compute one ejection and write its record."""
    place, how = PLACEMENTS[name], SETTINGS[setting]
    station = station_mm(place, centered)
    workflow, inputs, _ = load(how.smagorinsky)
    workflow.set_spacing_mm(how.spacing_mm)
    workflow.set_sound_speed_m_s(how.sound_m_s)
    geometry = inputs["geometry"]
    vessel, first = Vessel(geometry), geometry["surface"].n_cells
    gap_mm = 0.0
    if not empty:
        center = vessel.point_mm(place.arc_mm)
        center = center + place.off_axis_mm * vessel.across(place.arc_mm)[0]
        gap_mm = np.linalg.norm(vessel.lumen - center, axis=1).min()
        gap_mm -= place.diameter_mm / 2
        points, faces = sphere(place.diameter_mm)
        geometry = AortaProcessFlowLiveLB.with_device(geometry, points + center, faces)

    tic = time.perf_counter()
    solver = build(workflow, inputs, geometry, how)
    refine(solver, vessel, how, station, place.diameter_mm)
    wp.synchronize()
    setup_s = time.perf_counter() - tic

    if not empty:
        arcs = place.arc_mm + np.array([UPSTREAM_MM, DOWNSTREAM_MM])
    elif how.boxes:
        low, high = spans_mm(place.diameter_mm)[0]
        arcs = station + np.arange(np.ceil(low) + 3, np.floor(high) - 2)
    else:
        arcs = np.arange(8.0, vessel.arc.max() - 8.0)
    lattices = solver.lattices()
    discs = [vessel.disc_m(arc) for arc in arcs]
    sampler = RefinedSampler(lattices, np.concatenate(discs))
    disc = np.repeat(np.arange(len(discs)), [len(points) for points in discs])
    disc = disc[sampler.valid]
    count = np.bincount(disc, minlength=len(discs))
    links = []
    if not empty:
        links = solver.force_links(np.arange(first, geometry["surface"].n_cells))

    series, interval = inputs["inflow_m3_s"], inputs["inflow_interval_s"]
    steps = END_MS - how.start_ms
    times_s = BEAT + (how.start_ms + np.arange(1, steps + 1)) * 1e-3
    inflow = ProcessFlowBoundaries.inlet_flow(
        AortaProcessFlow.beat_start_s(series, interval) + times_s,
        series,
        interval,
        workflow.flow_parameters.inflow_smoothing_s,
    )[0]
    force, pressure, residual, mach = [], [], 0.0, 0.0
    tic = time.perf_counter()
    for start in range(0, steps, EVERY_MS):
        for value in inflow[start : start + EVERY_MS]:
            solver.launch(float(value))
        step = solver.sync()
        # The largest speed leaves out nodes without a number; the residual does not.
        if not np.isfinite(step["residual"]) or step["mach"] > 0.3:
            raise RuntimeError(f"Diverged {start + how.start_ms} ms after filling")
        residual, mach = max(residual, step["residual"]), max(mach, step["mach"])
        force.append(solver.force(links) if links else np.zeros(3))
        sums = np.bincount(disc, sampler.pressure(), minlength=len(discs))
        pressure.append(sums / count)
    report = {
        "placement": name,
        "setting": setting,
        "empty": empty,
        "centered": centered,
        "gap_mm": float(gap_mm),
        "spacing_mm": [lattice.spacing * 1e3 for lattice in lattices],
        "nodes": [int(getattr(x, "computed", x.n)) for x in lattices],
        "setup_s": setup_s,
        "run_s": time.perf_counter() - tic,
        "residual": float(residual),
        "mach": float(mach),
    }
    np.savez(
        OUTPUT / f"{record_name(name, setting, empty, centered)}.npz",
        time_ms=how.start_ms + EVERY_MS * np.arange(1, len(force) + 1),
        force=np.array(force),
        arc_mm=arcs,
        pressure=np.array(pressure),
        axis=vessel.point_mm(place.arc_mm + 1.0) - vessel.point_mm(place.arc_mm - 1.0),
        report=json.dumps(report),
    )
    return report


def peaks(name: str, files: list[str]) -> dict[str, float]:
    """Return the peaks of a sphere from its record and that of the empty vessel."""
    place = PLACEMENTS[name]
    with np.load(OUTPUT / f"{files[0]}.npz") as own:
        with np.load(OUTPUT / f"{files[1]}.npz") as empty:
            before = [
                np.array(
                    [np.interp(arc, empty["arc_mm"], p) for p in empty["pressure"]]
                )
                for arc in place.arc_mm + np.array([UPSTREAM_MM, DOWNSTREAM_MM])
            ]
        report, late = json.loads(str(own["report"])), own["time_ms"] > SETTLED_MS
        along = own["force"] @ own["axis"] / np.linalg.norm(own["axis"])
        loss = own["pressure"] @ [1.0, -1.0] - (before[0] - before[1])
        force = np.linalg.norm(own["force"], axis=1)
        return {
            "force_mN": float(force[late].max() * 1e3),
            "along_mN": float(along[late].max() * 1e3),
            "loss_Pa": float(loss[late].max()),
            "force_at_ms": float(own["time_ms"][late][force[late].argmax()]),
            "loss_at_ms": float(own["time_ms"][late][loss[late].argmax()]),
            **{key: report[key] for key in ("setup_s", "run_s", "residual", "gap_mm")},
        }


def compare() -> dict[str, Any]:
    """Print and write the peaks of all records, and their errors."""
    table: dict[str, Any] = {}
    errors = {"force_mN": "force", "along_mN": "along", "loss_Pa": "loss"}
    for name, setting, centered in product(PLACEMENTS, SETTINGS, (False, True)):
        files = [record_name(name, setting, empty, centered) for empty in (False, True)]
        if not all((OUTPUT / f"{file}.npz").exists() for file in files):
            continue
        row = peaks(name, files)
        against = table.get(f"{name} reference") or table.get(f"{name} finer")
        if against:
            for key, error in errors.items():
                row[f"{error}_error"] = row[key] / against[key] - 1
        case = f"{name} {setting}{' centered' if centered else ''}"
        table[case] = row
        print(f"{case:32s}" + "  ".join(f"{k} {value:.4g}" for k, value in row.items()))
    (OUTPUT / "placements.json").write_text(json.dumps(table, indent=1) + "\n")
    return table


def reach(diameter_mm: float) -> dict[str, Any]:
    """Print and write the nodes of each lattice at every station of the vessel.

    A station where a box reaches a port has none.
    """
    how = SETTINGS["quick"]
    workflow, inputs, _ = load(how.smagorinsky)
    workflow.set_spacing_mm(how.spacing_mm)
    workflow.set_sound_speed_m_s(how.sound_m_s)
    vessel = Vessel(inputs["geometry"])
    nodes: dict[str, Any] = {}
    for station in np.arange(2 * STATION_MM, vessel.arc.max() - STATION_MM, STATION_MM):
        solver = build(workflow, inputs, inputs["geometry"], how)
        try:
            refine(solver, vessel, how, station, diameter_mm)
        except ValueError as error:
            if "port" not in str(error):
                raise
            nodes[f"{station:g}"] = None
        else:
            nodes[f"{station:g}"] = [
                int(getattr(x, "computed", x.n)) for x in solver.lattices()
            ]
        print(f"{station:g} mm: {nodes[f'{station:g}']}", flush=True)
    file = OUTPUT / f"placement_reach_{diameter_mm:g}.json"
    file.write_text(json.dumps(nodes, indent=1) + "\n")
    return nodes


def main() -> None:
    """Run one case, or compare the records."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run", help="compute one ejection")
    one.add_argument("placement", choices=PLACEMENTS)
    one.add_argument("setting", choices=SETTINGS)
    one.add_argument("--empty", action="store_true", help="without the sphere")
    one.add_argument("--centered", action="store_true", help="boxes at the sphere")
    commands.add_parser("compare", help="compare the records")
    where = commands.add_parser("reach", help="find where the boxes fit")
    where.add_argument("diameter", type=float, help="diameter of the sphere in mm")
    arguments = parser.parse_args()
    if arguments.command == "compare":
        compare()
        return
    if arguments.command == "reach":
        reach(arguments.diameter)
        return
    case = (arguments.placement, arguments.setting, arguments.empty, arguments.centered)
    print(json.dumps(run(*case)))


if __name__ == "__main__":
    main()
