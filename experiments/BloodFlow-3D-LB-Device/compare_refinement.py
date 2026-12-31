"""Compare a lattice with finer boxes with one that is as fine everywhere.

The tube of ``run.py``, its inflow and its sphere, which is part of the wall here, and
the aorta of ``compare_spacing.py``::

  python compare_refinement.py tube 0.5 1     # 0.25 mm around the sphere
  python compare_refinement.py tube 0.25 0    # 0.25 mm everywhere
  python compare_refinement.py aorta 0.5 1    # the same in the aorta

Each run writes ``output/tube_<name>.npz``, which ``compare_tubes.py`` reads, or
``output/spacing_<name>.npz`` with the records of ``compare_spacing.py``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from typing import Any
from unittest.mock import patch

import numpy as np
import pyvista as pv
import warp as wp
from compare_spacing import ARC_MM, record, start_flow
from device import sphere
from refinement import WarpFlowRefinedLB
from run import CENTER_Z, DIAMETER, FLOW_USD, OUTPUT
from sampling import RefinedSampler

from monai_physio.aorta import (
    AortaProcessFlowLiveLB,
    AortaProcessFlowUSD,
    workflow_simulate_flow_3d_lb,
)
from monai_physio.process_flow_boundaries import ProcessFlowBoundaries, Windkessel

#: Ends of the box of each level along the flow, in diameters from the sphere's center.
SPANS = ((-1.5, 6.5), (-0.8, 2.0))
RADIUS, LENGTH = 0.010, 0.120
CENTER = np.array([0.0013, 0.0007, CENTER_Z])


def tube_surface(empty: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return points, faces and regions of the tube, and the faces of the sphere."""
    surface = (
        pv.Cylinder(
            center=(0, 0, LENGTH / 2),
            direction=(0, 0, 1),
            radius=RADIUS,
            height=LENGTH,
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
    regions[np.abs(z) < 1e-6], regions[np.abs(z - LENGTH) < 1e-6] = 1, 2
    if empty:
        return points, faces, regions, np.zeros(0, dtype=int)
    local, sphere_faces = sphere(DIAMETER, 4)
    wall = np.arange(len(faces), len(faces) + len(sphere_faces))
    faces = np.vstack([faces, sphere_faces[:, ::-1] + len(points)])
    regions = np.append(regions, np.zeros(len(sphere_faces), dtype=int))
    return np.vstack([points, local + CENTER]), faces, regions, wall


def tube_inflow() -> np.ndarray:
    """Return the flow of the descending aorta in m^3/s, every ms of a beat."""
    workflow, inputs = AortaProcessFlowUSD(log_level="WARNING").load_run(str(FLOW_USD))
    flow = ProcessFlowBoundaries.inlet_flow(
        np.arange(1, 1001) * 1e-3,
        inputs["inflow_m3_s"],
        inputs["inflow_interval_s"],
        workflow.flow_parameters.inflow_smoothing_s,
    )[0]
    return np.asarray(0.7 * flow)


def tube(name: str, arguments: argparse.Namespace) -> dict[str, Any]:
    """Average the pulsatile flow past the sphere by phase, as ``run.py tube`` does."""
    points, faces, regions, wall = tube_surface(arguments.empty)
    flow = tube_inflow() * arguments.inflow
    solver = WarpFlowRefinedLB(
        points,
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(1e7, 0.0, 1.0, 0.0)},
        dt=1e-3,
        spacing=arguments.spacing_mm * 1e-3,
        smagorinsky=arguments.smagorinsky,
    )
    solver.returns_mass = not arguments.leak
    if arguments.box:
        spans = [arguments.box]
    else:
        spans = [
            [CENTER_Z + end * DIAMETER for end in span]
            for span in SPANS[: arguments.levels]
        ]
    for low, high in spans:
        corners = np.array([[-1.0, -1.0, low], [1.0, 1.0, high]])
        solver.refine([(corners[0], corners[1])], arguments.fine_smagorinsky)
    links = None if arguments.empty else solver.force_links(wall)
    bins, skip, beats = 20, 2, arguments.beats
    grid = [np.arange(-9.5, 10) * 1e-3] * 2 + [CENTER_Z + np.arange(-14.5, 55) * 1e-3]
    grid_points = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, 3)
    around = RefinedSampler(solver.lattices(), grid_points)
    velocity = np.zeros((max(beats - skip, 0), bins, around.valid.sum(), 3))
    first = np.zeros((8, around.valid.sum(), 3))
    force = np.zeros((beats, 200, 3))
    balance = np.zeros((beats, 200))
    returned = np.zeros((beats, 200, 2))
    steps = np.zeros((beats, 200, 2, 2, 2))
    residual, mach = 0.0, 0.0
    tic = time.perf_counter()
    for number in range(beats):
        for index in range(1000):
            solver.launch(flow[index])
            if index % 5 == 4:
                step = solver.sync()
                if not np.isfinite(step["residual"]) or step["mach"] > 0.3:
                    raise RuntimeError(f"Diverged in beat {number + 1} at {index} ms")
                if number >= 1:
                    residual = max(residual, step["residual"])
                mach = max(mach, step["mach"])
                balance[number, index // 5] = step["balance_m3"]
                for depth, level in enumerate(solver.levels):
                    net = np.abs(step["returned_m3_s"][depth]).max()
                    returned[number, index // 5, depth] = net
                    jumps = level.pressure_steps()
                    steps[number, index // 5, depth, :, : jumps.shape[1]] = jumps
                if links is not None:
                    force[number, index // 5] = solver.force(links) * 1e3
            if number == 0 and index in range(249, 649, 50):
                if index % 5 != 4:
                    solver.sync()
                first[(index - 249) // 50] = around.velocity()
            if number >= skip and index % 50 == 24:
                velocity[number - skip, index // 50] = around.velocity()
        wp.synchronize()
        print(f"{name}: beat {number + 1} of {beats}", flush=True)
    seconds = time.perf_counter() - tic
    np.savez(
        OUTPUT / f"tube_{name}.npz",
        valid=around.valid,
        velocity=velocity.astype(np.float32),
        first=first.astype(np.float32),
        force=force,
        balance=balance,
        returned=returned,
        pressure_steps=steps,
    )
    axial = force[skip:, :, 2].mean(axis=0) if beats > skip else force[0, :, 2]
    inflow = flow.sum() * 1e-3
    return {
        "nodes": [int(getattr(x, "computed", x.n)) for x in solver.lattices()],
        "seconds_per_beat": seconds / beats,
        "residual": residual,
        "accumulated_mass_error_of_inflow": float(balance.sum() / (inflow * beats)),
        "returned_largest_of_peak_inflow": (
            returned.max(axis=(0, 1)) / flow.max()
        ).tolist(),
        # By level: the step across an interface, and the error of the layer beside it.
        "largest_pressure_step_Pa": np.abs(steps).max(axis=(0, 1, 4)).tolist(),
        "mach": mach,
        "peak_drag_mN": float(axial.max()),
        "drag_first_beat_mN": force[0, 50:130:10, 2].tolist(),
    }


class RefinedFlow(AortaProcessFlowLiveLB):
    """The flow of a whole aorta with finer boxes around the sphere."""

    def __init__(
        self, spans: Sequence[tuple[float, float]], smagorinsky: float
    ) -> None:
        """Set the ends of each finer lattice, as ``SPANS``, and its eddy viscosity."""
        super().__init__(log_level="WARNING")
        self.spans, self.fine_smagorinsky = spans, smagorinsky

    def _build(self, *arguments: Any) -> None:
        """Build the lattices at rest."""
        with patch.object(
            workflow_simulate_flow_3d_lb, "WarpFlowLB", WarpFlowRefinedLB
        ):
            super()._build(*arguments)
        solver: Any = self.solver
        for low, high in self.spans:
            ends = ARC_MM + np.array([low, high]) * DIAMETER * 1e3
            arc = np.linspace(*ends, 50)
            line = np.array([self.centerline_point_mm(a) for a in arc])
            # The whole lumen, which is about 20 mm wide, and no farther along it.
            lower, upper = line.min(axis=0), line.max(axis=0)
            lower[:2] -= 14.0
            upper[:2] += 14.0
            solver.refine([(lower * 1e-3, upper * 1e-3)], self.fine_smagorinsky)


def aorta(name: str, arguments: argparse.Namespace) -> dict[str, Any]:
    """Record the flow of the aorta as ``compare_spacing.py`` does."""
    fine = arguments.fine_smagorinsky
    if fine is None:
        fine = arguments.smagorinsky
    flow, wall = start_flow(
        arguments.spacing_mm,
        arguments.smagorinsky,
        arguments.empty,
        "rest",
        flow=RefinedFlow(SPANS[: arguments.levels], fine),
    )
    solver: Any = flow.solver
    result = {
        "nodes": [int(getattr(x, "computed", x.n)) for x in solver.lattices()],
        "interfaces": [len(level.lost) for level in solver.levels],
        "links_without_child": [x.links_without_child for x in solver.levels],
        "orphans": [level.orphans for level in solver.levels],
    }
    print(json.dumps(result), flush=True)
    beats = arguments.beats
    record(name, flow, None if arguments.empty else wall, beats, solver.lattices())
    data = np.load(OUTPUT / f"spacing_{name}.npz")
    for key in ("seconds_per_beat", "residual", "mach", "balance_of_inflow"):
        result[key] = float(data[key])
    result["largest_pressure_step_Pa"] = data["pressure_step_pa"].tolist()
    result["peak_force_mN"] = float(data["force"].mean(axis=0).max() * 1e3)
    return result


def main() -> None:
    """Run one case and write its record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("tube", "aorta"))
    parser.add_argument("spacing_mm", type=float, help="of the coarsest lattice")
    parser.add_argument("levels", type=int, choices=(0, 1, 2), help="finer lattices")
    parser.add_argument("--empty", action="store_true", help="without the sphere")
    parser.add_argument("--smagorinsky", type=float, default=0.1)
    parser.add_argument("--fine-smagorinsky", type=float, help="of the finer lattices")
    parser.add_argument("--beats", type=int, default=6)
    parser.add_argument("--box", type=float, nargs=2, help="ends of one box in m")
    parser.add_argument("--leak", action="store_true", help="do not return lost mass")
    parser.add_argument("--inflow", type=float, default=1.0, help="factor, tube only")
    parser.add_argument("--tag", default="", help="end of the name")
    arguments = parser.parse_args()
    tube_only = arguments.leak or arguments.box or arguments.inflow != 1.0
    if arguments.case == "aorta" and tube_only:
        parser.error("--leak, --box and --inflow are for the tube")
    if arguments.case == "aorta" and (arguments.beats < 6 or arguments.beats % 3):
        parser.error("the aorta needs a multiple of three beats, at least six")
    if (arguments.box or arguments.inflow != 1.0) and not arguments.tag:
        parser.error("--box and --inflow need a --tag, which their record is named by")
    name = f"refined_{arguments.spacing_mm:g}_{arguments.levels}"
    for key in ("smagorinsky", "fine_smagorinsky"):
        value = getattr(arguments, key)
        if value != parser.get_default(key):
            name += f"_{key[0]}{value:g}"
    name += arguments.tag + ("_leak" if arguments.leak else "")
    name += "_empty" if arguments.empty else ""
    result = (tube if arguments.case == "tube" else aorta)(name, arguments)
    result["gpu"] = wp.get_device().name
    text = json.dumps(result, indent=2)
    kind = "tube" if arguments.case == "tube" else "spacing"
    (OUTPUT / f"{kind}_{name}.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
