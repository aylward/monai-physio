"""Carry an eddy through a finer box, to see what the sides of the box do to it.

Blood streams uniformly through a wide tube whose wall moves along, and carries an eddy
of 4 mm radius into a box of half the spacing and out of it again. The velocity is
compared with a lattice of a quarter of the spacing everywhere, relative to that of the
eddy, before the eddy reaches the box, at its front, inside, at its back and after it::

  python carried_eddy.py

The box spans the whole tube or only its middle. The populations that enter it are
taken as they are (``copied``), interpolated (``linear``), or interpolated with a shift
along their direction (``shifted``, what ``refinement.py`` does). The result goes to
``output/carried_eddy.json``. The fluid has twice the viscosity of blood: lattices of
1 and 0.5 mm then have the relaxation times of 0.5 and 0.25 mm in blood. As there, only
the coarse one has eddy viscosity.
"""

from __future__ import annotations

import json
from typing import Any, Optional

import numpy as np
import pyvista as pv
from refinement import WarpFlowRefinedLB
from run import OUTPUT
from sampling import RefinedSampler

from monai_physio.process_flow_boundaries import Windkessel
from monai_physio.warp_flow_lb import WarpFlowLB

STREAM, SWIRL, EDDY, START = 0.4, 0.2, 0.004, 0.016
RADIUS, LENGTH, SPACING, VISCOSITY = 0.015, 0.080, 1e-3, 0.008
#: The box along the tube, and the times in ms at which the flow is compared.
BOX, TIMES = (0.032, 0.048), (15, 40, 60, 80, 105)


def velocity(points: np.ndarray, time: float = 0.0) -> np.ndarray:
    """Return the stream with the eddy as it would be without viscosity in m/s."""
    offset = points - [0.0005, 0.0003, START + STREAM * time]
    size = SWIRL * np.exp(0.5 - np.sum(offset**2, axis=1) / (2 * EDDY**2)) / EDDY
    return np.stack(
        [0 * size, -size * offset[:, 2], STREAM + size * offset[:, 1]], axis=1
    )


def build(spacing: float, smagorinsky: float = 0.0) -> Any:
    """Return the solver of the tube without boxes."""
    tube = (
        pv.Cylinder(
            center=(0, 0, LENGTH / 2),
            direction=(0, 0, 1),
            radius=RADIUS,
            height=LENGTH,
            resolution=192,
        )
        .triangulate()
        .clean()
        .compute_normals(auto_orient_normals=True, point_normals=False)
    )
    points, faces = np.asarray(tube.points, dtype=float), np.asarray(tube.regular_faces)
    z = points[faces].mean(axis=1)[:, 2]
    regions = np.zeros(len(faces), dtype=int)
    regions[np.abs(z) < 1e-6], regions[np.abs(z - LENGTH) < 1e-6] = 1, 2
    outlet = Windkessel(0.0, 0.0, 1.0, 0.0)
    solver = WarpFlowRefinedLB(
        points,
        faces,
        regions,
        inlet_region=1,
        outlets={2: outlet},
        dt=1e-3,
        spacing=spacing,
        viscosity=VISCOSITY,
        smagorinsky=smagorinsky,
        blunt_fraction=1e-6,
    )
    wall = np.zeros((len(faces), 3))
    wall[regions == 0, 2] = STREAM
    solver.set_wall_velocity(wall)
    solver.wall_start.assign(solver.wall_velocity)
    return solver


def run(solver: Any, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the velocity at every time, and which points have one."""
    for lattice in solver.lattices():
        own = velocity(lattice.node_points) / lattice.speed_unit
        WarpFlowLB.reset(lattice, np.zeros(lattice.n), own)
    solver.mass = solver._total_mass()
    flow = STREAM * np.pi * RADIUS**2
    solver._previous_inflow = flow
    sampler = RefinedSampler(solver.lattices(), points)
    found, now = [], 0
    for time in TIMES:
        for _ in range(time - now):
            solver.launch(flow)
        step, now = solver.sync(), time
        if not np.isfinite(step["residual"]) or step["mach"] > 0.3:
            raise RuntimeError(f"Diverged before {time} ms")
        found.append(sampler.velocity())
    solver.close()
    return np.array(found), sampler.valid


def case(points: np.ndarray, width: Optional[float], filling: str) -> Any:
    """Run the coarse lattice with a box of some half width in m."""
    solver = build(SPACING, 0.1)
    if width is not None:
        corners = np.array([[-width, -width, BOX[0]], [width, width, BOX[1]]])
        level = solver.refine([(corners[0], corners[1])], 0.0)
        if filling != "shifted":
            level.ghost_shift.zero_()
        if filling == "copied":
            level.ghost_offset.zero_()
    return run(solver, points)


def main() -> None:
    """Run all cases and write their errors."""
    # The coarse nodes, where no lattice needs an interpolation of first order.
    solver = build(SPACING)
    points = solver.node_points[np.hypot(*solver.node_points[:, :2].T) < 0.011]
    solver.close()
    runs = {"quarter spacing everywhere": run(build(SPACING / 4), points)}
    runs["half spacing everywhere"] = run(build(SPACING / 2), points)
    runs["no box"] = case(points, None, "")
    for name, width in (("whole tube", 1.0), ("middle", 0.0095)):
        for filling in ("copied", "linear", "shifted"):
            runs[f"{name}, {filling}"] = case(points, width, filling)
    valid = np.all([v for _, v in runs.values()], axis=0)
    fields = {name: f[:, valid[v]] for name, (f, v) in runs.items()}
    finest = fields.pop("quarter spacing everywhere")
    eddy = np.linalg.norm(finest - [0.0, 0.0, STREAM], axis=(1, 2))
    errors = {
        name: (np.linalg.norm(field - finest, axis=(1, 2)) / eddy).round(4).tolist()
        for name, field in fields.items()
    }
    result = {"times_ms": TIMES, "points": int(valid.sum()), "errors": errors}
    text = json.dumps(result, indent=2)
    (OUTPUT / "carried_eddy.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
