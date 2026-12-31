"""Check the Navier-Stokes solver alone against two known flows.

A vortex that a uniform flow carries is an exact solution of the Navier-Stokes
equations. A scheme that damps it faster than the viscosity does acts like a more
viscous fluid, by a factor that is measured here in two ways: from the energy that is
left, and by the viscosity whose exact solution fits the velocity best. The second
flow is the slow flow past a sphere in a tube of ``creeping.py``::

  python check_ns.py vortex 2 1.0             # scheme and time step in ms
  python check_ns.py vortex 2 1.0 --jitter    # also --element 1.0
  python check_ns.py sphere 0.1 0.2           # element sizes on sphere and tube in mm
  python check_ns.py                          # lists the results

Each run writes ``output/check_ns_<name>.json``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from typing import Any

import numpy as np
import pyvista as pv
from creeping import DIAMETER, LENGTH, RADIUS, VISCOSITY, wall_factor
from run import OUTPUT
from scipy.optimize import minimize_scalar

from monai_physio.process_flow_boundaries import Windkessel
from monai_physio.process_volumetric_mesh import ProcessVolumetricMesh
from monai_physio.warp_flow_ns import WarpFlowNS

#: Vortex: radius, largest speed, speed of the flow that carries it, and time.
CORE, SPIN, SPEED, SECONDS = 0.0025, 0.2, 0.4, 0.08
#: Box in m; the vortex starts at START on its axis and ends 6 mm from the other end.
START = 0.008
BOX = (2 * START + SPEED * SECONDS - 0.002, 0.016, 0.010)
BLOOD = 0.004 / 1060


def box_mesh(size: float, jitter: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return a box of cubes of *size*, each cut in six tetrahedra."""
    cells = [round(side / size) for side in BOX]
    axes = [np.linspace(0, side, n + 1) for side, n in zip(BOX, cells, strict=True)]
    axes[1] -= BOX[1] / 2
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    if jitter:
        low, high = points.min(axis=0) + 1e-9, points.max(axis=0) - 1e-9
        inner = np.all((points > low) & (points < high), axis=1)
        shift = np.random.default_rng(1).uniform(-0.15, 0.15, (inner.sum(), 3))
        points[inner] += shift * size
    number = np.arange(len(points)).reshape([n + 1 for n in cells])
    tetrahedra = []
    for order in itertools.permutations(range(3)):
        corner = np.zeros(3, dtype=int)
        path = [corner.copy()]
        for axis in order:
            corner[axis] = 1
            path.append(corner.copy())
        nodes = [
            number[tuple(slice(o, o + n) for o, n in zip(offset, cells, strict=True))]
            for offset in path
        ]
        tetrahedra.append(np.column_stack([n.ravel() for n in nodes]))
    cells4 = np.concatenate(tetrahedra)
    corners = points[cells4]
    inverted = np.linalg.det(corners[:, 1:] - corners[:, :1]) < 0
    cells4[inverted] = cells4[inverted][:, [1, 0, 2, 3]]
    return points, cells4


def vortex(time_order: int, dt: float, size: float, jitter: bool) -> dict[str, Any]:
    """Return how fast the vortex decays, and the error of its velocity."""
    points, tetrahedra = box_mesh(size, jitter)
    faces = ProcessVolumetricMesh.boundary_faces(tetrahedra)
    x = points[faces][:, :, 0]
    regions = np.zeros(len(faces), dtype=int)
    regions[np.all(x < 1e-9, axis=1)] = 1
    regions[np.all(x > BOX[0] - 1e-9, axis=1)] = 2
    solver = WarpFlowNS(
        points,
        tetrahedra,
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(0.0, 0.0, 1.0, 0.0)},
        dt=dt,
        time_order=time_order,
    )
    nodes, uniform = solver.dof_points, np.array([SPEED, 0.0, 0.0])

    def exact(t: float, viscosity: float = BLOOD) -> np.ndarray:
        """Return the velocity after *t* seconds of a fluid of any viscosity."""
        dx, dy = nodes[:, 0] - (START + SPEED * t), nodes[:, 1]
        spread = CORE**2 + 4 * viscosity * t
        turn = SPIN * np.sqrt(2 * np.e) / CORE * (CORE**2 / spread) ** 2
        turn = turn * np.exp(-(dx**2 + dy**2) / spread)
        return np.column_stack([SPEED - turn * dy, turn * dx, 0 * dx])

    inlet = np.unique(solver.face_dofs[regions == 1])
    solver.reset(exact(0.0), previous_velocity=exact(-dt))
    steps = round(SECONDS / dt)
    residual = 0.0
    tic = time.perf_counter()
    for index in range(1, steps + 1):
        velocity = exact(index * dt)
        solver.inlet_shape = np.zeros_like(velocity)
        solver.inlet_shape[inlet] = velocity[inlet]
        residual = max(residual, solver.step(1.0, velocity)["residual"])
    middle = np.abs(nodes[:, 2] - BOX[2] / 2) < 0.6 * size
    found = solver.velocity()[middle] - uniform
    solver.close()

    def error(viscosity: float) -> float:
        """Return the velocity error against a fluid of some viscosity."""
        wanted = exact(SECONDS, viscosity)[middle] - uniform
        return float(np.linalg.norm(found - wanted) / np.linalg.norm(wanted))

    # The energy that is left, from that of the exact solution at the same nodes.
    kept = np.sum(found**2) / np.sum((exact(SECONDS)[middle] - uniform) ** 2)
    kept *= (CORE**2 / (CORE**2 + 4 * BLOOD * SECONDS)) ** 2
    fit = minimize_scalar(
        lambda power: np.linalg.norm(
            found - exact(SECONDS, BLOOD * np.exp(power))[middle] + uniform
        ),
        bounds=(-3, 4),
        method="bounded",
    )
    return {
        "tetrahedra": len(tetrahedra),
        "seconds_per_step": (time.perf_counter() - tic) / steps,
        "largest_residual": residual,
        "viscosity_by_energy": float(
            (kept**-0.5 - 1) * CORE**2 / (4 * SECONDS) / BLOOD
        ),
        "viscosity_by_fit": float(np.exp(fit.x)),
        "velocity_error": error(BLOOD),
    }


def slow_sphere(size_mm: float, wall_size_mm: float) -> dict[str, Any]:
    """Return the wall factor of a sphere of half the diameter of a tube."""
    tube = pv.Cylinder(
        center=(0, 0, LENGTH / 2),
        direction=(0, 0, 1),
        radius=RADIUS,
        height=LENGTH,
        resolution=128,
    )
    tube = tube.triangulate().clean()
    tube = tube.compute_normals(auto_orient_normals=True, point_normals=False)
    ball = pv.Icosphere(radius=DIAMETER / 2, center=(0, 0, LENGTH / 2), nsub=5)
    surface = pv.PolyData.from_regular_faces(
        np.vstack([tube.points, ball.points]) * 1e3,
        np.vstack([tube.regular_faces, ball.regular_faces[:, ::-1] + tube.n_points]),
    )
    # Flat triangles make the tube narrower, so its wall beside the sphere is fine too.
    angle = np.arange(0, 2 * np.pi, size_mm / RADIUS * 1e-3)
    height = np.arange(-3.0, 3.0, size_mm) + LENGTH / 2 * 1e3
    turn, z = (a.ravel() for a in np.meshgrid(angle, height))
    wall = np.column_stack(
        [np.cos(turn) * RADIUS * 1e3, np.sin(turn) * RADIUS * 1e3, z]
    )
    sizes = np.vstack(
        [
            np.column_stack([ball.points * 1e3, np.full(ball.n_points, size_mm)]),
            np.column_stack([wall, np.full(len(wall), wall_size_mm)]),
        ]
    )
    tools = ProcessVolumetricMesh(log_level="WARNING")
    mesh = tools.fill_surface_netgen(surface, 0.5, sizes)
    points, tetrahedra = tools.tetrahedra_arrays(mesh)
    points *= 1e-3
    faces = tools.boundary_faces(tetrahedra)
    distance = np.linalg.norm(points[faces] - [0, 0, LENGTH / 2], axis=2).max(axis=1)
    on_ball = distance < 1.01 * DIAMETER / 2
    corners = points[faces[on_ball]]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    z = points[faces][:, :, 2]
    regions = np.zeros(len(faces), dtype=int)
    regions[np.all(z < 1e-9, axis=1)] = 1
    regions[np.all(z > LENGTH - 1e-9, axis=1)] = 2
    solver = WarpFlowNS(
        points,
        tetrahedra,
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(1e9, 0.0, 1.0, 0.0)},
        dt=0.05,
        viscosity=VISCOSITY,
        precision="float64",
        time_order=2,
    )
    mean_speed, forces = 0.0005, []
    nodes = np.unique(solver.face_dofs[on_ball])
    for _ in range(16):
        step = solver.step(mean_speed * np.pi * RADIUS**2)
        forces.append(solver.wall_force()[nodes].sum(axis=0)[2])
    solver.close()
    return {
        "tetrahedra": len(tetrahedra),
        "sphere_area_over_exact": float(
            np.linalg.norm(normals, axis=1).sum() / 2 / (np.pi * DIAMETER**2)
        ),
        "residual": step["residual"],
        "last_change": float(forces[-1] / forces[-2] - 1),
        "wall_factor": float(
            forces[-1] / (3 * np.pi * VISCOSITY * DIAMETER * 2 * mean_speed)
        ),
        "haberman_sayre": wall_factor(DIAMETER / RADIUS / 2),
    }


def main() -> None:
    """Run one check, or list the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", nargs="?", choices=("vortex", "sphere"))
    parser.add_argument("values", nargs="*", type=float)
    parser.add_argument("--element", type=float, default=0.5, help="in mm")
    parser.add_argument("--jitter", action="store_true", help="irregular elements")
    arguments = parser.parse_args()
    if arguments.check is None:
        for path in sorted(OUTPUT.glob("check_ns_*.json")):
            print(path.stem.removeprefix("check_ns_"), path.read_text(encoding="utf-8"))
        return
    if arguments.check == "vortex":
        order, dt_ms = arguments.values
        name = f"vortex_{order:g}_{dt_ms:g}_{arguments.element:g}"
        name += "_jitter" if arguments.jitter else ""
        result = vortex(
            int(order), dt_ms * 1e-3, arguments.element * 1e-3, arguments.jitter
        )
    else:
        size_mm, wall_size_mm = arguments.values
        name = f"sphere_{size_mm:g}_{wall_size_mm:g}"
        result = slow_sphere(size_mm, wall_size_mm)
    text = json.dumps(result, indent=2)
    (OUTPUT / f"check_ns_{name}.json").write_text(text, encoding="utf-8")
    print(name, text)


if __name__ == "__main__":
    main()
