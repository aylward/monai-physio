"""Drag and vortex shedding of a sphere in a uniform stream, on nested lattices.

The sphere stands ten diameters behind the inlet, on the axis of a tube of ten
diameters whose wall moves with the stream, so that the wall has no boundary layer.
Only the lattice outside of all boxes has eddy viscosity, without which the rim of the
inlet diverges at a Reynolds number of 300::

  python sphere_benchmark.py 100
  python sphere_benchmark.py 300 --cells 80

Published values for unbounded flow (README.rst names the sources): drag coefficient
1.09 at a Reynolds number of 100; 0.656 to 0.665 at 300, where vortices are shed 0.134
to 0.137 times while the stream passes one diameter. The result goes to
``output/sphere_<Reynolds number>_<cells>.json``, the forces to an ``.npz`` file.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
import pyvista as pv
import warp as wp
from device import sphere
from refinement import WarpFlowRefinedLB
from run import OUTPUT
from sampling import RefinedSampler

from monai_physio.process_flow_boundaries import Windkessel
from monai_physio.warp_flow_lb import WarpFlowLB

DIAMETER, DENSITY, SPEED = 0.01, 1060.0, 0.1
#: Boxes in diameters from the sphere's center: half width, and ends along the stream.
BOXES = ((2.0, -2.0, 15.0), (1.25, -1.25, 8.0), (0.8, -0.8, 3.0), (0.65, -0.65, 1.5))
#: Lattice cells per diameter outside of the boxes; every box doubles them.
BASE_CELLS = 5
UPSTREAM, DOWNSTREAM = 10.0, 20.0


def start(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a pressure in Pa and a velocity in m/s at points about the sphere.

    It is the flow without viscosity, so that the start makes little sound, with a weak
    eddy behind the sphere that ends the symmetry.
    """
    distance = np.maximum(np.linalg.norm(points, axis=1), DIAMETER / 2)[:, None]
    ratio = (DIAMETER / 2 / distance) ** 3
    along = np.array([0.0, 0.0, 1.0])
    velocity = (1 + ratio / 2) * along - 1.5 * ratio * points[:, 2:] * points / (
        distance**2
    )
    pressure = DENSITY * SPEED**2 / 2 * (1 - np.sum(velocity**2, axis=1))
    place = points / DIAMETER - 1.5 * along
    eddy = 0.2 * np.exp(-np.sum(place**2, axis=1) / 2)
    velocity[:, 0] += eddy * place[:, 2]
    velocity[:, 2] -= eddy * place[:, 0]
    return pressure, velocity * SPEED


def build(
    reynolds: float, levels: int, width: float, sound_speed: float
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Return the solver in motion, the sphere's center and its wall triangles."""
    center = np.array([0.13, 0.07, UPSTREAM + 0.03]) * DIAMETER / BASE_CELLS
    center[2] = UPSTREAM * DIAMETER + 0.0003
    length, radius = (UPSTREAM + DOWNSTREAM) * DIAMETER, width * DIAMETER / 2
    tube = (
        pv.Cylinder(
            center=(0, 0, length / 2),
            direction=(0, 0, 1),
            radius=radius,
            height=length,
            resolution=256,
        )
        .triangulate()
        .clean()
        .compute_normals(auto_orient_normals=True, point_normals=False)
    )
    points, faces = np.asarray(tube.points, dtype=float), np.asarray(tube.regular_faces)
    z = points[faces].mean(axis=1)[:, 2]
    regions = np.zeros(len(faces), dtype=int)
    regions[np.abs(z) < 1e-6], regions[np.abs(z - length) < 1e-6] = 1, 2
    local, sphere_faces = sphere(DIAMETER, 5)
    wall = np.arange(len(faces), len(faces) + len(sphere_faces))
    speed = np.zeros((len(faces) + len(sphere_faces), 3))
    speed[: len(faces), 2] = np.where(regions == 0, SPEED, 0.0)
    faces = np.vstack([faces, sphere_faces[:, ::-1] + len(points)])

    # An outlet that lets sound pass: the resistance of the fluid to a plane wave,
    # against a constant pressure that balances it at the full flow.
    flow = SPEED * np.pi * radius**2
    resistance = DENSITY * sound_speed / (np.pi * radius**2)
    outlet = Windkessel(resistance, 1e12, 1.0, 0.0)
    solver = WarpFlowRefinedLB(
        np.vstack([points, local + center]),
        faces,
        np.append(regions, np.zeros(len(sphere_faces), dtype=int)),
        inlet_region=1,
        outlets={2: outlet},
        dt=0.1 * DIAMETER / SPEED,
        spacing=DIAMETER / BASE_CELLS,
        density=DENSITY,
        viscosity=DENSITY * SPEED * DIAMETER / reynolds,
        sound_speed=sound_speed,
        smagorinsky=0.1,
        blunt_fraction=1e-6,
    )
    outlet.pressure = -resistance * flow
    for half, low, high in BOXES[:levels]:
        reach = np.array([[-half, -half, low], [half, half, high]]) * DIAMETER
        solver.refine([(center + reach[0], center + reach[1])], 0.0)
    solver.set_wall_velocity(speed)
    wp.copy(solver.wall_start, solver.wall_velocity)
    for lattice in solver.lattices():
        pressure, velocity = start(lattice.node_points - center)
        WarpFlowLB.reset(
            lattice, 3 * pressure / lattice.pressure_unit, velocity / lattice.speed_unit
        )
    solver.mass = solver._total_mass()
    solver._previous_inflow = flow
    return solver, center, wall


def shedding(side: np.ndarray, interval: float) -> tuple[float, float]:
    """Return the main frequency of a signal and the amplitude at it.

    The peak of the spectrum is interpolated, since a record holds only some periods.
    """
    signal = (side - side.mean()) * np.hanning(len(side))
    spectrum = np.abs(np.fft.rfft(signal, 16 * len(side)))
    peak = int(spectrum[1:].argmax()) + 1
    frequency = np.fft.rfftfreq(16 * len(side), interval)[peak]
    return float(frequency), float(spectrum[peak] * 2 / np.hanning(len(side)).sum())


def main() -> None:
    """Run one Reynolds number and write its coefficients."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reynolds", type=float)
    parser.add_argument("--cells", type=int, default=40, help="per diameter: 10 to 80")
    parser.add_argument("--time", type=float, help="in diameters over speed")
    parser.add_argument("--width", type=float, default=10.0, help="of the tube")
    parser.add_argument("--sound", type=float, default=2.0, help="speed in m/s")
    arguments = parser.parse_args()
    levels = int(np.log2(arguments.cells / BASE_CELLS))
    duration = arguments.time or (60.0 if arguments.reynolds < 250 else 250.0)
    name = f"{arguments.reynolds:g}_{arguments.cells}"
    name += f"_w{arguments.width:g}" if arguments.width != 10.0 else ""
    name += f"_c{arguments.sound:g}" if arguments.sound != 2.0 else ""
    solver, center, wall = build(
        arguments.reynolds, levels, arguments.width, arguments.sound
    )
    links = solver.force_links(wall)
    behind = np.linspace(0.5, 2.5, 201)
    axis = RefinedSampler(
        solver.lattices(), center + np.outer(behind * DIAMETER, [0.0, 0.0, 1.0])
    )
    # The stream that reaches the sphere, five diameters before it.
    across = np.stack(np.meshgrid(*[np.linspace(-1.5, 1.5, 7)] * 2), axis=-1)
    before = np.append(across.reshape(-1, 2), np.full((49, 1), -5.0), axis=1)
    ahead = RefinedSampler(solver.lattices(), center + before * DIAMETER)
    flow, steps = solver._previous_inflow, round(duration / 0.1)
    force, residual, mach = np.zeros((steps, 3)), 0.0, 0.0
    tic = time.perf_counter()
    for index in range(steps):
        solver.launch(flow)
        step = solver.sync()
        if not np.isfinite(step["residual"]) or step["mach"] > 0.3:
            raise RuntimeError(f"Diverged after {index / 10} diameters")
        force[index] = solver.force(links)
        residual, mach = max(residual, step["residual"]), max(mach, step["mach"])
        if index % 200 == 199:
            print(f"{name}: {(index + 1) / 10:g} of {duration:g}", flush=True)
    seconds = time.perf_counter() - tic
    # Relative to the stream that arrives, which is up to 0.5% faster than meant.
    stream = ahead.velocity().mean(axis=0) / SPEED
    dynamic = DENSITY * (SPEED * stream[2]) ** 2 / 2
    coefficient = force / (dynamic * np.pi * DIAMETER**2 / 4)
    velocity = np.full(len(behind), np.nan)
    velocity[axis.valid] = axis.velocity()[:, 2]
    back = np.flatnonzero(velocity < 0)
    end = int(back.max()) if len(back) else 0
    part = velocity[end] / (velocity[end] - velocity[end + 1]) if end else 0.0
    # The last 60% of an unsteady flow, some ten periods or more.
    late = coefficient[int(0.4 * steps) :] if duration > 100 else coefficient[-50:]
    side = late[:, :2] - late[:, :2].mean(axis=0)
    main_axis = np.linalg.eigh(side.T @ side)[1][:, 1]
    frequency, amplitude = shedding(late[:, :2] @ main_axis, 0.1)
    halves = np.array_split(late[:, 2], 2)
    result = {
        "nodes": [int(getattr(x, "computed", x.n)) for x in solver.lattices()],
        "seconds": seconds,
        "drag": float(late[:, 2].mean()),
        "drag_of_halves": [float(half.mean()) for half in halves],
        "drag_half_range": float(np.ptp(late[:, 2]) / 2),
        "side": float(np.linalg.norm(late[:, :2].mean(axis=0))),
        "side_amplitude": amplitude,
        "strouhal": frequency / float(stream[2]),
        "stream": stream.tolist(),
        "wake_length": float(behind[end] + part * 0.01 - 0.5),
        "residual": residual,
        "mach": mach,
        "gpu": wp.get_device().name,
    }
    text = json.dumps(result, indent=2)
    (OUTPUT / f"sphere_{name}.json").write_text(text, encoding="utf-8")
    np.savez(OUTPUT / f"sphere_{name}.npz", coefficient=coefficient, velocity=velocity)
    print(text)


if __name__ == "__main__":
    main()
