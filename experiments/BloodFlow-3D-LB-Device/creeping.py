"""Check the momentum-exchange force against creeping flow past a sphere in a tube.

The wall factor K = F / (3 pi mu d U) of a fixed sphere on the axis, with U the
undisturbed centerline speed, follows Haberman and Sayre (1958). The denominator
was checked against a paper that quotes it (arXiv:2607.02625), and the factor
against a separate solution of the Stokes equations: 4.995 at a ratio of 0.5.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyvista as pv
from device import DevicePrototype, sphere

from monai_physio.process_flow_boundaries import Windkessel
from monai_physio.warp_flow_lb import WarpFlowLB

RADIUS, LENGTH, VISCOSITY, DIAMETER = 0.002, 0.024, 0.04, 0.002


def wall_factor(ratio: float) -> float:
    """Return Haberman and Sayre's factor for a sphere-to-tube diameter ratio."""
    return (1 - 2 / 3 * ratio**2 - 0.20217 * ratio**5) / (
        1 - 2.1050 * ratio + 2.0865 * ratio**3 - 1.7068 * ratio**5 + 0.72603 * ratio**6
    )


def run(cells: int) -> float:
    """Return the simulated wall factor with *cells* nodes per diameter."""
    surface = (
        pv.Cylinder((0, 0, LENGTH / 2), (0, 0, 1), RADIUS, LENGTH, resolution=128)
        .triangulate()
        .clean()
        .compute_normals(auto_orient_normals=True, point_normals=False)
    )
    points, faces = np.asarray(surface.points, float), surface.regular_faces
    z = points[faces].mean(axis=1)[:, 2]
    regions = np.where(np.abs(z) < 1e-6, 1, np.where(np.abs(z - LENGTH) < 1e-6, 2, 0))
    mean_speed = 0.0005
    spacing = DIAMETER / cells
    solver = WarpFlowLB(
        points,
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(1e9, 0.0, 1.0, 0.0)},
        dt=0.01,
        spacing=spacing,
        viscosity=VISCOSITY,
        # Fixes the relaxation time, so that refining converges.
        sound_speed=0.6 * cells / 10,
        smagorinsky=0.0,
    )
    local, sphere_faces = sphere(DIAMETER, 4)
    device = DevicePrototype(solver, local, sphere_faces)
    device.set_target(np.array([0.0, 0.0, LENGTH / 2]))
    inflow, outflow = mean_speed * np.pi * RADIUS**2, 0.0
    for _ in range(3000):
        if abs(outflow / inflow - 1) < 1e-3:
            break
        for _ in range(10):
            device.launch(inflow)
        outflow = abs(device.sync()["flows_m3_s"][2])
    else:
        raise RuntimeError(f"Not steady: {outflow / inflow:.3f} of the inflow leaves")
    force = device.force()[2]
    solver.close()
    return float(force / (3 * np.pi * VISCOSITY * DIAMETER * 2 * mean_speed))


if __name__ == "__main__":
    result = {"haberman_sayre": wall_factor(DIAMETER / RADIUS / 2)}
    for cells in (10, 16, 20):
        result[f"{cells}_cells"] = run(cells)
    text = json.dumps(result, indent=2)
    (Path(__file__).resolve().parent / "output/creeping.json").write_text(text)
    print(text)
