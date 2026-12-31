"""Prototype: a rigid device inside a running :class:`WarpFlowLB`.

The solver is not modified. With ``margin=0`` every lattice node lies inside the
vessel, so a link crosses the vessel surface exactly where ``lattice_neighbor`` is
-1. A device only turns lattice nodes solid and cuts links whose
``lattice_neighbor`` is a node, so the vessel's links are never touched.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pyvista as pv
import warp as wp

from monai_physio.warp_flow_lb import (
    BACK,
    DIRECTION,
    WEIGHT,
    WarpFlowLB,
    equilibrium,
    inside_surface,
    reduce_state,
)


# Kernels nest their conditions: Warp may evaluate both sides of an ``and``.
@wp.kernel
def begin(
    counter: wp.array(dtype=wp.int32),
    inflow: wp.array(dtype=wp.float64),
    start: wp.float64,
    end: wp.float64,
) -> None:
    """Reset the lattice step counter and set the inflow ramp of one launch."""
    counter[0] = 0
    inflow[0] = start
    inflow[1] = end


@wp.kernel
def place(
    local: wp.array(dtype=wp.vec3),
    center: wp.vec3,
    scale: float,
    points: wp.array(dtype=wp.vec3),
) -> None:
    """Scale and translate the device's surface points."""
    index = wp.tid()
    points[index] = center + scale * local[index]


@wp.func
def in_box(point: wp.vec3, lower: wp.vec3, upper: wp.vec3) -> bool:
    """Return whether a point lies in an axis-aligned box."""
    return (
        point[0] >= lower[0]
        and point[1] >= lower[1]
        and point[2] >= lower[2]
        and point[0] <= upper[0]
        and point[1] <= upper[1]
        and point[2] <= upper[2]
    )


@wp.kernel
def classify(
    order: wp.array(dtype=wp.int32),
    mesh: wp.uint64,
    active: int,
    lower: wp.vec3,
    upper: wp.vec3,
    nodes: wp.array(dtype=wp.vec3i),
    origin: wp.vec3,
    spacing: float,
    fluid: wp.array(dtype=wp.int32),
    lattice_neighbor: wp.array2d(dtype=wp.int32),
    rho: wp.array(dtype=wp.float32),
    velocity: wp.array(dtype=wp.vec3),
    populations: wp.array2d(dtype=wp.float32),
    next_fluid: wp.array(dtype=wp.int32),
) -> None:
    """Mark the nodes in the device solid and refill those it uncovers.

    An uncovered node with no fluid neighbor stays solid until a later update.
    """
    node = order[wp.tid()]
    position = nodes[node]
    point = origin + spacing * wp.vec3(
        float(position[0]), float(position[1]), float(position[2])
    )
    now = wp.int32(1)
    if active != 0:  # noqa: SIM102
        if in_box(point, lower, upper):  # noqa: SIM102
            if inside_surface(mesh, point):
                now = wp.int32(0)
    if now == 1 and fluid[node] == 0:
        count = wp.float32(0.0)
        density = wp.float32(0.0)
        momentum = wp.vec3(0.0)
        for i in range(1, 19):
            upstream = lattice_neighbor[i, node]
            if upstream >= 0:  # noqa: SIM102
                if fluid[upstream] != 0:
                    count += 1.0
                    density += rho[upstream]
                    momentum += velocity[upstream]
        if count > 0.0:
            density = density / count
            momentum = momentum / count
            rho[node] = density
            velocity[node] = momentum
            for i in range(19):
                populations[i, node] = equilibrium(
                    WEIGHT[i], density, momentum, DIRECTION[i]
                )
        else:
            now = wp.int32(0)
    next_fluid[node] = now


@wp.kernel
def relink(
    order: wp.array(dtype=wp.int32),
    mesh: wp.uint64,
    lower: wp.vec3,
    upper: wp.vec3,
    nodes: wp.array(dtype=wp.vec3i),
    origin: wp.vec3,
    spacing: float,
    fluid: wp.array(dtype=wp.int32),
    lattice_neighbor: wp.array2d(dtype=wp.int32),
    base_interpolated: wp.array(dtype=wp.int32),
    wall_face: int,
    halfway: int,
    neighbor: wp.array2d(dtype=wp.int32),
    fraction: wp.array2d(dtype=wp.float32),
    face: wp.array2d(dtype=wp.int32),
    interpolated: wp.array(dtype=wp.int32),
    device_node: wp.array(dtype=wp.int32),
    rho: wp.array(dtype=wp.float32),
    velocity: wp.array(dtype=wp.vec3),
) -> None:
    """Link the nodes near the device to their fluid neighbors or the device.

    Device links borrow the resting vessel triangle ``wall_face``, so that
    ``stream_collide`` treats them as a rigid wall.
    """
    node = order[wp.tid()]
    position = nodes[node]
    point = origin + spacing * wp.vec3(
        float(position[0]), float(position[1]), float(position[2])
    )
    if not in_box(point, lower, upper):
        return
    device_node[node] = 0
    if fluid[node] == 0:
        rho[node] = 0.0
        velocity[node] = wp.vec3(0.0)
        return
    cut = wp.int32(0)
    for i in range(1, 19):
        upstream = lattice_neighbor[i, node]
        if upstream < 0:
            continue
        if fluid[upstream] != 0:
            neighbor[i, node] = upstream
            continue
        cut = wp.int32(1)
        neighbor[i, node] = -1
        face[i, node] = wall_face
        step = -spacing * DIRECTION[i]
        length = wp.length(step)
        ray = wp.mesh_query_ray(mesh, point, step / length, length)
        if ray.result and halfway == 0:
            fraction[i, node] = wp.clamp(ray.t / length, 1.0e-3, 1.0)
        else:
            fraction[i, node] = 0.5
    device_node[node] = cut
    interpolated[node] = base_interpolated[node]
    if cut != 0:
        interpolated[node] = 1 - halfway


@wp.kernel
def device_force(
    device_node: wp.array(dtype=wp.int32),
    lattice_neighbor: wp.array2d(dtype=wp.int32),
    neighbor: wp.array2d(dtype=wp.int32),
    fraction: wp.array2d(dtype=wp.float32),
    source: wp.array2d(dtype=wp.float32),
    total: wp.array(dtype=wp.vec3d),
) -> None:
    """Sum the momentum that the device links exchange in one lattice step."""
    node = wp.tid()
    if device_node[node] == 0:
        return
    force = wp.vec3(0.0)
    for i in range(1, 19):
        if neighbor[i, node] >= 0 or lattice_neighbor[i, node] < 0:
            continue
        back = BACK[i]
        outgoing = source[back, node]
        q = fraction[i, node]
        returned = outgoing
        if q < 0.5:
            further = neighbor[back, node]
            if further >= 0:
                returned = 2.0 * q * outgoing + (1.0 - 2.0 * q) * source[back, further]
        else:
            returned = (
                outgoing / (2.0 * q) + (2.0 * q - 1.0) / (2.0 * q) * source[i, node]
            )
        force += (outgoing + returned) * DIRECTION[back]
    wp.atomic_add(total, 0, wp.vec3d(force))


def sphere(diameter: float, subdivisions: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Return points about the origin and outward faces of a sphere."""
    surface = pv.Icosphere(radius=diameter / 2, nsub=subdivisions)
    return np.asarray(surface.points, np.float64), np.asarray(surface.regular_faces)


class DevicePrototype:
    """Steps a solver without readback and holds one rigid device in it."""

    #: Largest motion of a surface point per launch, in lattice spacings.
    MOTION = 0.5

    def __init__(
        self,
        solver: WarpFlowLB,
        points: np.ndarray,
        faces: np.ndarray,
        *,
        halfway: bool = False,
    ) -> None:
        """Hold *solver* (``margin=0``) and a device given about its center."""
        if solver.margin != 0:
            raise ValueError("The device needs a lattice without a margin")
        self.solver = solver
        self.halfway = int(halfway)
        self.radius = float(np.linalg.norm(points, axis=1).max())
        self.local = wp.array(points, dtype=wp.vec3)
        self.mesh = wp.Mesh(
            points=wp.array(points, dtype=wp.vec3),
            indices=wp.array(np.asarray(faces, np.int32).ravel(), dtype=wp.int32),
        )
        self.base_interpolated = wp.clone(solver.interpolated)
        wp.copy(solver.next_fluid_flag, solver.fluid_flag)
        # An update visits only the lattice layers near the device, along the
        # longest axis: here are the nodes sorted by layer.
        self.axis = int(np.argmax(np.ptp(solver.nodes, axis=0)))
        layers = solver.nodes[:, self.axis]
        order = np.argsort(layers, kind="stable")
        self.layers = layers[order]
        self.order = wp.array(order, dtype=wp.int32)
        self.device_node = wp.zeros(solver.n, dtype=wp.int32)
        self.wall_face = int(np.flatnonzero(solver.face_slot.numpy() < 0)[0])
        self.force_total = wp.zeros(1, dtype=wp.vec3d)
        self.center = np.zeros(3)
        self.scale = 0.0
        self.target: Optional[np.ndarray] = None
        self.box: Optional[tuple[np.ndarray, np.ndarray]] = None
        self.settle = 0
        self.changed = False
        self.launches = 0
        self.uploaded = False
        self.rcr = solver.rcr.numpy()
        if solver.graph is None:
            solver.graph = solver._capture()

    # ---- Stepping without readback -----------------------------------------

    def hold(self, held: bool) -> None:
        """Freeze or free the outlet capacitors, to hold a phase of the beat."""
        values = self.rcr.copy()
        if held:
            values[:, 1], values[:, 2] = 0.0, 1.0
        self.solver.rcr.assign(values)

    def launch(self, inlet_flow: float) -> None:
        """Queue one ``dt`` of flow after moving the device toward its target."""
        solver = self.solver
        self.update()
        if not self.uploaded:
            solver.capacitor.assign(
                np.array([solver.outlets[r].pressure for r in sorted(solver.outlets)])
            )
            solver.flux_sum.zero_()
            self.uploaded = True
        unit = solver.lattice_dt / solver.spacing**3
        wp.launch(
            begin,
            dim=1,
            inputs=[
                solver.counter,
                solver.inflow,
                wp.float64(solver._previous_inflow * unit),
                wp.float64(inlet_flow * unit),
            ],
        )
        solver._previous_inflow = float(inlet_flow)
        wp.capture_launch(solver.graph)
        self.launches += 1

    def sync(self) -> dict[str, Any]:
        """Wait for the queued launches; return and write back their results.

        Call it before ``state`` of the solver, which reads what it writes back.
        """
        if self.launches == 0:
            raise RuntimeError("Nothing was launched since the last sync")
        solver = self.solver
        solver.totals.zero_()
        solver.peak.zero_()
        wp.launch(
            reduce_state,
            dim=solver.n,
            inputs=[
                solver.fluid_flag,
                solver.populations[0],
                solver.u,
                solver.totals,
                solver.peak,
            ],
        )
        crossed = solver.flux_sum.numpy()
        capacitor = solver.capacitor.numpy()
        outlet_pressure = solver.outlet_pressure.numpy()
        mass = float(solver.totals.numpy()[0])
        # A moving device adds and removes nodes, so only a still one is balanced.
        residual = float("nan")
        if not self.changed:
            size = max(float(np.abs(crossed).sum()), 1e-6 * solver.n)
            residual = abs(mass - solver.mass + float(crossed.sum())) / size
        solver.mass = mass
        flow = crossed * solver.flux_to_flow / (solver.substeps * self.launches)
        regions = sorted(solver.outlets)
        for index, region in enumerate(regions):
            solver.outlets[region].pressure = float(capacitor[index])
        self.launches, self.uploaded, self.changed = 0, False, False
        return {
            "flows_m3_s": dict(zip(solver.ports, flow.tolist())),
            "pressures_pa": dict(zip(regions, outlet_pressure.tolist())),
            "residual": residual,
            "mach": float(solver.peak.numpy()[0]) * np.sqrt(3),
            "mass": mass,
        }

    def restore(self, state: dict[str, Any]) -> None:
        """Reset the flow to a state of the solver, dropping queued results."""
        self.solver.restore(state)
        self.launches, self.uploaded, self.changed = 0, False, False

    # ---- The device --------------------------------------------------------

    def set_target(self, center: Optional[np.ndarray]) -> None:
        """Ask for a device center in m, or None to remove the device.

        Keep the device clear of the ports, whose flow counts the nodes it covers,
        and narrower than the lumen. Neither is checked here.
        """
        self.target = None if center is None else np.asarray(center, dtype=np.float64)

    @property
    def placed(self) -> bool:
        """Whether the device has reached its target."""
        if self.target is None:
            return self.scale == 0.0
        return self.scale == 1.0 and bool(np.allclose(self.center, self.target))

    def update(self) -> bool:
        """Move the device one bounded step; return whether links changed."""
        if self.placed:
            if self.settle == 0:
                return False
            # Nodes that had no fluid neighbor when uncovered get another chance.
            self.settle -= 1
            if self.settle == 0 and self.target is None:
                # A node trapped behind the device may have refilled out of reach.
                self.clear()
                return True
        else:
            self._advance_pose()
            self.settle = 2
        self._apply()
        return True

    def _advance_pose(self) -> None:
        """Move and grow or shrink the device by at most :attr:`MOTION`."""
        allowed = self.MOTION * self.solver.spacing
        growth = allowed / self.radius
        if self.target is None:
            self.scale = max(0.0, self.scale - growth)
        elif self.scale == 0.0:
            self.center = self.target.copy()
            self.scale = min(1.0, growth)
        elif not np.allclose(self.center, self.target):
            offset = self.target - self.center
            distance = float(np.linalg.norm(offset))
            self.center = self.center + offset * min(1.0, allowed / distance)
        else:
            self.scale = min(1.0, self.scale + growth)

    def _apply(self) -> None:
        """Classify, refill and relink the lattice at the device's pose."""
        solver = self.solver
        active = int(self.scale > 0.0)
        if active:
            wp.launch(
                place,
                dim=len(self.local),
                inputs=[
                    self.local,
                    wp.vec3(*self.center),
                    float(self.scale),
                    self.mesh.points,
                ],
            )
            self.mesh.refit()
        extent = self.scale * self.radius + 1e-6
        lower, upper = self.center - extent, self.center + extent
        origin = wp.vec3(*solver.origin)
        before = self.box or (lower, upper)
        self.box = (lower, upper)
        pad = 2.0 * solver.spacing
        first = np.minimum(lower, before[0]) - pad
        last = np.maximum(upper, before[1]) + pad
        ends = (np.array([first, last]) - solver.origin) / solver.spacing
        start, stop = np.searchsorted(self.layers, ends[:, self.axis])
        if start == stop:
            return
        order = self.order[int(start) : int(stop)]
        wp.launch(
            classify,
            dim=len(order),
            inputs=[
                order,
                self.mesh.id,
                active,
                wp.vec3(*lower),
                wp.vec3(*upper),
                solver.node_index,
                origin,
                solver.spacing,
                solver.fluid_flag,
                solver.lattice_neighbor,
                solver.rho,
                solver.u,
                solver.populations[0],
                solver.next_fluid_flag,
            ],
        )
        # The CUDA graph holds the flag buffer: copy, do not swap.
        wp.copy(solver.fluid_flag, solver.next_fluid_flag)
        wp.launch(
            relink,
            dim=len(order),
            inputs=[
                order,
                self.mesh.id,
                wp.vec3(*first),
                wp.vec3(*last),
                solver.node_index,
                origin,
                solver.spacing,
                solver.fluid_flag,
                solver.lattice_neighbor,
                self.base_interpolated,
                self.wall_face,
                self.halfway,
                solver.neighbor,
                solver.fraction,
                solver.face,
                solver.interpolated,
                self.device_node,
                solver.rho,
                solver.u,
            ],
        )
        self.changed = True

    def force(self) -> np.ndarray:
        """Return the fluid force on the device in N, at the current state.

        With a relaxation time near 1/2 the non-equilibrium populations change sign
        every lattice step, which adds an alternating part to the momentum
        exchange. The mean of the last two lattice steps, one in each population
        buffer, cancels it.
        """
        solver = self.solver
        self.force_total.zero_()
        for populations in solver.populations:
            wp.launch(
                device_force,
                dim=solver.n,
                inputs=[
                    self.device_node,
                    solver.lattice_neighbor,
                    solver.neighbor,
                    solver.fraction,
                    populations,
                    self.force_total,
                ],
            )
        unit = solver.pressure_unit * solver.spacing**2 / 2
        return np.asarray(self.force_total.numpy()[0]) * unit

    def clear(self) -> None:
        """Remove the device at once and restore the vessel's own links."""
        solver = self.solver
        solver.fluid_flag.fill_(1)
        solver.next_fluid_flag.fill_(1)
        wp.copy(solver.neighbor, solver.lattice_neighbor)
        wp.copy(solver.interpolated, self.base_interpolated)
        self.device_node.zero_()
        self.scale, self.target, self.box, self.settle = 0.0, None, None, 0
        self.changed = True
