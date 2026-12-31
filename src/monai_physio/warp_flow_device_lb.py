"""A rigid device inside a running lattice-Boltzmann (LB) blood flow.

:class:`WarpFlowDeviceLB` puts a closed surface, such as a sphere, into the flow
of a :class:`monai_physio.WarpFlowLB` with a rigid wall and moves it between
time steps, without rebuilding the lattice and without reading fields back from
the GPU. Lattice nodes inside the device turn solid, nodes that it uncovers are
refilled from their fluid neighbors, and lattice links that cross its surface
become wall links with interpolated bounce-back, as on the vessel wall. Around
a device at rest the flow is therefore that of a lattice built with the device's
surface as part of the vessel wall.

The solver is not modified. Without a margin every lattice node lies inside the
vessel, so the vessel cuts exactly the links whose ``lattice_neighbor`` is -1. A
device cuts only links whose ``lattice_neighbor`` is a node, so it never touches
those of the vessel or its ports.
"""

from __future__ import annotations

from typing import Any, ClassVar, Optional

import numpy as np
import warp as wp

from .monai_physio_base import MONAIPhysioBase
from .warp_flow_lb import (
    DIRECTION,
    WEIGHT,
    WarpFlowLB,
    equilibrium,
    inside_surface,
)

# The kernels nest their conditions where one guards the next: Warp may evaluate
# both sides of an ``and``.


@wp.kernel
def place_device(
    local: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    center: wp.vec3,
    scale: float,
    points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
) -> None:
    """Scale the device's points about its center and move them there."""
    index = wp.tid()
    points[index] = center + scale * local[index]


@wp.func
def in_box(point: wp.vec3, lower: wp.vec3, upper: wp.vec3) -> bool:
    """Whether *point* lies in an axis-aligned box."""
    for axis in range(3):
        if point[axis] < lower[axis] or point[axis] > upper[axis]:
            return False
    return True


@wp.kernel
def cover_nodes(
    mesh: wp.uint64,
    present: int,
    lower: wp.vec3,
    upper: wp.vec3,
    order: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    nodes: wp.array(dtype=wp.vec3i),  # type: ignore[valid-type]
    origin: wp.vec3,
    spacing: float,
    fluid: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    lattice_neighbor: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
    rho: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    velocity: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    populations: wp.array2d(dtype=wp.float32),  # type: ignore[valid-type]
    next_fluid: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    mass_change: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
) -> None:
    """Turn the nodes in the device solid and refill those that it uncovers.

    An uncovered node takes the equilibrium of the mean density and velocity of
    its fluid neighbors. One without any stays solid until a later update.
    """
    node = order[wp.tid()]
    position = nodes[node]
    point = origin + spacing * wp.vec3(
        float(position[0]), float(position[1]), float(position[2])
    )
    now = wp.int32(1)
    if present != 0:  # noqa: SIM102
        if in_box(point, lower, upper):  # type: ignore[arg-type]  # noqa: SIM102
            if inside_surface(mesh, point):  # type: ignore[arg-type]
                now = wp.int32(0)
    mass = wp.float64(0.0)
    if now == 0 and fluid[node] != 0:
        for i in range(19):
            mass -= wp.float64(populations[i, node])
        wp.atomic_add(mass_change, 0, mass)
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
                    WEIGHT[i],
                    density,
                    momentum,
                    DIRECTION[i],
                )
                mass += wp.float64(populations[i, node])
            wp.atomic_add(mass_change, 0, mass)
        else:
            now = wp.int32(0)
    next_fluid[node] = now


@wp.kernel
def link_device(
    mesh: wp.uint64,
    lower: wp.vec3,
    upper: wp.vec3,
    order: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    nodes: wp.array(dtype=wp.vec3i),  # type: ignore[valid-type]
    origin: wp.vec3,
    spacing: float,
    fluid: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    lattice_neighbor: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
    vessel_interpolated: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    wall_face: int,
    neighbor: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
    fraction: wp.array2d(dtype=wp.float32),  # type: ignore[valid-type]
    face: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
    interpolated: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    beside: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    rho: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    velocity: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
) -> None:
    """Link the nodes near the device to their fluid neighbors or to the device.

    A device link is given a triangle of the vessel wall, which is at rest, so that
    :func:`stream_collide` treats it as a link to a wall. ``beside`` marks the
    nodes with device links.
    """
    node = order[wp.tid()]
    position = nodes[node]
    point = origin + spacing * wp.vec3(
        float(position[0]), float(position[1]), float(position[2])
    )
    if not in_box(point, lower, upper):  # type: ignore[arg-type]
        return
    beside[node] = 0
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
        ray = wp.mesh_query_ray(mesh, point, step / length, length)  # type: ignore[arg-type]
        # Rounding, or a node that is solid because it waits to be refilled, can
        # leave a link without a crossing.
        fraction[i, node] = 0.5
        if ray.result:  # type: ignore[attr-defined]
            fraction[i, node] = wp.clamp(ray.t / length, 1.0e-3, 1.0)  # type: ignore[attr-defined]
    beside[node] = cut
    interpolated[node] = wp.max(cut, vessel_interpolated[node])


class WarpFlowDeviceLB(MONAIPhysioBase):
    """Move one rigid device through the flow of a :class:`WarpFlowLB`.

    :meth:`set_target` says where the device should be, and each :meth:`launch`
    brings it closer before it queues a time step of flow: a point of its surface
    moves by at most :attr:`MOTION` lattice spacings per time step, so that the
    nodes it uncovers have fluid beside them. A device appears by growing at its
    target and disappears by shrinking; a target farther away than the device's
    diameter makes it shrink, and grow again there. On a shorter way it takes a
    smaller size before it moves. It takes a larger one only after it has been at a
    target of that size, and then also while it moves, at half the speed of each.

    The device's wall is at rest also while it moves: a hand that drags it does so
    in the time of the display, not of the blood. Positions, lengths and forces
    are SI, in the frame of the solver's surface.

    Keep the device narrower than the vessel, inside it and clear of its ports,
    whose flow counts the nodes that the device covers. None is checked here; see
    :meth:`monai_physio.aorta.AortaProcessFlowLiveLB.placement_problem`.
    """

    #: Largest motion of a surface point per time step, in lattice spacings.
    MOTION: ClassVar[float] = 0.5
    #: Updates after the last motion, for uncovered nodes that had no fluid beside
    #: them.
    SETTLING_UPDATES: ClassVar[int] = 2

    def __init__(
        self, solver: WarpFlowLB, points: np.ndarray, faces: np.ndarray
    ) -> None:
        """Prepare a device; the flow does not change until it has a target.

        Args:
            solver: Flow with a rigid wall (no ``margin``).
            points: Vertices of the device's closed surface in m, about its center.
            faces: Outward oriented triangles of the surface.

        Raises:
            ValueError: If *solver* has a margin, or if the surface encloses no
                positive volume.
        """
        super().__init__(class_name=self.__class__.__name__)
        if solver.margin != 0:
            raise ValueError("The solver must have no margin")
        points = np.asarray(points, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int32)
        corners = points[faces]
        volume = np.sum(corners[:, 0] * np.cross(corners[:, 1], corners[:, 2])) / 6
        if not volume > 0:
            raise ValueError("The device's surface must be closed and face outward")
        self.solver = solver
        self.points, self.faces = points, faces
        #: Largest distance of a surface point from the center in m, at scale one.
        self.radius = float(np.linalg.norm(points, axis=1).max())
        #: Current center in m, and size relative to the given surface (0: absent).
        self.center = np.zeros(3)
        self.scale = 0.0
        self._target: Optional[np.ndarray] = None
        self._target_scale = 1.0
        # Whether the device has been at a target of the target's size.
        self._may_grow = False
        self._relocating = False
        self._settling = 0
        self._box: Optional[tuple[np.ndarray, np.ndarray]] = None

        self._local = wp.array(points, dtype=wp.vec3)
        self._mesh = wp.Mesh(
            points=wp.array(points, dtype=wp.vec3),
            indices=wp.array(faces.ravel(), dtype=wp.int32),
        )
        self._vessel_interpolated = wp.clone(solver.interpolated)
        self._wall_face = int(np.flatnonzero(solver.face_slot.numpy() < 0)[0])
        self._beside = wp.zeros(solver.n, dtype=wp.int32)
        self._mass_change = wp.zeros(1, dtype=wp.float64)
        self._changed = False
        # An update visits only the lattice layers near the device, across the
        # lattice's longest axis: these are the nodes sorted by layer.
        self._axis = int(np.argmax(np.ptp(solver.nodes, axis=0)))
        layers = solver.nodes[:, self._axis]
        order = np.argsort(layers, kind="stable").astype(np.int32)
        self._layers = layers[order]
        self._order = wp.array(order, dtype=wp.int32)

    # ─────────────────────────── The device ────────────────────────────────

    def set_target(self, center: Optional[np.ndarray], scale: float = 1.0) -> None:
        """Ask for a device position, or for its removal.

        Args:
            center: Center in m, or None to remove the device.
            scale: Size relative to the surface given at construction.

        Raises:
            ValueError: If *scale* is not positive.
        """
        if not scale > 0:
            raise ValueError(f"scale must be > 0, got {scale}")
        self._target = None if center is None else np.array(center, dtype=np.float64)
        if scale != self._target_scale:
            self._may_grow = False
        self._target_scale = float(scale)

    @property
    def placed(self) -> bool:
        """Whether the device is where, and as large as, it was asked to be."""
        if self._target is None:
            return self.scale == 0.0
        return self.scale == self._target_scale and np.array_equal(
            self.center, self._target
        )

    def remove(self) -> None:
        """Remove the device at once and restore the vessel's own links.

        For a flow that is reset (:meth:`restore`); :meth:`set_target` with None
        removes the device from a running flow gradually.
        """
        solver = self.solver
        solver.fluid_flag.fill_(1)
        solver.next_fluid_flag.fill_(1)
        wp.copy(solver.neighbor, solver.lattice_neighbor)
        wp.copy(solver.interpolated, self._vessel_interpolated)
        self._beside.zero_()
        self._target, self._box = None, None
        self.scale, self._settling, self._relocating = 0.0, 0, False

    def force(self) -> np.ndarray:
        """Return the force of the blood on the device in N, now.

        See :meth:`WarpFlowLB.wall_force`.
        """
        return self.solver.link_force(self._beside, self.solver.lattice_neighbor)

    # ─────────────────────────── Stepping ──────────────────────────────────

    def launch(self, inlet_flow: float) -> None:
        """Move the device toward its target and queue a time step of flow.

        See :meth:`WarpFlowLB.launch`.
        """
        self._update()
        self.solver.launch(inlet_flow)

    def sync(self) -> dict[str, Any]:
        """Return the results of the queued time steps; see :meth:`WarpFlowLB.sync`.

        The residual counts the mass of the nodes that the device covered and
        uncovered.
        """
        if self._changed:
            self.solver.mass += float(self._mass_change.numpy()[0])
            self._mass_change.zero_()
            self._changed = False
        return self.solver.sync()

    def restore(self, state: dict[str, Any]) -> None:
        """Remove the device and reset the flow to a state without it.

        Args:
            state: A :meth:`WarpFlowLB.state` taken while no device was in the flow.
        """
        self.remove()
        self._mass_change.zero_()
        self._changed = False
        self.solver.restore(state)

    def _update(self) -> None:
        """Move the device by one bounded step and update the lattice near it."""
        if self.placed:
            if self._settling == 0:
                return
            self._settling -= 1
        else:
            self._advance()
            self._settling = self.SETTLING_UPDATES
        self._update_lattice()
        if self._settling == 0 and self.scale == 0.0:
            # Nodes that a wide device trapped may have been refilled after it had
            # shrunk out of reach of their links.
            self.remove()

    def _advance(self) -> None:
        """Move, grow or shrink the device by at most :attr:`MOTION` spacings."""
        allowed = self.MOTION * self.solver.spacing
        growth = allowed / self.radius
        if self._target is None:
            self.scale = max(0.0, self.scale - growth)
            return
        if self.scale == 0.0:
            self.center, self._relocating = self._target.copy(), False
        offset = self._target - self.center
        distance = float(np.linalg.norm(offset))
        if distance == 0:
            self._may_grow = True
        if distance > 2 * self.radius * self._target_scale or self._relocating:
            self._relocating = True
            self.scale = max(0.0, self.scale - growth)
            return
        if self.scale > self._target_scale:
            self.scale = max(self._target_scale, self.scale - growth)
            return
        if self.scale < self._target_scale and self._may_grow:
            share = 0.5 if distance > 0 else 1.0
            self.scale = min(self._target_scale, self.scale + share * growth)
            allowed *= share
        if distance > allowed:
            self.center = self.center + offset * (allowed / distance)
        else:
            self.center = self._target.copy()
            self._may_grow = True

    def _update_lattice(self) -> None:
        """Cover, refill and relink the lattice for the device's position."""
        solver = self.solver
        if self.scale > 0:
            wp.launch(
                place_device,
                dim=len(self._local),
                inputs=[
                    self._local,
                    wp.vec3(*self.center),
                    self.scale,
                    self._mesh.points,
                ],
            )
            self._mesh.refit()
        # The box of the device, of its last position, and of the nodes beside it.
        extent = self.scale * self.radius + 1e-6
        lower, upper = self.center - extent, self.center + extent
        before = self._box or (lower, upper)
        self._box = (lower, upper)
        first = np.minimum(lower, before[0]) - 2 * solver.spacing
        last = np.maximum(upper, before[1]) + 2 * solver.spacing
        layers = (np.array([first, last]) - solver.origin)[:, self._axis]
        start, stop = np.searchsorted(self._layers, layers / solver.spacing)
        if start == stop:
            return
        order = self._order[int(start) : int(stop)]
        lattice = [order, solver.node_index, wp.vec3(*solver.origin), solver.spacing]
        wp.launch(
            cover_nodes,
            dim=len(order),
            inputs=[
                self._mesh.id,
                int(self.scale > 0),
                wp.vec3(*lower),
                wp.vec3(*upper),
                *lattice,
                solver.fluid_flag,
                solver.lattice_neighbor,
                solver.rho,
                solver.u,
                solver.populations[0],
                solver.next_fluid_flag,
                self._mass_change,
            ],
        )
        # The CUDA graph holds the flag buffer: copy, do not swap.
        wp.copy(solver.fluid_flag, solver.next_fluid_flag)
        wp.launch(
            link_device,
            dim=len(order),
            inputs=[
                self._mesh.id,
                wp.vec3(*first),
                wp.vec3(*last),
                *lattice,
                solver.fluid_flag,
                solver.lattice_neighbor,
                self._vessel_interpolated,
                self._wall_face,
                solver.neighbor,
                solver.fraction,
                solver.face,
                solver.interpolated,
                self._beside,
                solver.rho,
                solver.u,
            ],
        )
        self._changed = True
