"""Prototype: finer lattices in boxes of a :class:`WarpFlowLB`.

Every coarse cell in a box holds eight fine cells, and the fine lattice takes two steps
for one of the coarse. The coupling follows Rohde et al. (2006): the coarse populations
beside a box fill two layers of fine ghost cells, which stream for two fine steps
without colliding, and what then has left the box returns to the coarse lattice as the
mean of eight cells. Populations are not rescaled, so mass and momentum are passed on as
they are. Where the vessel wall crosses the side of a box, cells of one lattice lack
their counterpart in the other; the mass that this loses is measured in every coarse
step and returned at the same interface. There the coupling is of first order only: do
not read the wall shear within three coarse cells of the side of a box.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any, Optional

import numpy as np
import warp as wp
from scipy.ndimage import binary_dilation, label
from scipy.spatial import cKDTree

from monai_physio.monai_physio_base import MONAIPhysioBase
from monai_physio.warp_flow_lb import (
    BACK,
    DIRECTION,
    VELOCITIES,
    WEIGHT,
    WarpFlowLB,
    classify_nodes,
    connect_nodes,
    outlet_sums,
    reduce_state,
    stream_collide,
    update_boundaries,
)

Box = tuple[np.ndarray, np.ndarray]
EVERY_NEIGHBOR = np.ones((3, 3, 3), dtype=bool)
#: The opposite of every lattice direction.
BACK_OF = np.array(
    [int(np.flatnonzero((VELOCITIES == -v).all(axis=1))[0]) for v in VELOCITIES]
)


# Kernels nest their conditions: Warp may evaluate both sides of an ``and``.
@wp.kernel
def average_children(
    covered: wp.array(dtype=wp.int32),
    children: wp.array2d(dtype=wp.int32),
    fine: wp.array2d(dtype=wp.float32),
    coarse: wp.array2d(dtype=wp.float32),
) -> None:
    """Give coarse nodes the mean populations of the fine nodes in their cell."""
    index = wp.tid()
    total = wp.vector(dtype=wp.float32, length=19)
    count = wp.float32(0.0)
    for k in range(8):
        child = children[k, index]
        if child >= 0:
            count += 1.0
            for i in range(19):
                total[i] = total[i] + fine[i, child]
    if count > 0.0:
        for i in range(19):
            coarse[i, covered[index]] = total[i] / count


@wp.kernel
def average_fields(
    covered: wp.array(dtype=wp.int32),
    children: wp.array2d(dtype=wp.int32),
    fine_rho: wp.array(dtype=wp.float32),
    fine_velocity: wp.array(dtype=wp.vec3),
    rho: wp.array(dtype=wp.float32),
    velocity: wp.array(dtype=wp.vec3),
) -> None:
    """Give coarse nodes the mean density and velocity of the fine nodes in them."""
    index = wp.tid()
    density = wp.float32(0.0)
    momentum = wp.vec3(0.0)
    count = wp.float32(0.0)
    for k in range(8):
        child = children[k, index]
        if child >= 0:
            count += 1.0
            density += fine_rho[child]
            momentum += fine_velocity[child]
    if count > 0.0:
        rho[covered[index]] = density / count
        velocity[covered[index]] = momentum / count


@wp.kernel
def explode(
    node: wp.array(dtype=wp.int32),
    parent: wp.array(dtype=wp.int32),
    offset: wp.array(dtype=wp.vec3),
    shift: wp.array2d(dtype=wp.float32),
    neighbor: wp.array2d(dtype=wp.int32),
    usable: wp.array(dtype=wp.int32),
    coarse: wp.array2d(dtype=wp.float32),
    fine: wp.array2d(dtype=wp.float32),
) -> None:
    """Fill fine nodes from the coarse lattice, linearly about their parent node.

    ``offset`` is the position of the fine node from its parent in coarse spacings.
    ``shift`` moves the place from which a population is taken along its direction:
    after a collision the populations hold half of the change of their own time step,
    which is twice as long on the coarse lattice. One that enters the box in the first
    fine step holds a quarter of a coarse step too much, one that enters in the second a
    quarter too little. Beside a wall, where a neighbor of the parent is missing, the
    slope is too rough for that: the shift is left out, or the flow can diverge.
    """
    index = wp.tid()
    p = parent[index]
    place = offset[index]
    f = wp.vector(dtype=wp.float32, length=19)
    for i in range(19):
        f[i] = coarse[i, p]
    for axis in range(3):
        below = neighbor[1 + 2 * axis, p]
        above = neighbor[2 + 2 * axis, p]
        has_below = wp.int32(0)
        has_above = wp.int32(0)
        if below >= 0:
            has_below = usable[below]
        if above >= 0:
            has_above = usable[above]
        if has_below + has_above == 0:
            continue
        low = p
        high = p
        if has_below == 1:
            low = below
        if has_above == 1:
            high = above
        share = place[axis] / float(has_below + has_above)
        unit = 0.5 * float(has_below * has_above)
        for i in range(19):
            part = share + unit * shift[i, index] * DIRECTION[i][axis]
            f[i] = f[i] + part * (coarse[i, high] - coarse[i, low])
    for i in range(19):
        fine[i, node[index]] = f[i]


@wp.kernel
def stream_ghosts(
    first: int,
    neighbor: wp.array2d(dtype=wp.int32),
    last: int,
    face: wp.array2d(dtype=wp.int32),
    wall_velocity: wp.array(dtype=wp.vec3),
    source: wp.array2d(dtype=wp.float32),
    target: wp.array2d(dtype=wp.float32),
) -> None:
    """Stream the ghost nodes, from *first* to before *last*, without a collision."""
    node = first + wp.tid()
    for i in range(19):
        upstream = neighbor[i, node]
        if upstream < 0:
            speed = wp.dot(DIRECTION[i], wall_velocity[face[i, node]])
            target[i, node] = source[BACK[i], node] + 6.0 * WEIGHT[i] * speed
        elif upstream < last:
            target[i, node] = source[i, upstream]
        else:
            target[i, node] = source[i, node]


@wp.kernel
def count_fine(
    node: wp.array(dtype=wp.int32),
    ghost: wp.array(dtype=wp.int32),
    direction: wp.array(dtype=wp.int32),
    group: wp.array(dtype=wp.int32),
    fine: wp.array2d(dtype=wp.float32),
    lost: wp.array(dtype=wp.float64),
) -> None:
    """Subtract the mass that a fine step takes into the box, in coarse units."""
    index = wp.tid()
    i = direction[index]
    gain = fine[i, ghost[index]] - fine[BACK[i], node[index]]
    wp.atomic_sub(lost, group[index], wp.float64(0.125) * wp.float64(gain))


@wp.kernel
def coalesce(
    node: wp.array(dtype=wp.int32),
    covered: wp.array(dtype=wp.int32),
    direction: wp.array(dtype=wp.int32),
    group: wp.array(dtype=wp.int32),
    children: wp.array2d(dtype=wp.int32),
    fine: wp.array2d(dtype=wp.float32),
    coarse: wp.array2d(dtype=wp.float32),
    lost: wp.array(dtype=wp.float64),
) -> None:
    """Give a coarse link what has left the box along it, and count its mass."""
    index = wp.tid()
    i = direction[index]
    total = wp.float32(0.0)
    count = wp.float32(0.0)
    for k in range(8):
        child = children[k, index]
        if child >= 0:
            count += 1.0
            total += fine[i, child]
    outgoing = coarse[BACK[i], node[index]]
    returned = outgoing
    if count > 0.0:
        returned = total / count
    coarse[i, covered[index]] = returned
    wp.atomic_add(lost, group[index], wp.float64(outgoing) - wp.float64(returned))


@wp.kernel
def return_lost(
    beside: wp.array(dtype=wp.int32),
    group: wp.array(dtype=wp.int32),
    share: wp.array(dtype=wp.float32),
    lost: wp.array(dtype=wp.float64),
    coarse: wp.array2d(dtype=wp.float32),
) -> None:
    """Spread the lost mass over the coarse nodes outside its interface.

    It is added as fluid at rest: along the links alone it would push the flow with the
    lattice speed.
    """
    node = beside[wp.tid()]
    g = group[wp.tid()]
    part = share[g] * wp.float32(lost[g])
    for i in range(19):
        coarse[i, node] = coarse[i, node] + WEIGHT[i] * part


@wp.kernel
def record_lost(
    lost: wp.array(dtype=wp.float64), total: wp.array(dtype=wp.float64)
) -> None:
    """Add the returned mass, with its sign, to *total* and start a new count."""
    index = wp.tid()
    total[index] = total[index] + lost[index]
    lost[index] = wp.float64(0.0)


def integers(values: np.ndarray) -> wp.array:
    """Return an array of integers on the GPU."""
    return wp.array(np.ascontiguousarray(values, dtype=np.int32), dtype=wp.int32)


class LatticeLevel(WarpFlowLB):
    """A lattice of half the spacing in some cells of another one, its parent.

    Its nodes are ordered: first those that the level computes, then the two layers of
    ghost nodes around them, then a rim that only keeps the ghosts from taking the end
    of the lattice for a wall.
    """

    def __init__(
        self,
        parent: WarpFlowLB,
        boxes: Sequence[Box],
        smagorinsky: float,
        within: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        """Build the level; see :meth:`WarpFlowRefinedLB.refine`."""
        MONAIPhysioBase.__init__(self, class_name=self.__class__.__name__)
        started = time.perf_counter()
        self.parent = parent
        #: The next finer level in this one, if any.
        self.inner: Optional[LatticeLevel] = None
        self.density, self.viscosity = parent.density, parent.viscosity
        self.dt, self.outlets, self.margin = parent.dt, parent.outlets, 0.0
        self.spacing, self.substeps = parent.spacing / 2, parent.substeps * 2
        self.lattice_dt = self.dt / self.substeps
        self.sound_speed, self.speed_unit = parent.sound_speed, parent.speed_unit
        self.pressure_unit = parent.pressure_unit
        self.reference_pressure = parent.reference_pressure
        self.tau = 0.5 + 2 * (parent.tau - 0.5)
        self.smagorinsky, self.wall_trt = float(smagorinsky), 1
        self.surface_points = parent.surface_points
        self.surface_faces = parent.surface_faces
        self.mesh, self.face_slot = parent.mesh, parent.face_slot
        self.velocities, self.weights = parent.velocities, parent.weights

        # The parent's nodes by grid cell, and the cells to refine.
        cells = parent.nodes.max(axis=0) + 2
        grid = np.full(cells, -1)
        grid[tuple(parent.nodes.T)] = np.arange(parent.n)
        refined = np.zeros(cells, dtype=bool)
        for lower, upper in boxes:
            low = np.ceil((np.asarray(lower) - parent.origin) / parent.spacing - 1e-6)
            high = np.floor((np.asarray(upper) - parent.origin) / parent.spacing + 1e-6)
            low = np.clip(low, 0, cells).astype(int)
            high = np.clip(high + 1, 0, cells).astype(int)
            refined[tuple(slice(a, b) for a, b in zip(low, high, strict=True))] = True
        if within is not None:
            chosen = np.argwhere(refined)
            points = parent.origin + chosen * parent.spacing
            refined[tuple(chosen.T)] = within(points)
        if not refined[tuple(parent.nodes.T)].any():
            raise ValueError("The boxes contain no lattice node")
        near = binary_dilation(refined, EVERY_NEIGHBOR)
        active = parent.fluid_nodes()
        if not active[near[tuple(parent.nodes.T)]].all():
            raise ValueError("The boxes reach nodes that the parent does not compute")

        # The fine grid of the refined cells, three layers wider.
        pad = 3
        filled = np.argwhere(refined)
        low, high = filled.min(axis=0), filled.max(axis=0) + 1
        self.origin = (
            parent.origin + low * parent.spacing - (0.25 + 0.5 * pad) * parent.spacing
        )
        shape = 2 * (high - low) + 2 * pad
        region = np.zeros(shape, dtype=np.int8)
        cell = tuple(
            np.clip((np.arange(n) - pad) // 2 + a, 0, m - 1)
            for n, a, m in zip(shape, low, cells, strict=True)
        )
        # 1: computed, 2: ghost, 3: rim.
        region[near[np.ix_(*cell)]] = 2
        region[refined[np.ix_(*cell)]] = 1
        region[(region == 0) & binary_dilation(region > 0, EVERY_NEIGHBOR)] = 3
        kind = wp.zeros(int(np.prod(shape)), dtype=wp.int32)
        wp.launch(
            classify_nodes,
            dim=len(kind),
            inputs=[
                self.mesh.id,
                self.mesh.id,
                0.0,
                wp.vec3(*self.origin),
                self.spacing,
                wp.vec3i(*[int(n) for n in shape]),
                kind,
            ],
        )
        region[kind.numpy().reshape(shape) != 1] = 0
        del kind
        nodes = np.argwhere(region > 0)
        kinds = region[tuple(nodes.T)]
        order = np.argsort(kinds, kind="stable")
        self.nodes, self.kinds = nodes[order].astype(np.int32), kinds[order]
        self.n = len(self.nodes)
        self.computed = int((self.kinds == 1).sum())
        self.ghosts = int((self.kinds == 2).sum())
        self.node_points = self.origin + self.nodes * self.spacing
        dense = np.full(shape, -1, dtype=np.int32)
        dense[tuple(self.nodes.T)] = np.arange(self.n, dtype=np.int32)
        self.node_index = wp.array(self.nodes, dtype=wp.vec3i)
        self.lattice_neighbor = wp.empty((19, self.n), dtype=wp.int32)
        wp.launch(
            connect_nodes,
            dim=(19, self.n),
            inputs=[
                self.node_index,
                wp.array(dense, dtype=wp.int32),
                wp.array(VELOCITIES, dtype=wp.vec3i),
                self.lattice_neighbor,
            ],
        )
        self.neighbor = wp.clone(self.lattice_neighbor)
        self.fraction = wp.zeros((19, self.n), dtype=wp.float32)
        self.face = wp.zeros((19, self.n), dtype=wp.int32)
        self.interpolated = wp.zeros(self.n, dtype=wp.int32)
        # Every node counts as fluid while the links are made.
        self.fluid_flag = wp.ones(self.n, dtype=wp.int32)
        self._link(integers(np.arange(self.n)))
        self.fluid_flag.assign((self.kinds == 1).astype(np.int32))
        neighbor = self.neighbor.numpy()
        cut = (neighbor < 0) & (self.kinds < 3)
        if (self.face_slot.numpy()[self.face.numpy()[cut]] >= 0).any():
            raise ValueError("A box reaches a port")
        self.relaxation = wp.full(self.n, self.tau, dtype=wp.float32)
        self.inlet_profile = wp.zeros(1, dtype=wp.vec3)
        self.rho = wp.zeros(self.n, dtype=wp.float32)
        self.u = wp.zeros(self.n, dtype=wp.vec3)
        self.populations = [wp.zeros((19, self.n), dtype=wp.float32) for _ in range(2)]
        self.totals = wp.zeros(1, dtype=wp.float64)
        self.peak = wp.zeros(1, dtype=wp.float32)

        self._couple(grid, refined, dense, neighbor, active)
        self.log_info(
            "%d nodes (%d ghosts) at %.4g mm, tau %.5f, Smagorinsky %.3g, "
            "%d interfaces, setup %.1f s",
            self.computed,
            self.ghosts,
            self.spacing * 1e3,
            self.tau,
            self.smagorinsky,
            len(self.lost),
            time.perf_counter() - started,
        )

    def fluid_nodes(self) -> np.ndarray:
        """Return whether each node lies in the fluid; see :class:`WarpFlowLB`.

        The nodes in the boxes of the next finer level do: they hold its means after a
        :meth:`WarpFlowRefinedLB.sync`.
        """
        fluid = super().fluid_nodes()
        if self.inner is not None:
            fluid[self.inner.covered.numpy()] = True
        return fluid

    def _children(self, dense: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """Return the eight fine nodes in the cells about *positions*, -1 if none."""
        found = np.full((8, len(positions)), -1, dtype=np.int32)
        for k, corner in enumerate(np.ndindex(2, 2, 2)):
            place = positions + (np.array(corner) - 0.5) * self.spacing
            index = np.rint((place - self.origin) / self.spacing).astype(int)
            inside = np.all((index >= 0) & (index < dense.shape), axis=1)
            found[k, inside] = dense[tuple(index[inside].T)]
        return found

    def _couple(
        self,
        grid: np.ndarray,
        refined: np.ndarray,
        dense: np.ndarray,
        neighbor: np.ndarray,
        active: np.ndarray,
    ) -> None:
        """List the nodes and the links through which the two lattices act."""
        parent = self.parent
        links = parent.neighbor.numpy()
        inside = refined[tuple(parent.nodes.T)]
        # Links on which a node that the parent computes pulls from a covered node.
        pulls = (links >= 0) & (active & ~inside) & inside[links]
        direction, node = np.nonzero(pulls)
        covered = links[direction, node]
        shell = np.zeros(refined.shape, dtype=bool)
        for part in (node, covered):
            shell[tuple(parent.nodes[part].T)] = True
        groups, count = label(shell, EVERY_NEIGHBOR)
        group_of = groups[tuple(parent.nodes.T)] - 1

        self.link_parent = integers(node)
        self.link_covered = integers(covered)
        self.link_way = integers(direction)
        self.link_group = integers(group_of[node])
        children = self._children(dense, parent.node_points[node])
        self.links_without_child = int((children < 0).all(axis=0).sum())
        self.link_children = wp.array(children, dtype=wp.int32, ndim=2)
        interface = np.unique(node)
        self.outside, self.outside_group = (
            integers(interface),
            integers(group_of[interface]),
        )
        self.share = wp.array(
            1.0 / np.bincount(group_of[interface], minlength=count), dtype=wp.float32
        )
        self.lost = wp.zeros(count, dtype=wp.float64)
        self.returned = wp.zeros(count, dtype=wp.float64)

        # Five nodes in a row across the interface: three outside, two covered.
        axial = np.flatnonzero((direction >= 1) & (direction <= 6))
        a, b, way = node[axial], covered[axial], direction[axial]
        outer = links[BACK_OF[way], a]
        rows = np.array([links[BACK_OF[way], outer], outer, a, b, links[way, b]])
        rows[0, outer < 0] = -1
        rows, axial = rows[:, (rows >= 0).all(axis=0)], axial[(rows >= 0).all(axis=0)]
        self.row_nodes = integers(rows.ravel())
        self.row_group = group_of[node[axial]]

        # Covered nodes: those beside the interface in every step, all for the output.
        for name, chosen in (
            ("beside", np.unique(covered)),
            ("covered", np.flatnonzero(inside)),
        ):
            own = self._children(dense, parent.node_points[chosen])
            own[own >= self.computed] = -1
            setattr(self, name, integers(chosen))
            setattr(self, f"{name}_children", wp.array(own, dtype=wp.int32, ndim=2))

        usable = active & ~inside
        usable[np.unique(covered)] = True
        self.usable = integers(usable)
        ghosts = np.arange(self.computed, self.computed + self.ghosts)
        self.ghost_node = integers(ghosts)
        self.ghost_parent, self.ghost_offset, orphans = self._parents(
            grid, ghosts, interface
        )
        self.orphans = orphans
        self.ghost_shift = wp.array(
            self._shift(neighbor, ghosts), dtype=wp.float32, ndim=2
        )
        # Every computed node, to fill a new level from the running flow.
        self.start_parent, self.start_offset, _ = self._parents(
            grid, np.arange(self.computed), np.flatnonzero(active)
        )

        fine_way, fine_node = np.nonzero(neighbor[:, : self.computed] >= self.computed)
        fine_ghost = neighbor[fine_way, fine_node]
        assert fine_ghost.max() < self.computed + self.ghosts
        self.fine_node, self.fine_way = integers(fine_node), integers(fine_way)
        self.fine_ghost = integers(fine_ghost)
        ghost_group = group_of[self.ghost_parent.numpy()]
        self.fine_group = integers(ghost_group[fine_ghost - self.computed])

    def _shift(self, neighbor: np.ndarray, ghosts: np.ndarray) -> np.ndarray:
        """Return how far :func:`explode` moves each population of the ghosts."""

        def computed(nodes: np.ndarray) -> np.ndarray:
            return np.asarray((nodes >= 0) & (nodes < self.computed))

        way = BACK_OF[:, None]
        ahead = neighbor[way, ghosts]
        first = computed(ahead)
        second = ~first & (ahead >= 0) & computed(neighbor[way, ahead])
        shift = np.where(second, 0.25, np.where(first.any(axis=0), -0.25, 0.25))
        # At the edges of a box a coarse cell sends more in one step than in the other.
        # Without the mean of its children, this would create momentum.
        enters = first | second
        parents = self.ghost_parent.numpy()
        for own, used in zip(shift, enters, strict=True):
            count = np.bincount(parents[used], minlength=self.parent.n)
            total = np.bincount(parents[used], own[used], self.parent.n)
            own[used] -= (total / np.maximum(count, 1))[parents[used]]
        return np.asarray(shift, dtype=np.float32)

    def _parents(
        self, grid: np.ndarray, nodes: np.ndarray, candidates: np.ndarray
    ) -> tuple[wp.array, wp.array, int]:
        """Return the parent of fine nodes, their offset from it, and the orphans.

        A fine node whose coarse cell has its center outside the vessel takes the
        nearest of *candidates* instead.
        """
        parent = self.parent
        points = self.node_points[nodes]
        cell = np.rint((points - parent.origin) / parent.spacing).astype(int)
        inside = np.all((cell >= 0) & (cell < grid.shape), axis=1)
        found = np.full(len(nodes), -1)
        found[inside] = grid[tuple(cell[inside].T)]
        allowed = np.zeros(parent.n, dtype=bool)
        allowed[candidates] = True
        orphan = (found < 0) | ~allowed[found]
        if orphan.any():
            tree = cKDTree(parent.node_points[candidates])
            found[orphan] = candidates[tree.query(points[orphan])[1]]
        offset = (points - parent.node_points[found]) / parent.spacing
        return (
            integers(found),
            wp.array(np.clip(offset, -0.75, 0.75), dtype=wp.vec3),
            int(orphan.sum()),
        )

    def pressure_steps(self) -> np.ndarray:
        """Return two errors of the mean pressure at each interface in Pa.

        The first is the step from one side to the other that remains after the mean
        gradient of both, without the coarse layer beside the box; how far that layer is
        off is the second. They need a :meth:`WarpFlowRefinedLB.sync`.
        """
        outermost, outer, near, first, second = (
            self.parent.rho[self.row_nodes].numpy().reshape(5, -1)
        )
        errors = (
            first - outer - (outer - outermost) - (second - first),
            near - (outer + first) / 2,
        )
        count = np.maximum(np.bincount(self.row_group, minlength=len(self.lost)), 1)
        means = [np.bincount(self.row_group, e, len(self.lost)) / count for e in errors]
        return np.array(means) / 3 * self.pressure_unit

    def fill(self, coarse: wp.array) -> None:
        """Start the level from the populations of its parent."""
        for nodes, parents, offsets in (
            (integers(np.arange(self.computed)), self.start_parent, self.start_offset),
            (self.ghost_node, self.ghost_parent, self.ghost_offset),
        ):
            wp.launch(
                explode,
                dim=len(nodes),
                inputs=[
                    nodes,
                    parents,
                    offsets,
                    wp.zeros((19, len(nodes)), dtype=wp.float32),
                    self.parent.neighbor,
                    wp.ones(self.parent.n, dtype=wp.int32),
                    coarse,
                    self.populations[0],
                ],
            )


class WarpFlowRefinedLB(WarpFlowLB):
    """A :class:`WarpFlowLB` with finer lattices in boxes that :meth:`refine` adds."""

    #: Whether the mass lost at the interfaces is returned; False only for tests.
    returns_mass = True

    def __init__(self, *arguments: Any, **options: Any) -> None:
        """Build the lattice of the whole vessel; see :class:`WarpFlowLB`."""
        self.levels: list[LatticeLevel] = []
        super().__init__(*arguments, **options)

    def refine(
        self,
        boxes: Sequence[Box],
        smagorinsky: Optional[float] = None,
        within: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> LatticeLevel:
        """Halve the spacing of the finest lattice in some boxes.

        Args:
            boxes: Lower and upper corner of each box in m. Boxes may overlap.
            smagorinsky: Constant of the new level; that of the solver if omitted.
            within: Returns which points (m) in the boxes to refine; all if omitted.
        """
        parent: Any = self.levels[-1] if self.levels else self
        constant = self.smagorinsky if smagorinsky is None else smagorinsky
        level = LatticeLevel(parent, boxes, constant, within)
        level.fill(parent.populations[0])
        flags = parent.fluid_flag.numpy()
        flags[level.covered.numpy()] = 0
        parent.fluid_flag.assign(flags)
        parent.next_fluid_flag = wp.clone(parent.fluid_flag)
        if self.levels:
            self.levels[-1].inner = level
        self.levels.append(level)
        self.graph = None
        self.mass = self._total_mass()
        return level

    def lattices(self) -> list[WarpFlowLB]:
        """Return all lattices, the coarsest first."""
        return [self, *self.levels]

    def fluid_nodes(self) -> np.ndarray:
        """Return whether each node of the whole vessel lies in the fluid."""
        fluid = super().fluid_nodes()
        if self.levels:
            fluid[self.levels[0].covered.numpy()] = True
        return fluid

    # ─────────────────────────── Stepping ──────────────────────────────────

    def _collide(self, lattice: WarpFlowLB, source: wp.array, target: wp.array) -> None:
        wp.launch(
            stream_collide,
            dim=getattr(lattice, "computed", lattice.n),
            inputs=[
                source,
                target,
                lattice.fluid_flag,
                lattice.neighbor,
                lattice.fraction,
                lattice.interpolated,
                lattice.face,
                lattice.face_slot,
                self.slot_kind,
                self.wall_start,
                self.wall_velocity,
                self.counter,
                self.substeps,
                lattice.inlet_profile,
                self.inlet_flow,
                self.outlet_rho,
                lattice.relaxation,
                lattice.smagorinsky,
                lattice.wall_trt,
                lattice.rho,
                lattice.u,
            ],
        )

    def _advance_level(self, depth: int, coarse: wp.array) -> None:
        """Take the two steps of a level and give its parent what leaves the boxes."""
        level = self.levels[depth]
        first, second = level.populations
        # What the last step lost, so that a part of it enters the box as well.
        if self.returns_mass:
            wp.launch(
                return_lost,
                dim=len(level.outside),
                inputs=[
                    level.outside,
                    level.outside_group,
                    level.share,
                    level.lost,
                    coarse,
                ],
            )
        wp.launch(record_lost, dim=len(level.lost), inputs=[level.lost, level.returned])
        wp.launch(
            average_children,
            dim=len(level.beside),
            inputs=[level.beside, level.beside_children, first, coarse],
        )
        wp.launch(
            explode,
            dim=level.ghosts,
            inputs=[
                level.ghost_node,
                level.ghost_parent,
                level.ghost_offset,
                level.ghost_shift,
                level.parent.neighbor,
                level.usable,
                coarse,
                first,
            ],
        )
        for source, target in ((first, second), (second, first)):
            if depth + 1 < len(self.levels):
                self._advance_level(depth + 1, source)
            wp.launch(
                count_fine,
                dim=len(level.fine_node),
                inputs=[
                    level.fine_node,
                    level.fine_ghost,
                    level.fine_way,
                    level.fine_group,
                    source,
                    level.lost,
                ],
            )
            self._collide(level, source, target)
            wp.launch(
                stream_ghosts,
                dim=level.ghosts,
                inputs=[
                    level.computed,
                    level.neighbor,
                    level.computed + level.ghosts,
                    level.face,
                    self.wall_velocity,
                    source,
                    target,
                ],
            )
        wp.launch(
            coalesce,
            dim=len(level.link_parent),
            inputs=[
                level.link_parent,
                level.link_covered,
                level.link_way,
                level.link_group,
                level.link_children,
                first,
                coarse,
                level.lost,
            ],
        )

    def _capture(self) -> Any:
        """Capture the lattice steps of one :meth:`step` as a CUDA graph."""
        with wp.ScopedCapture() as capture:
            for index in range(self.substeps):
                source = self.populations[index % 2]
                if self.levels:
                    self._advance_level(0, source)
                wp.launch(
                    outlet_sums,
                    dim=len(self.link_node),
                    inputs=[
                        source,
                        self.u,
                        self.link_node,
                        self.link_direction,
                        self.link_slot,
                        self.velocities,
                        self.weights,
                        self.opposite,
                        self.known,
                    ],
                )
                wp.launch(
                    update_boundaries,
                    dim=1,
                    inputs=[
                        self.counter,
                        self.substeps,
                        self.inflow,
                        self.inlet_flow,
                        self.known,
                        self.rho_gain,
                        self.flux_sum,
                        self.rcr,
                        self.capacitor,
                        self.outlet_pressure,
                        self.outlet_rho,
                        wp.float64(self.flux_to_flow),
                        wp.float64(self.reference_pressure),
                        wp.float64(self.pressure_unit),
                    ],
                )
                self._collide(self, source, self.populations[1 - index % 2])
        return capture.graph

    def _measure(self, lattice: WarpFlowLB) -> tuple[float, float]:
        """Return the mass on a lattice, in its units, and its largest speed."""
        lattice.totals.zero_()
        lattice.peak.zero_()
        wp.launch(
            reduce_state,
            dim=lattice.n,
            inputs=[
                lattice.fluid_flag,
                lattice.populations[0],
                lattice.u,
                lattice.totals,
                lattice.peak,
            ],
        )
        return float(lattice.totals.numpy()[0]), float(lattice.peak.numpy()[0])

    def _total_mass(self) -> float:
        """Return the mass on all lattices in units of the coarsest."""
        return self._waiting_mass() + sum(
            self._measure(lattice)[0] / 8**depth
            for depth, lattice in enumerate(self.lattices())
        )

    def _waiting_mass(self) -> float:
        """Return the mass that the next step returns at the interfaces."""
        if not self.returns_mass:
            return 0.0
        return sum(
            float(level.lost.numpy().sum()) / 8**depth
            for depth, level in enumerate(self.levels)
        )

    def sync(self) -> dict[str, Any]:
        """Wait for the queued launches; see :meth:`WarpFlowLB.sync`.

        The balance and the largest speed are those of all lattices.
        ``"returned_m3_s"`` holds for each level an array with the net flow in m^3/s
        that every interface gave back since the last call (gains and losses cancel),
        and ``"balance_m3"`` the volume that the port flows and the moving wall do not
        explain.
        """
        crossed = self.flux_sum.numpy()
        before, launches = self.mass, self._launches
        step = super().sync()
        measured = [self._measure(lattice) for lattice in self.lattices()]
        self.mass = self._waiting_mass() + sum(
            mass / 8**depth for depth, (mass, _) in enumerate(measured)
        )
        balance = self.mass - before + float(crossed.sum()) - self._wall_mass
        size = max(float(np.abs(crossed).sum()), 1e-6 * self.n)
        step["residual"] = abs(balance) / size
        step["balance_m3"] = balance * self.spacing**3
        step["mach"] = max(peak for _, peak in measured) * np.sqrt(3)
        step["returned_m3_s"] = []
        for depth, level in enumerate(self.levels):
            net = level.returned.numpy() * self.flux_to_flow / 8**depth
            step["returned_m3_s"].append(net / (self.substeps * launches))
            level.returned.zero_()
        for level in reversed(self.levels):
            wp.launch(
                average_fields,
                dim=len(level.covered),
                inputs=[
                    level.covered,
                    level.covered_children,
                    level.rho,
                    level.u,
                    level.parent.rho,
                    level.parent.u,
                ],
            )
        return step

    def reset(self, rho: np.ndarray, velocity: np.ndarray) -> None:
        """Set all lattices to equilibrium at the density and velocity of the coarsest."""
        super().reset(rho, velocity)
        for level in self.levels:
            level.fill(level.parent.populations[0])
            level.lost.zero_()
            level.returned.zero_()
        if self.levels:
            self.mass = self._total_mass()

    def state(self) -> dict[str, Any]:
        """Return a copy of the flow state; see :meth:`WarpFlowLB.state`."""
        state = super().state()
        state["levels"] = [
            [
                wp.clone(x)
                for x in (level.populations[0], level.rho, level.u, level.lost)
            ]
            for level in self.levels
        ]
        return state

    def restore(self, state: dict[str, Any]) -> None:
        """Reset the flow to a :meth:`state` with the same levels."""
        super().restore(state)
        for level, kept in zip(self.levels, state["levels"], strict=True):
            for own, value in zip(
                (level.populations[0], level.rho, level.u, level.lost),
                kept,
                strict=True,
            ):
                wp.copy(own, value)
            level.returned.zero_()

    # ─────────────────────────── Results ───────────────────────────────────

    def force_links(self, faces: np.ndarray) -> list[tuple[wp.array, wp.array]]:
        """Return the links that some wall triangles cut on every lattice."""
        return [lattice.wall_links(faces) for lattice in self.lattices()]

    def wall_force(self, faces: np.ndarray) -> np.ndarray:
        """Return the force in N on some wall triangles; see :class:`WarpFlowLB`."""
        return self.force(self.force_links(faces))

    def force(self, links: list[tuple[wp.array, wp.array]]) -> np.ndarray:
        """Return the force in N on the triangles of :meth:`force_links`."""
        return np.sum(
            [
                lattice.link_force(*own)
                for lattice, own in zip(self.lattices(), links, strict=True)
            ],
            axis=0,
        )
