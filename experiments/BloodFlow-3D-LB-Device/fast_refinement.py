"""The finer lattices of :mod:`refinement` with fewer and leaner kernels.

The flow is that of :class:`refinement.WarpFlowRefinedLB` to rounding, for a vessel whose
wall rests and a lattice without a margin. Three things make it faster:

* Nodes without a wall link, nodes beside the wall and nodes beside a port have their own
  kernels. The first two take all addresses and weights from lists made beforehand, and
  the first needs them only once for each run of nodes that follow each other.
* The lattices act on each other through three kernels instead of seven, with one thread
  for each population that crosses. What a ghost node would hold after each of the two
  fine steps, and what a coarse node gets back, is traced to the populations it comes
  from, so no ghost node has to stream.
* The mass that an interface loses is a fixed weighted sum of populations. Away from the
  vessel wall the weights cancel, so that only few terms are left.

The design follows the multi-resolution solver of XLB (https://github.com/Autodesk/XLB,
Apache 2.0) described by Mahmoud, Salehipour and Meneghin, "Optimized GPU implementation
of grid refinement in lattice Boltzmann method", IPDPS 2024: fused kernels that read the
coarse lattice directly, and separate ones for simple cells. No code is taken from it.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import warp as wp
from refinement import BACK_OF, LatticeLevel, WarpFlowRefinedLB, integers
from sampling import RefinedSampler

from monai_physio.warp_flow_lb import (
    BACK,
    DIRECTION,
    INLET,
    OUTLET,
    VELOCITIES,
    WEIGHT,
    WarpFlowLB,
    equilibrium,
    outlet_sums,
)

wp.set_module_options({"max_unroll": 19, "enable_backward": False})

Populations = wp.types.vector(19, wp.float32)
Stress = wp.types.vector(6, wp.float32)
#: 1 / (tau_odd - 1/2) is (tau - 1/2) / MAGIC; see ``MAGIC`` of the solver.
MAGIC = wp.constant(0.01)
#: Terms of a sum that one thread adds up before it writes to the total.
CHUNK = wp.constant(16)


# ─────────────────────────────── Flow ──────────────────────────────────────


@wp.func
def density_of(f: Populations) -> wp.float32:
    """Return the density deviation of some populations."""
    density = wp.float32(0.0)
    for i in range(19):
        density += f[i]
    return density


@wp.func
def momentum_of(f: Populations) -> wp.vec3:
    """Return the momentum of some populations."""
    momentum = wp.vec3(0.0)
    for i in range(19):
        momentum += f[i] * DIRECTION[i]
    return momentum


@wp.func
def departure(f: Populations, density: wp.float32, u: wp.vec3) -> Stress:
    """Return the momentum flux beyond that of the equilibrium (xx yy zz xy xz yz)."""
    flux = Stress()
    for i in range(19):
        c = DIRECTION[i]
        flux[0] += f[i] * c[0] * c[0]
        flux[1] += f[i] * c[1] * c[1]
        flux[2] += f[i] * c[2] * c[2]
        flux[3] += f[i] * c[0] * c[1]
        flux[4] += f[i] * c[0] * c[2]
        flux[5] += f[i] * c[1] * c[2]
    third = density / 3.0
    return Stress(
        flux[0] - third - u[0] * u[0],
        flux[1] - third - u[1] * u[1],
        flux[2] - third - u[2] * u[2],
        flux[3] - u[0] * u[1],
        flux[4] - u[0] * u[2],
        flux[5] - u[1] * u[2],
    )


@wp.func
def relaxation_time(tau: wp.float32, eddy: wp.float32, flux: Stress) -> wp.float32:
    """Return the relaxation time with the eddy viscosity (Hou 1996)."""
    norm = wp.sqrt(
        flux[0] * flux[0]
        + flux[1] * flux[1]
        + flux[2] * flux[2]
        + 2.0 * (flux[3] * flux[3] + flux[4] * flux[4] + flux[5] * flux[5])
    )
    return 0.5 * (tau + wp.sqrt(tau * tau + eddy * norm))


@wp.kernel
def flow_cells(
    run: wp.array(dtype=wp.int32),
    start: wp.array(dtype=wp.int32),
    upstream: wp.array2d(dtype=wp.int32),
    tau: wp.float32,
    eddy: wp.float32,
    source: wp.array2d(dtype=wp.float32),
    target: wp.array2d(dtype=wp.float32),
) -> None:
    """Stream and collide (regularized BGK) at nodes that no wall or port touches.

    The nodes of a *run* follow each other, and so do all their upstream nodes. Node
    numbers are kept for each run, less the index of the thread: a list for each node
    would take as much of the GPU's cache as the populations.
    """
    index = wp.tid()
    own = run[index]
    node = start[own] + index
    f = Populations()
    for i in range(19):
        f[i] = source[i, upstream[i, own] + index]
    density = density_of(f)
    u = momentum_of(f)
    flux = departure(f, density, u)
    keep = 1.0 - 1.0 / relaxation_time(tau, eddy, flux)
    # The second moments after the collision, of which the populations are linear.
    xx = u[0] * u[0] + keep * flux[0]
    yy = u[1] * u[1] + keep * flux[1]
    zz = u[2] * u[2] + keep * flux[2]
    xy = u[0] * u[1] + keep * flux[3]
    xz = u[0] * u[2] + keep * flux[4]
    yz = u[1] * u[2] + keep * flux[5]
    rest = density - 1.5 * (xx + yy + zz)
    for i in range(19):
        c = DIRECTION[i]
        along = c[0] * c[0] * xx + c[1] * c[1] * yy + c[2] * c[2] * zz
        across = c[0] * c[1] * xy + c[0] * c[2] * xz + c[1] * c[2] * yz
        target[i, node] = WEIGHT[i] * (
            rest + 3.0 * wp.dot(c, u) + 4.5 * (along + 2.0 * across)
        )


@wp.kernel
def wall_cells(
    nodes: wp.array(dtype=wp.int32),
    slot: wp.array2d(dtype=wp.int32),
    other: wp.array2d(dtype=wp.int32),
    share: wp.array2d(dtype=wp.float32),
    tau: wp.array(dtype=wp.float32),
    eddy: wp.float32,
    source: wp.array(dtype=wp.float32),
    target: wp.array2d(dtype=wp.float32),
) -> None:
    """Stream, bounce back from the resting wall and collide (TRT) beside the wall.

    A population is *share* of that in *slot* and the rest of that in *other*: the
    upstream one, or the two that Bouzidi's interpolated bounce-back needs.
    """
    index = wp.tid()
    node = nodes[index]
    f = Populations()
    defect = wp.float32(0.0)
    for i in range(19):
        value = source[slot[i, index]]
        part = share[i, index]
        f[i] = part * value + (1.0 - part) * source[other[i, index]]
        defect += f[i] - value
    # The rest population returns the mass that the interpolation gains or loses.
    f[0] = f[0] - defect
    density = density_of(f)
    u = momentum_of(f)
    time = relaxation_time(tau[node], eddy, departure(f, density, u))
    keep = 1.0 - 1.0 / time
    keep_odd = 1.0 - (time - 0.5) / (MAGIC + 0.5 * (time - 0.5))
    rest = density - 1.5 * wp.dot(u, u)
    for i in range(19):
        speed = wp.dot(DIRECTION[i], u)
        even = WEIGHT[i] * (rest + 4.5 * speed * speed)
        odd = 3.0 * WEIGHT[i] * speed
        mirror = f[BACK[i]]
        target[i, node] = (
            even
            + odd
            + keep * (0.5 * (f[i] + mirror) - even)
            + keep_odd * (0.5 * (f[i] - mirror) - odd)
        )


@wp.kernel
def port_cells(
    nodes: wp.array(dtype=wp.int32),
    neighbor: wp.array2d(dtype=wp.int32),
    kind: wp.array2d(dtype=wp.int32),
    outlet: wp.array2d(dtype=wp.int32),
    tau: wp.array(dtype=wp.float32),
    eddy: wp.float32,
    inlet_profile: wp.array(dtype=wp.vec3),
    inlet_flow: wp.array(dtype=wp.float32),
    outlet_rho: wp.array(dtype=wp.float32),
    velocity: wp.array(dtype=wp.vec3),
    source: wp.array2d(dtype=wp.float32),
    target: wp.array2d(dtype=wp.float32),
) -> None:
    """Stream and collide beside a port, where walls lie halfway between the nodes."""
    index = wp.tid()
    node = nodes[index]
    old = velocity[node]
    f = Populations()
    for i in range(19):
        # Read before the branches: a constant that Warp 1.20 first meets in a branch is
        # zero after it wherever the branch did not run.
        c, w, back = DIRECTION[i], WEIGHT[i], BACK[i]
        upstream = neighbor[i, node]
        if upstream >= 0:
            f[i] = source[i, upstream]
        else:
            outgoing = source[back, node]
            if kind[i, index] == INLET:
                entering = wp.dot(c, inlet_profile[node]) * inlet_flow[0]
                f[i] = outgoing + 6.0 * w * entering
            elif kind[i, index] == OUTLET:
                along = wp.dot(c, old)
                f[i] = -outgoing + 2.0 * w * (
                    outlet_rho[outlet[i, index]]
                    + 4.5 * along * along
                    - 1.5 * wp.dot(old, old)
                )
            else:
                f[i] = outgoing
    density = density_of(f)
    u = momentum_of(f)
    flux = departure(f, density, u)
    keep = 1.0 - 1.0 / relaxation_time(tau[node], eddy, flux)
    trace = (flux[0] + flux[1] + flux[2]) / 3.0
    for i in range(19):
        c = DIRECTION[i]
        along = c[0] * c[0] * flux[0] + c[1] * c[1] * flux[1] + c[2] * c[2] * flux[2]
        across = c[0] * c[1] * flux[3] + c[0] * c[2] * flux[4] + c[1] * c[2] * flux[5]
        target[i, node] = equilibrium(WEIGHT[i], density, u, c) + keep * 4.5 * WEIGHT[
            i
        ] * (along + 2.0 * across - trace)
    velocity[node] = u


@wp.kernel
def moments(
    fluid: wp.array(dtype=wp.int32),
    populations: wp.array2d(dtype=wp.float32),
    rho: wp.array(dtype=wp.float32),
    velocity: wp.array(dtype=wp.vec3),
) -> None:
    """Set density and velocity from the populations, which a collision keeps."""
    node = wp.tid()
    if fluid[node] == 0:
        return
    f = Populations()
    for i in range(19):
        f[i] = populations[i, node]
    rho[node] = density_of(f)
    velocity[node] = momentum_of(f)


@wp.kernel
def set_boundaries(
    step: wp.float64,
    inflow: wp.array(dtype=wp.float64),
    inlet_flow: wp.array(dtype=wp.float32),
    known: wp.array(dtype=wp.float64),
    rho_gain: wp.array(dtype=wp.float64),
    flux_sum: wp.array(dtype=wp.float64),
    rcr: wp.array(dtype=wp.vec3d),
    capacitor: wp.array(dtype=wp.float64),
    outlet_pressure: wp.array(dtype=wp.float64),
    outlet_rho: wp.array(dtype=wp.float32),
    flux_to_flow: wp.float64,
    reference_pressure: wp.float64,
    pressure_unit: wp.float64,
) -> None:
    """Set the inflow and the outlet densities, one thread for each port.

    See :func:`monai_physio.warp_flow_lb.update_boundaries`. *step* is the part of the
    inflow's ramp that is over after this lattice step.
    """
    one = wp.float64(1.0)
    slot = wp.tid()
    if slot == 0:
        current = wp.float32((one - step) * inflow[0] + step * inflow[1])
        inlet_flow[0] = current
        flux_sum[0] = flux_sum[0] - wp.float64(current)
        return
    index = slot - 1
    scale = wp.float64(3.0) / pressure_unit
    parts = rcr[index]
    total = (parts[0] + parts[1]) * flux_to_flow
    held = parts[2] * capacitor[index]
    density = (scale * (total * known[slot] + held - reference_pressure)) / (
        one + scale * total * rho_gain[slot]
    )
    outflow = known[slot] - rho_gain[slot] * density
    flow = outflow * flux_to_flow
    capacitor[index] = held + parts[1] * flow
    outlet_pressure[index] = parts[0] * flow + capacitor[index]
    outlet_rho[slot] = wp.float32(density)
    flux_sum[slot] = flux_sum[slot] + outflow
    known[slot] = wp.float64(0.0)


# ─────────────────────────────── Coupling ──────────────────────────────────


@wp.func
def either(
    place: wp.int32,
    first: wp.array(dtype=wp.float32),
    second: wp.array(dtype=wp.float32),
) -> wp.float32:
    """Return an entry of two arrays that are counted one after the other."""
    size = first.shape[0]
    if place < size:
        return first[place]
    return second[place - size]


@wp.kernel
def prepare(
    means: wp.int32,
    groups: wp.int32,
    mean_slot: wp.array(dtype=wp.int32),
    mean_of: wp.array2d(dtype=wp.int32),
    beside: wp.array(dtype=wp.int32),
    group: wp.array(dtype=wp.int32),
    share: wp.array(dtype=wp.float32),
    lost: wp.array(dtype=wp.float64),
    next_lost: wp.array(dtype=wp.float64),
    returned: wp.array(dtype=wp.float64),
    fine: wp.array(dtype=wp.float32),
    coarse: wp.array(dtype=wp.float32),
) -> None:
    """Update the coarse lattice around the interface before it fills the fine one.

    The first threads set the populations of covered nodes to the mean of the fine
    nodes in them, the next start a new count of the lost mass, and the others return
    that of the last step to the coarse nodes beside the box, as fluid at rest.
    """
    index = wp.tid()
    if index < means:
        total = wp.float32(0.0)
        count = wp.float32(0.0)
        for k in range(8):
            place = mean_of[k, index]
            if place >= 0:
                total += fine[place]
                count += 1.0
        coarse[mean_slot[index]] = total / count
        return
    index -= means
    if index < groups:
        returned[index] = returned[index] + lost[index]
        next_lost[index] = wp.float64(0.0)
        return
    index -= groups
    count_beside = beside.shape[0]
    i = index // count_beside
    index -= i * count_beside
    g = group[index]
    place = i * (coarse.shape[0] // 19) + beside[index]
    coarse[place] = coarse[place] + WEIGHT[i] * share[g] * wp.float32(lost[g])


@wp.kernel
def enter(
    filled: wp.int32,
    slot: wp.array(dtype=wp.int32),
    origin: wp.array(dtype=wp.int32),
    low: wp.array2d(dtype=wp.int32),
    high: wp.array2d(dtype=wp.int32),
    slope: wp.array2d(dtype=wp.float32),
    term: wp.array2d(dtype=wp.int32),
    weight: wp.array2d(dtype=wp.float32),
    group: wp.array(dtype=wp.int32),
    coarse: wp.array(dtype=wp.float32),
    first: wp.array(dtype=wp.float32),
    second: wp.array(dtype=wp.float32),
    lost: wp.array(dtype=wp.float64),
) -> None:
    """Fill the ghost populations that the box takes in its two steps.

    They are interpolated linearly on the coarse lattice, or copied from the fine one
    if *origin* is negative. The last threads add the coarse terms of the lost mass.
    """
    index = wp.tid()
    if index >= filled:
        chunk = index - filled
        total = wp.float64(0.0)
        for k in range(CHUNK):
            total += wp.float64(weight[k, chunk] * coarse[term[k, chunk]])
        wp.atomic_add(lost, group[chunk], total)
        return
    value = wp.float32(0.0)
    place = origin[index]
    if place < 0:
        value = first[-place - 1]
    else:
        value = coarse[place]
        for axis in range(3):
            rise = coarse[high[axis, index]] - coarse[low[axis, index]]
            value += slope[axis, index] * rise
    place = slot[index]
    size = first.shape[0]
    if place < size:
        first[place] = value
    else:
        second[place - size] = value


@wp.kernel
def leave(
    links: wp.int32,
    slot: wp.array(dtype=wp.int32),
    origin: wp.array2d(dtype=wp.int32),
    outgoing: wp.array(dtype=wp.int32),
    term: wp.array2d(dtype=wp.int32),
    weight: wp.array2d(dtype=wp.float32),
    group: wp.array(dtype=wp.int32),
    first: wp.array(dtype=wp.float32),
    second: wp.array(dtype=wp.float32),
    coarse: wp.array(dtype=wp.float32),
    lost: wp.array(dtype=wp.float64),
) -> None:
    """Give the coarse links what leaves the box in both fine steps.

    It runs between them, while the populations before the first still exist. A link
    without a fine node bounces back. The last threads add the fine terms of the lost
    mass.
    """
    index = wp.tid()
    if index >= links:
        chunk = index - links
        sum = wp.float64(0.0)
        for k in range(CHUNK):
            part = weight[k, chunk] * either(term[k, chunk], first, second)
            sum += wp.float64(part)
        wp.atomic_add(lost, group[chunk], sum)
        return
    total = wp.float32(0.0)
    count = wp.float32(0.0)
    for k in range(8):
        place = origin[k, index]
        if place >= 0:
            total += either(place, first, second)
            count += 1.0
    if count > 0.0:
        coarse[slot[index]] = total / count
    else:
        coarse[slot[index]] = coarse[outgoing[index]]


# ─────────────────────────────── Results ───────────────────────────────────


@wp.kernel
def record_force(
    sample: wp.int32,
    slot: wp.array2d(dtype=wp.int32),
    other: wp.array2d(dtype=wp.int32),
    share: wp.array2d(dtype=wp.float32),
    way: wp.array2d(dtype=wp.int32),
    unit: wp.float64,
    first: wp.array(dtype=wp.float32),
    second: wp.array(dtype=wp.float32),
    force: wp.array(dtype=wp.vec3d),
) -> None:
    """Add the momentum given to a body on its links, as the mean of two steps."""
    chunk = wp.tid()
    total = wp.vec3(0.0)
    for k in range(CHUNK):
        a = slot[k, chunk]
        b = other[k, chunk]
        part = share[k, chunk]
        given = (1.0 + part) * (first[a] + second[a])
        given += (1.0 - part) * (first[b] + second[b])
        # An empty entry has direction 0, which is no direction.
        total -= given * DIRECTION[way[k, chunk]]
    wp.atomic_add(force, sample, unit * wp.vec3d(total))


@wp.kernel
def record_pressure(
    sample: wp.int32,
    disc: wp.array(dtype=wp.int32),
    node: wp.array(dtype=wp.int32),
    weight: wp.array(dtype=wp.float32),
    populations: wp.array2d(dtype=wp.float32),
    pressure: wp.array2d(dtype=wp.float64),
) -> None:
    """Add a node's weighted density deviation to the mean over its disc."""
    index = wp.tid()
    density = wp.float32(0.0)
    for i in range(19):
        density += populations[i, node[index]]
    part = wp.float64(weight[index] * density)
    wp.atomic_add(pressure, sample, disc[index], part)


def floats(values: np.ndarray) -> wp.array:
    """Return an array of 32-bit floats on the GPU."""
    return wp.array(np.ascontiguousarray(values, dtype=np.float32), dtype=wp.float32)


def chunks(*columns: np.ndarray) -> list[np.ndarray]:
    """Return lists as rows of :data:`CHUNK` entries, the last one filled with zeros."""
    size = int(CHUNK)
    count = max(-(-len(columns[0]) // size), 1)
    padded = [np.zeros(size * count, dtype=x.dtype) for x in columns]
    for own, values in zip(padded, columns, strict=True):
        own[: len(values)] = values
    return [own.reshape(count, size).T for own in padded]


class Cells:
    """The nodes that a lattice computes, sorted by the kernel that computes them."""

    def __init__(self, lattice: WarpFlowLB) -> None:
        """Sort the nodes; the wall and the boxes must not change after."""
        count = getattr(lattice, "computed", lattice.n)
        neighbor = lattice.neighbor.numpy()
        fluid = lattice.fluid_flag.numpy()[:count] != 0
        beside = (neighbor[:, :count] < 0).any(axis=0)
        interpolated = lattice.interpolated.numpy()[:count] != 0
        self.lattice = lattice
        self.eddy = float(18.0 * 1.41421356 * lattice.smagorinsky**2)
        self.tau = float(lattice.tau)
        # The port kernel also takes the nodes with a longer time near the outlets.
        plain = lattice.relaxation.numpy()[:count] == np.float32(lattice.tau)
        simple = fluid & ~beside & ~interpolated & plain
        wall = fluid & interpolated
        nodes = np.flatnonzero(simple)
        self.simple = len(nodes)
        ahead = neighbor[:, nodes] - np.arange(len(nodes))
        new = np.append(True, (np.diff(ahead) != 0).any(axis=0))
        self.runs = [
            integers(np.cumsum(new) - 1),
            integers(ahead[0, new]),
            wp.array(ahead[:, new].astype(np.int32), dtype=wp.int32, ndim=2),
        ]
        nodes = np.flatnonzero(wall)
        self.wall = integers(nodes)
        slot, other, share = wall_links(lattice, neighbor, nodes)
        self.wall_slot = wp.array(slot, dtype=wp.int32, ndim=2)
        self.wall_other = wp.array(other, dtype=wp.int32, ndim=2)
        self.wall_share = wp.array(share, dtype=wp.float32, ndim=2)

        nodes = np.flatnonzero(fluid & ~simple & ~wall)
        self.port = integers(nodes)
        slots = lattice.face_slot.numpy()[lattice.face.numpy()[:, nodes]]
        kinds = np.append(lattice_slot_kinds(lattice), 0)[slots]
        kinds[(neighbor[:, nodes] >= 0) | (slots < 0)] = 0
        self.port_kind = wp.array(kinds, dtype=wp.int32, ndim=2)
        self.port_slot = wp.array(slots, dtype=wp.int32, ndim=2)

    def collide(self, source: wp.array, target: wp.array) -> None:
        """Queue a step of the nodes that touch no port."""
        lattice = self.lattice
        wp.launch(
            flow_cells,
            dim=self.simple,
            inputs=[
                *self.runs,
                self.tau,
                self.eddy,
                source,
                target,
            ],
        )
        wp.launch(
            wall_cells,
            dim=len(self.wall),
            inputs=[
                self.wall,
                self.wall_slot,
                self.wall_other,
                self.wall_share,
                lattice.relaxation,
                self.eddy,
                source.flatten(),
                target,
            ],
        )


def lattice_slot_kinds(lattice: WarpFlowLB) -> np.ndarray:
    """Return the link kind of every port slot; a level has no ports."""
    if isinstance(lattice, LatticeLevel):
        return np.zeros(1, dtype=np.int32)
    return np.asarray(lattice.slot_kind.numpy())


def wall_links(
    lattice: WarpFlowLB, neighbor: np.ndarray, nodes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return where each population of some nodes comes from; see :func:`wall_cells`."""
    way = np.arange(19)[:, None]
    back = BACK_OF[:, None]
    near = neighbor[:, nodes]
    slot = way * lattice.n + near
    other, share = slot.copy(), np.ones(slot.shape)
    cut = near < 0
    q = lattice.fraction.numpy()[:, nodes].astype(np.float64)
    further = near[BACK_OF]
    slot = np.where(cut, back * lattice.n + nodes, slot)
    close = cut & (q < 0.5) & (further >= 0)
    far = cut & (q >= 0.5)
    other = np.where(close, back * lattice.n + further, other)
    other = np.where(far, way * lattice.n + nodes, other)
    share[close] = 2 * q[close]
    share[far] = 1 / (2 * q[far])
    other = np.where(cut & ~close & ~far, slot, other)
    return slot.astype(np.int32), other.astype(np.int32), share.astype(np.float32)


class Interface:
    """The populations that a level and its parent exchange, and where they come from.

    A *place* counts the populations of the level in both of its arrays: those before
    the first fine step, then those after it.
    """

    def __init__(self, level: LatticeLevel) -> None:
        """Trace every population that crosses the sides of the boxes."""
        self.level = level
        self.neighbor = level.neighbor.numpy()
        self.size = 19 * level.n
        parent = level.parent
        self.parent_size = parent.n
        self.parent_neighbor = parent.neighbor.numpy()[1:7]
        self.usable = level.usable.numpy() != 0
        self.ghost_parent = level.ghost_parent.numpy()
        self.ghost_offset = level.ghost_offset.numpy().astype(np.float64)
        self.ghost_shift = level.ghost_shift.numpy().astype(np.float64)
        groups = len(level.lost)

        # What the box pulls from the ghosts in the first and in the second step.
        way, node = level.fine_way.numpy(), level.fine_node.numpy()
        ghost = level.fine_ghost.numpy()
        first = way * level.n + ghost
        second = self._before(way, ghost)
        # What the coarse links get: the populations in the eight ghosts of a cell
        # after both steps, each traced back by one step, or two if that is a ghost.
        link_way = level.link_way.numpy()
        children = level.link_children.numpy()
        gives = self._leaving(link_way, children)
        count = (children >= 0).sum(axis=0)

        # Every ghost population that something reads, interpolated or copied.
        held = gives[(gives >= 0) & (gives < self.size)]
        held = held[held % level.n >= level.computed]
        filled = np.unique(np.concatenate([first, held]))
        origin, low, high, slope = self._interpolation(filled)
        twice = np.unique(np.stack([first + self.size, second]), axis=1)
        inside = twice[1] % level.n < level.computed
        if level.inner is not None:
            # Both would be read before the finer level has set them.
            copied = np.isin(twice[1][inside] % level.n, level.inner.outside.numpy())
            averaged = np.isin(
                level.beside_children.numpy(), level.inner.covered.numpy()
            )
            if copied.any() or averaged.any():
                raise ValueError("The sides of nested boxes are too close")
        late = self._interpolation(np.where(inside, first[0], twice[1]))
        late[0][inside] = -twice[1][inside] - 1
        self.enter_slot = np.concatenate([filled, twice[0]])
        self.enter_origin = np.concatenate([origin, late[0]])
        self.enter_low = np.concatenate([low, late[1]], axis=1)
        self.enter_high = np.concatenate([high, late[2]], axis=1)
        self.enter_slope = np.concatenate([slope, late[3]], axis=1)

        link_parent = level.link_parent.numpy()
        link_group = level.link_group.numpy()
        outgoing = BACK_OF[link_way] * parent.n + link_parent
        self.links = len(link_way)
        self.leave_slot = integers(link_way * parent.n + level.link_covered.numpy())
        self.leave_origin = wp.array(gives.astype(np.int32), dtype=wp.int32, ndim=2)
        self.leave_outgoing = integers(outgoing)

        # Covered coarse populations that the interpolation reads.
        read = np.unique(np.concatenate([self.enter_low, self.enter_high], axis=1))
        read = np.union1d(read, self.enter_origin[self.enter_origin >= 0])
        beside = level.beside.numpy()
        place = np.full(parent.n, -1)
        place[beside] = np.arange(len(beside))
        own = place[read % parent.n]
        read, own = read[own >= 0], own[own >= 0]
        fine = level.beside_children.numpy()[:, own]
        mean_of = np.where(fine >= 0, read // parent.n * level.n + fine, -1)
        some = (mean_of >= 0).any(axis=0)
        self.mean_slot = integers(read[some])
        self.mean_of = wp.array(
            mean_of[:, some].astype(np.int32), dtype=wp.int32, ndim=2
        )

        # The lost mass: what the coarse links give less what they get, less an eighth
        # of what the fine links take in both steps less what they give.
        fine_group = level.fine_group.numpy()
        given = BACK_OF[way] * level.n + node
        met = count > 0
        kid, link = np.nonzero(gives >= 0)
        places = np.concatenate(
            [first, second, given, given + self.size, gives[kid, link]]
        )
        weights = np.concatenate(
            [
                np.full(2 * len(way), -0.125),
                np.full(2 * len(way), 0.125),
                -1.0 / count[link],
            ]
        )
        owners = np.concatenate([np.tile(fine_group, 4), link_group[link]])
        places, owners, weights = self._sum(places, owners, weights, 2 * self.size)
        ghosts = (places < self.size) & (places % level.n >= level.computed)
        base, below, above, rise = self._interpolation(places[ghosts])
        owner, part = owners[ghosts], weights[ghosts]
        coarse_places = np.concatenate([base, above.ravel(), below.ravel()])
        coarse_weights = np.concatenate(
            [part, (rise * part).ravel(), -(rise * part).ravel()]
        )
        coarse_owners = np.tile(owner, 7)
        coarse = self._sum(
            np.concatenate([coarse_places, outgoing[met]]),
            np.concatenate([coarse_owners, link_group[met]]),
            np.concatenate([coarse_weights, np.ones(int(met.sum()))]),
            19 * parent.n,
        )
        self.enter_terms = self._terms(*coarse, groups)
        self.leave_terms = self._terms(
            places[~ghosts], owners[~ghosts], weights[~ghosts], groups
        )
        self.filled = len(self.enter_slot)
        self.enter_lists = [
            integers(self.enter_slot),
            integers(self.enter_origin),
            wp.array(self.enter_low.astype(np.int32), dtype=wp.int32, ndim=2),
            wp.array(self.enter_high.astype(np.int32), dtype=wp.int32, ndim=2),
            wp.array(self.enter_slope.astype(np.float32), dtype=wp.float32, ndim=2),
        ]
        self.next_lost = wp.zeros(groups, dtype=wp.float64)

    def _before(self, way: np.ndarray, node: np.ndarray) -> np.ndarray:
        """Return the places that ghost populations come from in a fine step."""
        level = self.level
        upstream = self.neighbor[way, node]
        last = level.computed + level.ghosts
        place = way * level.n + np.where(upstream < last, upstream, node)
        return np.where(upstream < 0, BACK_OF[way] * level.n + node, place)

    def _leaving(self, way: np.ndarray, children: np.ndarray) -> np.ndarray:
        """Return the places of what some ghosts hold after both steps, -1 if none."""
        level = self.level
        place = self._before(np.broadcast_to(way, children.shape), children)
        node = place % level.n
        again = self._before(place // level.n, node)
        place = np.where(node < level.computed, place + self.size, again)
        return np.where(children >= 0, place, -1)

    def _interpolation(
        self, places: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return how ghost populations follow from the coarse ones.

        Returns:
            The place of the parent's population, those below and above along each
            axis, and the weight of their difference; see :func:`refinement.explode`.
        """
        level = self.level
        way, ghost = places // level.n, places % level.n - level.computed
        parent = self.ghost_parent[ghost]
        base = way * self.parent_size
        low = np.empty((3, len(places)), dtype=np.int64)
        high, slope = low.copy(), np.zeros((3, len(places)))
        for axis in range(3):
            below = self.parent_neighbor[2 * axis, parent]
            above = self.parent_neighbor[2 * axis + 1, parent]
            has_below = (below >= 0) & self.usable[below]
            has_above = (above >= 0) & self.usable[above]
            low[axis] = base + np.where(has_below, below, parent)
            high[axis] = base + np.where(has_above, above, parent)
            sides = has_below.astype(int) + has_above
            slope[axis] = self.ghost_offset[ghost, axis] / np.maximum(sides, 1)
            slope[axis] += (
                0.5
                * (has_below & has_above)
                * self.ghost_shift[way, ghost]
                * VELOCITIES[way, axis]
            )
            slope[axis, sides == 0] = 0.0
        return base + parent, low, high, slope

    @staticmethod
    def _sum(
        places: np.ndarray, owners: np.ndarray, weights: np.ndarray, size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Add the weights of equal terms and leave out those that cancel."""
        keys, index = np.unique(
            owners.astype(np.int64) * size + places, return_inverse=True
        )
        total = np.bincount(index, weights)
        some = np.abs(total) > 1e-6
        return keys[some] % size, keys[some] // size, total[some]

    @staticmethod
    def _terms(
        places: np.ndarray, owners: np.ndarray, weights: np.ndarray, groups: int
    ) -> list[wp.array]:
        """Return the terms in chunks, each of one interface."""
        parts = []
        for group in range(groups):
            own = owners == group
            parts.append(chunks(places[own], weights[own]))
        owner = np.repeat(np.arange(groups), [part[0].shape[1] for part in parts])
        return [
            wp.array(
                np.hstack([part[0] for part in parts]).astype(np.int32),
                dtype=wp.int32,
                ndim=2,
            ),
            wp.array(
                np.hstack([part[1] for part in parts]).astype(np.float32),
                dtype=wp.float32,
                ndim=2,
            ),
            integers(owner),
        ]

    def prepare(self, coarse: wp.array, odd: bool) -> None:
        """Queue :func:`prepare`; *odd* alternates from one coarse step to the next."""
        level = self.level
        means, groups = len(self.mean_slot), len(level.lost)
        wp.launch(
            prepare,
            dim=means + groups + 19 * len(level.outside),
            inputs=[
                means,
                groups,
                self.mean_slot,
                self.mean_of,
                level.outside,
                level.outside_group,
                level.share,
                *self._counts(odd),
                level.returned,
                level.populations[0].flatten(),
                coarse.flatten(),
            ],
        )

    def _counts(self, odd: bool) -> tuple[wp.array, wp.array]:
        """Return the mass lost in the last coarse step, and that of this one."""
        kept = (self.level.lost, self.next_lost)
        return kept[::-1] if odd else kept

    def enter(self, coarse: wp.array, odd: bool) -> None:
        """Queue :func:`enter`."""
        first, second = self.level.populations
        wp.launch(
            enter,
            dim=self.filled + len(self.enter_terms[2]),
            inputs=[
                self.filled,
                *self.enter_lists,
                *self.enter_terms,
                coarse.flatten(),
                first.flatten(),
                second.flatten(),
                self._counts(odd)[1],
            ],
        )

    def leave(self, coarse: wp.array, odd: bool) -> None:
        """Queue :func:`leave`."""
        first, second = self.level.populations
        wp.launch(
            leave,
            dim=self.links + len(self.leave_terms[2]),
            inputs=[
                self.links,
                self.leave_slot,
                self.leave_origin,
                self.leave_outgoing,
                *self.leave_terms,
                first.flatten(),
                second.flatten(),
                coarse.flatten(),
                self._counts(odd)[1],
            ],
        )


class WarpFlowFastLB(WarpFlowRefinedLB):
    """A :class:`refinement.WarpFlowRefinedLB` with the kernels of this module."""

    def prepare(self) -> None:
        """Make the lists of all kernels, unless they are there; the wall must rest."""
        if self.wall_moving or not self.wall_trt or not self.returns_mass:
            raise ValueError("Needs a resting wall, no margin, and returned mass")
        if len(getattr(self, "cells", ())) == len(self.lattices()):
            return
        self.cells = [Cells(lattice) for lattice in self.lattices()]
        self.interfaces = [Interface(level) for level in self.levels]

    def launch(self, inlet_flow: float) -> None:
        """Queue a time step; see :meth:`WarpFlowLB.launch`."""
        self.prepare()
        super().launch(inlet_flow)

    def _advance(self, depth: int, coarse: wp.array, odd: bool) -> None:
        """Take the two steps of a level and give its parent what leaves the boxes."""
        interface, cells = self.interfaces[depth], self.cells[depth + 1]
        first, second = self.levels[depth].populations
        deeper = depth + 1 < len(self.levels)
        interface.prepare(coarse, odd)
        interface.enter(coarse, odd)
        if deeper:
            self._advance(depth + 1, first, False)
        cells.collide(first, second)
        if deeper:
            self._advance(depth + 1, second, True)
        interface.leave(coarse, odd)
        cells.collide(second, first)

    def _capture(self) -> Any:
        """Capture the lattice steps of one :meth:`step` as a CUDA graph."""
        coarsest = self.cells[0]
        with wp.ScopedCapture() as capture:
            for index in range(self.substeps):
                source, target = self.populations[:: 1 - 2 * (index % 2)]
                if self.levels:
                    self._advance(0, source, index % 2 == 1)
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
                    set_boundaries,
                    dim=len(self.ports),
                    inputs=[
                        wp.float64((index + 1) / self.substeps),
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
                wp.launch(
                    port_cells,
                    dim=len(coarsest.port),
                    inputs=[
                        coarsest.port,
                        self.neighbor,
                        coarsest.port_kind,
                        coarsest.port_slot,
                        self.relaxation,
                        coarsest.eddy,
                        self.inlet_profile,
                        self.inlet_flow,
                        self.outlet_rho,
                        self.u,
                        source,
                        target,
                    ],
                )
                coarsest.collide(source, target)
        return capture.graph

    def sync(self) -> dict[str, Any]:
        """Wait for the queued launches; see :class:`refinement.WarpFlowRefinedLB`."""
        for lattice in self.lattices():
            wp.launch(
                moments,
                dim=getattr(lattice, "computed", lattice.n),
                inputs=[
                    lattice.fluid_flag,
                    lattice.populations[0],
                    lattice.rho,
                    lattice.u,
                ],
            )
        return super().sync()


class Recorder:
    """Keeps the force on a body and mean pressures on the GPU until the end of a run."""

    def __init__(
        self,
        solver: WarpFlowFastLB,
        faces: np.ndarray,
        points: np.ndarray,
        disc: np.ndarray,
        samples: int,
    ) -> None:
        """Find the links and nodes to read.

        Args:
            solver: The flow, with all its boxes.
            faces: Wall triangles of the body, none if it is empty.
            points: Points in m; those outside the flow are left out.
            disc: The disc of each point, counted from zero.
            samples: Number of times that :meth:`record` will be called.
        """
        self.solver, self.taken = solver, 0
        self.force = wp.zeros(samples, dtype=wp.vec3d)
        self.pressure = wp.zeros((samples, int(disc.max()) + 1), dtype=wp.float64)
        solver.prepare()
        self.links = [self._links(cells, faces) for cells in solver.cells]
        self.nodes = self._nodes(points, disc)

    @staticmethod
    def _links(cells: Cells, faces: np.ndarray) -> Optional[list[Any]]:
        """Return the links that the body cuts on a lattice, in chunks."""
        lattice, nodes = cells.lattice, cells.wall.numpy()
        cut = np.isin(lattice.face.numpy()[:, nodes], faces)
        way, index = np.nonzero(cut & (lattice.neighbor.numpy()[:, nodes] < 0))
        if not len(way):
            return None
        columns = [
            x.numpy()[way, index]
            for x in (cells.wall_slot, cells.wall_other, cells.wall_share)
        ]
        parts = chunks(*columns, way.astype(np.int32))
        unit = lattice.pressure_unit * lattice.spacing**2 / 2
        return [wp.array(part, ndim=2) for part in parts] + [wp.float64(unit)]

    def _nodes(self, points: np.ndarray, disc: np.ndarray) -> list[list[wp.array]]:
        """Return the disc, node and weight of every term of the mean pressures."""
        lattices = self.solver.lattices()
        sampler = RefinedSampler(lattices, points)
        count = np.bincount(disc[sampler.valid], minlength=self.pressure.shape[1])
        if not count.all():
            raise ValueError("A disc lies outside the flow")
        found = []
        for part, chosen in reversed(sampler.parts):
            owner = np.broadcast_to(disc[chosen], part.weights.shape).ravel()
            weight = part.weights.ravel() / count[owner]
            found.append([owner, part.nodes.numpy(), weight])
        # A node inside a box holds no flow: take the nodes of the finer lattice in it.
        for depth, level in enumerate(self.solver.levels):
            place = np.full(lattices[depth].n, -1)
            place[level.covered.numpy()] = np.arange(len(level.covered))
            owner, node, weight = found[depth]
            own = place[node]
            inside = own >= 0
            kids = level.covered_children.numpy()[:, own[inside]]
            kid, index = np.nonzero(kids >= 0)
            share = weight[inside] / np.maximum((kids >= 0).sum(axis=0), 1)
            more = [owner[inside][index], kids[kid, index], share[index]]
            found[depth] = [x[~inside] for x in found[depth]]
            found[depth + 1] = [
                np.concatenate(pair)
                for pair in zip(found[depth + 1], more, strict=True)
            ]
        terms = []
        for lattice, (owner, node, weight) in zip(lattices, found, strict=True):
            keys, index = np.unique(owner * lattice.n + node, return_inverse=True)
            total = np.bincount(index, weight, len(keys))
            own = [integers(keys // lattice.n), integers(keys % lattice.n)]
            terms.append([*own, floats(total)])
        return terms

    def record(self) -> None:
        """Queue the reading of the present force and pressures."""
        if self.taken == len(self.force):
            raise RuntimeError("All samples are taken")
        for lattice, links, nodes in zip(
            self.solver.lattices(), self.links, self.nodes, strict=True
        ):
            first, second = lattice.populations
            if links is not None:
                wp.launch(
                    record_force,
                    dim=links[0].shape[1],
                    inputs=[
                        self.taken,
                        *links,
                        first.flatten(),
                        second.flatten(),
                        self.force,
                    ],
                )
            wp.launch(
                record_pressure,
                dim=len(nodes[0]),
                inputs=[self.taken, *nodes, first, self.pressure],
            )
        self.taken += 1

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the force in N and the pressures in Pa, one row for each time."""
        solver = self.solver
        pressure = self.pressure.numpy() / 3 * solver.pressure_unit
        return self.force.numpy(), solver.reference_pressure + pressure
