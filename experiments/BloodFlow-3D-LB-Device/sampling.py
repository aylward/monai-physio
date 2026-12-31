"""Read the fields of a flow at fixed points, the same for every spacing and mesh."""

from __future__ import annotations

import numpy as np
import pyvista as pv
import warp as wp

from monai_physio.warp_flow_lb import WarpFlowLB
from monai_physio.warp_flow_ns import WarpFlowNS


def systole(velocity: np.ndarray) -> np.ndarray:
    """Return the phases whose root-mean-square speed is above half the largest.

    Args:
        velocity: Velocity without the sphere by phase, point and component.
    """
    flow = np.linalg.norm(velocity, axis=(1, 2))
    return np.asarray(flow > flow.max() / 2)


def rms_mm_s(velocity: np.ndarray, early: np.ndarray) -> list[float]:
    """Return the root-mean-square speed in mm/s over all phases, and over *early*.

    Args:
        velocity: Velocity in m/s, or a difference of two, as for :func:`systole`.
        early: The phases that :func:`systole` returns.
    """
    squares = np.sum(np.square(velocity), axis=2)
    return [float(np.sqrt(part.mean()) * 1e3) for part in (squares, squares[early])]


class Sampler:
    """Interpolate the velocity and the pressure at some points of the flow.

    Only points between eight fluid nodes have a value; :attr:`valid` flags them, and
    the values are those of the valid points.
    """

    def __init__(self, solver: WarpFlowLB, points: np.ndarray) -> None:
        """Find the lattice cells of *points* (m); the wall must not change after."""
        self.solver = solver
        fluid = solver.fluid_nodes()
        grid = np.full(solver.nodes.max(axis=0) + 2, -1)
        grid[tuple(solver.nodes[fluid].T)] = np.flatnonzero(fluid)
        position = (points - solver.origin) / solver.spacing
        # A point on a node, to rounding, belongs to that node.
        low = np.floor(position + 1e-6).astype(int)
        part = np.clip(position - low, 0.0, 1.0)
        corners, weights = [], []
        for corner in np.ndindex(2, 2, 2):
            index = low + corner
            inside = np.all((index >= 0) & (index < grid.shape), axis=1)
            found = np.full(len(points), -1)
            found[inside] = grid[tuple(index[inside].T)]
            weight = np.prod(np.where(corner, part, 1.0 - part), axis=1)
            weight[weight < 1e-5] = 0.0
            corners.append(found)
            weights.append(weight)
        nodes, self.weights = np.array(corners), np.array(weights)
        self.valid = ((nodes >= 0) | (self.weights == 0)).all(axis=0)
        self.weights = self.weights[:, self.valid]
        self.nodes = wp.array(
            np.maximum(nodes[:, self.valid], 0).ravel(), dtype=wp.int32
        )

    def velocity(self) -> np.ndarray:
        """Return the velocity in m/s at the valid points."""
        corners = self.solver.u[self.nodes].numpy().reshape(*self.weights.shape, 3)
        return np.einsum("cn,cnk->nk", self.weights, corners) * self.solver.speed_unit

    def pressure(self) -> np.ndarray:
        """Return the pressure in Pa at the valid points."""
        corners = self.solver.rho[self.nodes].numpy().reshape(self.weights.shape)
        lattice = np.einsum("cn,cn->n", self.weights, corners) / 3
        return self.solver.reference_pressure + lattice * self.solver.pressure_unit


class RefinedSampler:
    """Interpolate the flow of nested lattices, each point on the finest around it."""

    def __init__(self, lattices: list[WarpFlowLB], points: np.ndarray) -> None:
        """Find the cells of *points* (m) on every lattice, given the coarsest first."""
        self.parts: list[tuple[Sampler, np.ndarray]] = []
        self.valid = np.zeros(len(points), dtype=bool)
        for lattice in reversed(lattices):
            left = np.flatnonzero(~self.valid)
            part = Sampler(lattice, points[left])
            self.valid[left[part.valid]] = True
            self.parts.append((part, left[part.valid]))

    def _gather(self, name: str) -> np.ndarray:
        """Return one field at the valid points."""
        first = getattr(self.parts[0][0], name)()
        values = np.zeros((len(self.valid), *first.shape[1:]))
        for part, points in self.parts:
            values[points] = getattr(part, name)()
        return values[self.valid]

    def velocity(self) -> np.ndarray:
        """Return the velocity in m/s at the valid points."""
        return self._gather("velocity")

    def pressure(self) -> np.ndarray:
        """Return the pressure in Pa at the valid points."""
        return self._gather("pressure")


class MeshSampler:
    """Interpolate a Navier-Stokes flow at some points of its mesh.

    :attr:`valid` flags the points inside the mesh, and the values are theirs.
    """

    def __init__(self, solver: WarpFlowNS, points: np.ndarray) -> None:
        """Find the elements of *points* (m)."""
        self.solver = solver
        cells = np.asarray(solver.tetrahedra)
        # In mm, as VTK's tolerances are absolute.
        grid = pv.UnstructuredGrid({pv.CellType.TETRA: cells}, solver.points * 1e3)
        found = np.asarray(grid.find_containing_cell(points * 1e3))
        self.valid = found >= 0
        self.vertices = cells[found[self.valid]]
        corners = solver.points[self.vertices]
        sides = np.swapaxes(corners[:, 1:] - corners[:, :1], 1, 2)
        offset = points[self.valid] - corners[:, 0]
        part = np.linalg.solve(sides, offset[:, :, None])[:, :, 0]
        self.linear = np.column_stack([1 - part.sum(axis=1), part])
        # The quadratic nodes: the corners, then the midpoints of the edges.
        count = len(solver.points)
        keys = solver.edges.astype(np.int64) @ [count, 1]
        nodes = [self.vertices]
        weights = [self.linear * (2 * self.linear - 1)]
        for a in range(4):
            for b in range(a):
                pair = np.sort(self.vertices[:, [a, b]], axis=1).astype(np.int64)
                nodes.append(count + np.searchsorted(keys, pair @ [count, 1])[:, None])
                weights.append(4 * (self.linear[:, a] * self.linear[:, b])[:, None])
        self.nodes, self.weights = np.hstack(nodes), np.hstack(weights)

    def velocity(self) -> np.ndarray:
        """Return the velocity in m/s at the valid points."""
        values = self.solver.velocity()[self.nodes]
        return np.einsum("nc,nck->nk", self.weights, values)

    def pressure(self, pressure: np.ndarray) -> np.ndarray:
        """Return at the valid points a pressure given at the vertices."""
        return np.einsum("nc,nc->n", self.linear, pressure[self.vertices])
