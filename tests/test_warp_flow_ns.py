"""Analytic pipe checks of the Warp Navier-Stokes solver WarpFlowNS."""

import importlib.util
import inspect
from typing import Any

import numpy as np
import pytest
import pyvista as pv
import warp as wp
from scipy.spatial import Delaunay
from scipy.special import jv
from warp import fem

from monai_physio.process_flow_boundaries import Windkessel
from monai_physio.process_volumetric_mesh import ProcessVolumetricMesh
from monai_physio.warp_cudss_factor import WarpCuDssFactor
from monai_physio.warp_flow_ns import WarpFlowNS, backflow_form

RADIUS, LENGTH, VISCOSITY = 0.002, 0.024, 0.04
# This viscous pipe's float32 residual stagnates near 2e-5, above the default.
TOLERANCES = {"float64": 1e-6, "float32": 1e-4}


def require_cudss() -> None:
    """Skip when the external cuDSS library is not installed."""
    try:
        WarpCuDssFactor.find_library()
    except RuntimeError as error:
        pytest.skip(str(error))


def disk(radius: float, rings: int) -> np.ndarray:
    """The centre plus rings k = 1..rings of 8 k points out to ``radius``."""
    points = [np.zeros((1, 2))]
    for k in range(1, rings + 1):
        angle = np.arange(8 * k) * 2 * np.pi / (8 * k)
        points.append(np.c_[np.cos(angle), np.sin(angle)] * radius * k / rings)
    return np.concatenate(points)


def extrude(
    xy: np.ndarray, triangles: np.ndarray, length: float, layers: int
) -> tuple[np.ndarray, np.ndarray]:
    """Extrude sorted triangles of ``xy`` along z into positive tetrahedra."""
    count = len(xy)
    points = np.concatenate(
        [np.c_[xy, np.full(count, z)] for z in np.linspace(0, length, layers + 1)]
    )
    cells = []
    for layer in range(layers):
        a, b, c = (triangles + layer * count).T
        # Splitting by sorted vertex index keeps neighboring prisms conforming.
        cells += [
            np.c_[a, b, c, c + count],
            np.c_[a, b, b + count, c + count],
            np.c_[a, a + count, b + count, c + count],
        ]
    tets = np.concatenate(cells)
    q = points[tets]
    det = np.einsum(
        "ij,ij->i", q[:, 1] - q[:, 0], np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 0])
    )
    tets[det < 0] = tets[det < 0][:, [1, 0, 2, 3]]
    return points, tets


def outer_faces(tets: np.ndarray) -> np.ndarray:
    """Return the outward oriented boundary triangles of positive tetrahedra."""
    faces = np.concatenate(
        [tets[:, p] for p in ([1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1])]
    )
    _, inverse, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    return np.asarray(faces[counts[inverse] == 1])


def pipe_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Structured tetrahedral pipe: a 121-point disk extruded into 24 layers.

    Regions are 0 wall, 1 inlet (z = 0) and 2 outlet (z = LENGTH).
    """
    xy = disk(RADIUS, 5)
    points, tets = extrude(xy, np.sort(Delaunay(xy).simplices, axis=1), LENGTH, 24)
    faces = outer_faces(tets)
    z = points[faces, 2]
    regions = np.zeros(len(faces), dtype=np.int64)
    regions[np.all(z < 1e-12, axis=1)] = 1
    regions[np.all(z > LENGTH - 1e-12, axis=1)] = 2
    return points, tets, faces, regions


def steady_pipe(
    precision: str = "float64", moving: bool = False
) -> tuple[WarpFlowNS, float, list[dict[str, Any]]]:
    """Run 25 steps of viscous pipe flow (Re about 1) against a resistance."""
    points, tets, faces, regions = pipe_mesh()
    flow = 0.01 * np.pi * RADIUS**2
    solver = WarpFlowNS(
        points,
        tets,
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(1e9, 0.0, 1.0, 0.0)},
        dt=0.05,
        viscosity=VISCOSITY,
        tolerance=TOLERANCES[precision],
        precision=precision,
    )
    if moving:
        shift = np.tile([0.0005, -0.0002, 0.0], (len(points), 1))
        solver.move(shift, np.zeros_like(shift))
    return solver, flow, [solver.step(flow) for _ in range(25)]


def poiseuille_errors(solver: WarpFlowNS, flow: float) -> tuple[float, float]:
    """Relative errors of the mid-pipe velocity profile and the pressure gradient."""
    velocity, pressure, points = solver.velocity(), solver.pressure(), solver.points
    area = -solver.port_flux[1][:, 2].sum()
    middle = np.abs(solver.dof_points[:, 2] - LENGTH / 2) < 1e-9
    radial = np.sum(solver.dof_points[middle, :2] ** 2, axis=1)
    expected = 2 * flow / area * (1 - radial / RADIUS**2)
    profile = np.linalg.norm(velocity[middle, 2] - expected) / np.linalg.norm(expected)
    bulk = (points[:, 2] > LENGTH / 4) & (points[:, 2] < 3 * LENGTH / 4)
    gradient = -np.polyfit(points[bulk, 2], pressure[bulk], 1)[0]
    poiseuille = 8 * VISCOSITY * flow / (np.pi * RADIUS**4)
    return float(profile), float(abs(gradient / poiseuille - 1))


def test_default_precision_is_float32() -> None:
    """The solver runs in float32 unless float64 is requested."""
    parameters = inspect.signature(WarpFlowNS.__init__).parameters
    assert parameters["precision"].default == "float32"


@pytest.mark.requires_gpu
def test_solver_poiseuille_pipe() -> None:
    """Steady flow matches Poiseuille; outlet pressure and wall shear are exact."""
    require_cudss()
    solver, flow, results = steady_pipe()
    try:
        assert max(r["residual"] for r in results) <= TOLERANCES["float64"]
        profile, gradient = poiseuille_errors(solver, flow)
        assert profile < 0.02 and gradient < 0.03
        outlet = solver.points[:, 2] > LENGTH - 1e-12
        assert abs(solver.pressure()[outlet].mean() / (1e9 * flow) - 1) < 0.01
        z = solver.dof_points[:, 2]
        third = (z > LENGTH / 3) & (z < 2 * LENGTH / 3)
        shear = 4 * flow / (np.pi * RADIUS**3) * VISCOSITY * 2 * np.pi * RADIUS
        force = solver.wall_force()[third, 2].sum()
        assert abs(force / (shear * LENGTH / 3) - 1) < 0.06
    finally:
        solver.close()


@pytest.mark.requires_gpu
def test_precisions_match_poiseuille() -> None:
    """Float32 reproduces Poiseuille flow and agrees with float64."""
    require_cudss()
    fields = {}
    for precision in ("float64", "float32"):
        solver, flow, results = steady_pipe(precision)
        try:
            profile, gradient = poiseuille_errors(solver, flow)
            fields[precision] = (solver.velocity(), solver.pressure())
        finally:
            solver.close()
        iterations = [r["iterations"] for r in results]
        print(
            f"{precision}: profile error {profile:.2e}, gradient error "
            f"{gradient:.2e}, GMRES {np.mean(iterations):.0f} (max {max(iterations)})"
        )
        assert all(field.dtype == np.float64 for field in fields[precision])
        assert max(r["residual"] for r in results) <= TOLERANCES[precision]
        assert profile < 0.02 and gradient < 0.03
        net = max(abs(sum(r["flows_m3_s"].values())) for r in results)
        assert net < 1e-5 * flow
    for single, double in zip(fields["float32"], fields["float64"]):
        assert np.linalg.norm(single - double) / np.linalg.norm(double) < 1e-4


@pytest.mark.requires_gpu
def test_solver_at_rest_stays_at_rest() -> None:
    """No inflow, a still wall and an empty Windkessel give zero, not an error."""
    require_cudss()
    points, tets, faces, regions = pipe_mesh()
    solver = WarpFlowNS(
        points,
        tets,
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(0.0, 0.0, 1.0, 0.0)},
        dt=0.05,
        viscosity=VISCOSITY,
        precision="float64",
    )
    try:
        assert solver.step(0.0)["residual"] == 0
        assert not solver.velocity().any() and not solver.pressure().any()
    finally:
        solver.close()


@pytest.mark.requires_gpu
def test_solver_moving_mesh_translation() -> None:
    """A rigidly translated deformable mesh reproduces the fixed-mesh solution."""
    require_cudss()
    fixed = steady_pipe()[0]
    moved = steady_pipe(moving=True)[0]
    try:
        scale = np.abs(fixed.velocity()).max()
        np.testing.assert_allclose(
            moved.velocity(), fixed.velocity(), rtol=0, atol=1e-6 * scale
        )
        np.testing.assert_allclose(moved.pressure(), fixed.pressure(), rtol=1e-6)
    finally:
        fixed.close()
        moved.close()


@pytest.mark.requires_gpu
def test_backflow_uses_flux_relative_to_mesh() -> None:
    """Backflow stabilization acts on ``u - w``: none when the fluid moves with the mesh."""
    require_cudss()
    points, tets, faces, regions = pipe_mesh()
    solver = WarpFlowNS(
        points,
        tets,
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(1e9, 0.0, 1.0, 0.0)},
        dt=0.05,
        viscosity=VISCOSITY,
        precision="float64",
    )
    try:
        # Uniform fields need no reordering into Warp's node order.
        fluid = np.array([0.003, -0.002, 0.01])
        solver.u_field.dof_values.assign(
            np.tile(fluid / WarpFlowNS.SPEED, (len(solver.dof_points), 1))
        )

        def stabilization(mesh_velocity: np.ndarray) -> float:
            """Sum of |entries| of the assembled backflow matrix."""
            solver.move(np.zeros_like(points), np.tile(mesh_velocity, (len(points), 1)))
            matrix = fem.integrate(
                backflow_form,
                fields={
                    "previous": solver.u_field.trace(),
                    "mesh": solver.w_field.trace(),
                    "u": solver.side_trial,
                    "v": solver.side_test,
                },
                values={"beta": wp.float64(1.0)},
                output_dtype=solver.scalar,
            )
            # nnz is only an upper bound; the row offsets count the stored blocks.
            count = int(matrix.offsets.numpy()[-1])
            return float(np.abs(matrix.values.numpy()[:count]).sum())

        still = stabilization(0 * fluid)
        assert still > 0
        assert stabilization(fluid) == 0
        assert stabilization(0.5 * fluid) == pytest.approx(0.5 * still, rel=1e-12)
    finally:
        solver.close()


@pytest.mark.requires_gpu
def test_solver_womersley_pipe() -> None:
    """Oscillatory flow at Womersley number 4 matches the analytic profile."""
    require_cudss()
    points, tets, faces, regions = pipe_mesh()
    density, viscosity, alpha, gradient, steps = 1060.0, 0.004, 4.0, 50.0, 40
    omega = alpha**2 * viscosity / (density * RADIUS**2)
    period = 2 * np.pi / omega
    argument = np.asarray(1j**1.5 * alpha)
    amplitude = (
        np.pi
        * RADIUS**2
        * gradient
        / (1j * omega * density)
        * (1 - 2 * jv(1, argument) / (argument * jv(0, argument)))
    )
    solver = WarpFlowNS(
        points,
        tets,
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(0.0, 0.0, 1.0, 0.0)},
        dt=period / steps,
        density=density,
        viscosity=viscosity,
    )
    middle = np.abs(solver.dof_points[:, 2] - LENGTH / 2) < 1e-9
    samples, times = [], []
    try:
        for index in range(3 * steps):
            time = (index + 1) * period / steps
            solver.step(float(np.real(amplitude * np.exp(1j * omega * time))))
            if index >= 2 * steps:
                samples.append(solver.velocity()[middle, 2])
                times.append(time)
    finally:
        solver.close()
    phase = omega * np.asarray(times)
    coefficients = np.linalg.lstsq(
        np.c_[np.cos(phase), np.sin(phase)], np.asarray(samples), rcond=None
    )[0]
    observed = coefficients[0] - 1j * coefficients[1]
    radial = np.linalg.norm(solver.dof_points[middle, :2], axis=1)
    reference = (
        gradient
        / (1j * omega * density)
        * (1 - jv(0, argument * radial / RADIUS) / jv(0, argument))
    )
    active = np.abs(reference) > 0.1 * np.abs(reference).max()
    difference = observed[active] - reference[active]
    assert np.linalg.norm(difference) / np.linalg.norm(reference[active]) < 0.05
    angles = np.angle(observed[active] / reference[active], deg=True)
    assert np.abs(angles).max() < 5


def carried_vortex(
    time_order: int, dt: float, size: float = 0.001, time: float = 0.032
) -> float:
    """Return the relative velocity error of a vortex that a uniform flow carries.

    A Gaussian vortex of 2.5 mm radius and 0.2 m/s in a flow of 0.4 m/s is an exact
    solution. The walls and the inlet of the box have the exact velocity.
    """
    speed, spin, radius, start = 0.4, 0.2, 0.0025, 0.008
    nu, height, depth = 0.004 / 1060, 0.016, 0.006
    cells = [round(side / size) for side in (2 * start + speed * time, height, depth)]
    x, y = np.meshgrid(*(np.arange(n + 1) * size for n in cells[:2]), indexing="ij")
    xy = np.column_stack([x.ravel(), y.ravel() - height / 2])
    corner = np.arange(len(xy)).reshape(x.shape)
    a, b = corner[:-1, :-1].ravel(), corner[1:, :-1].ravel()
    c, d = corner[:-1, 1:].ravel(), corner[1:, 1:].ravel()
    triangles = np.concatenate([np.c_[a, b, d], np.c_[a, c, d]])
    points, tets = extrude(xy, triangles, depth, cells[2])
    faces = outer_faces(tets)
    x = points[faces, 0]
    regions = np.zeros(len(faces), dtype=np.int64)
    regions[np.all(x < 1e-9, axis=1)] = 1
    regions[np.all(x > points[:, 0].max() - 1e-9, axis=1)] = 2
    solver = WarpFlowNS(
        points,
        tets,
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(0.0, 0.0, 1.0, 0.0)},
        dt=dt,
        time_order=time_order,
    )
    uniform = np.array([speed, 0.0, 0.0])

    def exact(t: float) -> np.ndarray:
        """Return the velocity at the P2 nodes; the vortex decays by viscosity."""
        dx = solver.dof_points[:, 0] - (start + speed * t)
        dy, spread = solver.dof_points[:, 1], radius**2 + 4 * nu * t
        turn = spin * np.sqrt(2 * np.e) / radius * (radius**2 / spread) ** 2
        turn = turn * np.exp(-(dx**2 + dy**2) / spread)
        return np.column_stack([speed - turn * dy, turn * dx, 0 * dx])

    try:
        inlet = np.unique(solver.face_dofs[regions == 1])
        solver.reset(exact(0.0), previous_velocity=exact(-dt))
        for index in range(1, round(time / dt) + 1):
            velocity = exact(index * dt)
            solver.inlet_shape = np.zeros_like(velocity)
            solver.inlet_shape[inlet] = velocity[inlet]
            assert solver.step(1.0, velocity)["residual"] <= solver.tolerance
        middle = np.abs(solver.dof_points[:, 2] - depth / 2) < 1e-9
        error = np.linalg.norm((solver.velocity() - velocity)[middle])
        return float(error / np.linalg.norm((velocity - uniform)[middle]))
    finally:
        solver.close()


@pytest.mark.requires_gpu
def test_second_order_scheme_carries_a_vortex() -> None:
    """The error is smaller and falls faster with the step than at first order."""
    require_cudss()
    first = [carried_vortex(1, dt) for dt in (0.002, 0.001)]
    second = [carried_vortex(2, dt) for dt in (0.002, 0.001)]
    print(f"first order {first}, second order {second}")
    # Elements of 1 mm leave an error that no step removes, so not quite 4.
    assert first[0] < 2 * first[1]
    assert second[0] > 2.5 * second[1]
    assert second[1] < first[1] / 3


@pytest.mark.skipif(
    importlib.util.find_spec("netgen") is None,
    reason="netgen extra (netgen-mesher) not installed",
)
@pytest.mark.requires_gpu
def test_slow_flow_past_a_sphere_in_a_pipe() -> None:
    """The force on a sphere of half the pipe's diameter has the known wall factor.

    Haberman and Sayre (1958) give 4.97 times the drag 3 pi mu d U of a sphere in
    unbounded fluid, with U the undisturbed speed on the axis.
    """
    require_cudss()
    pipe = pv.Cylinder(
        center=(0, 0, LENGTH / 2),
        direction=(0, 0, 1),
        radius=RADIUS,
        height=LENGTH,
        resolution=64,
    )
    pipe = pipe.triangulate().clean()
    pipe = pipe.compute_normals(auto_orient_normals=True, point_normals=False)
    ball = pv.Icosphere(radius=RADIUS / 2, center=(0, 0, LENGTH / 2), nsub=3)
    surface = pv.PolyData.from_regular_faces(
        np.vstack([pipe.points, ball.points]) * 1e3,
        np.vstack([pipe.regular_faces, ball.regular_faces[:, ::-1] + pipe.n_points]),
    )
    size = np.column_stack([np.asarray(ball.points) * 1e3, np.full(ball.n_points, 0.2)])
    tools = ProcessVolumetricMesh()
    mesh = tools.fill_surface_netgen(surface, 0.7, size)
    points, tets = tools.tetrahedra_arrays(mesh)
    points *= 1e-3
    faces = tools.boundary_faces(tets)

    bodies = pv.PolyData.from_regular_faces(points, faces).connectivity()
    body = np.asarray(bodies.cell_data["RegionId"])
    assert set(body.tolist()) == {0, 1}
    distance = np.linalg.norm(points[faces] - [0, 0, LENGTH / 2], axis=2).max(axis=1)
    on_ball = body == body[np.argmin(distance)]
    assert distance[on_ball].max() < 1.01 * RADIUS / 2
    corners = points[faces[on_ball]]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(normals, axis=1).sum() / 2
    assert area == pytest.approx(np.pi * RADIUS**2, rel=0.02)

    z = points[faces, 2]
    regions = np.zeros(len(faces), dtype=np.int64)
    regions[np.all(z < 1e-9, axis=1)] = 1
    regions[np.all(z > LENGTH - 1e-9, axis=1)] = 2
    solver = WarpFlowNS(
        points,
        tets,
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(1e9, 0.0, 1.0, 0.0)},
        dt=0.05,
        viscosity=VISCOSITY,
        tolerance=TOLERANCES["float32"],
        time_order=2,
    )
    speed = 0.0005
    try:
        for _ in range(12):
            solver.step(speed * np.pi * RADIUS**2)
        force = solver.wall_force()[np.unique(solver.face_dofs[on_ball])].sum(axis=0)
    finally:
        solver.close()
    factor = force[2] / (3 * np.pi * VISCOSITY * RADIUS * 2 * speed)
    print(f"{len(tets)} tetrahedra, wall factor {factor:.3f}")
    assert factor == pytest.approx(4.97, rel=0.03)


@pytest.mark.requires_gpu
@pytest.mark.parametrize("time_order", [1, 2])
def test_a_restored_state_repeats_the_flow(time_order: int) -> None:
    """The steps after a restore, and after an equal reset, are those of before."""
    require_cudss()
    points, tets, faces, regions = pipe_mesh()
    solver = WarpFlowNS(
        points,
        tets,
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(1e8, 1e9, 1e-10, 50.0)},
        dt=0.01,
        precision="float64",
        time_order=time_order,
    )
    inflow = 0.05 * np.pi * RADIUS**2

    def run(start: int) -> list[np.ndarray]:
        """Step three times with an inflow that rises."""
        for index in range(start, start + 3):
            pressure = solver.step(inflow * index)["pressures_pa"][2]
        return [solver.velocity(), solver.pressure(), np.array(pressure)]

    try:
        run(0)
        before = solver.velocity()
        solver.step(inflow * 3)
        state = solver.state()
        fields = solver.velocity(), solver.pressure(), before
        expected = run(4)
        solver.restore(state)
        restored = run(4)
        solver.reset(*fields)
        solver.outlets[2].pressure = state["outlets"][2]
        # The GPU adds in no fixed order, so equal steps differ by rounding.
        for again in (restored, run(4)):
            for value, wanted in zip(again, expected):
                limit = 1e-9 * np.max(np.abs(wanted))
                np.testing.assert_allclose(value, wanted, rtol=0, atol=limit)
    finally:
        solver.close()


@pytest.mark.requires_gpu
def test_second_order_scheme_refuses_a_moving_mesh() -> None:
    """Only the first-order scheme can move the mesh, and there is no third order."""
    require_cudss()
    points, tets, faces, regions = pipe_mesh()

    def solver(time_order: int) -> WarpFlowNS:
        """Return a solver of the pipe."""
        return WarpFlowNS(
            points,
            tets,
            faces,
            regions,
            inlet_region=1,
            outlets={2: Windkessel(1e9, 0.0, 1.0, 0.0)},
            dt=0.05,
            time_order=time_order,
        )

    with pytest.raises(ValueError, match="time_order"):
        solver(3)
    second = solver(2)
    try:
        with pytest.raises(RuntimeError, match="first-order"):
            second.move(np.zeros_like(points), np.zeros_like(points))
    finally:
        second.close()
