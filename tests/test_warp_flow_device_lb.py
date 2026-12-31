"""Checks of a device inserted into a running lattice-Boltzmann flow."""

import numpy as np
import pytest
import pyvista as pv
import warp as wp

from monai_physio.process_flow_boundaries import Windkessel
from monai_physio.warp_flow_device_lb import WarpFlowDeviceLB
from monai_physio.warp_flow_lb import WarpFlowLB

from .test_warp_flow_lb import LENGTH, RADIUS, VISCOSITY, tube_solver, tube_surface

pytestmark = pytest.mark.requires_gpu

SPACING = 2e-4
MIDDLE = np.array([0.0, 0.0, LENGTH / 2])
#: Mean speed 0.01 m/s in the tube: a Reynolds number of about 1.
FLOW = 0.01 * np.pi * RADIUS**2


def sphere(diameter: float) -> tuple[np.ndarray, np.ndarray]:
    """Return points about the origin and outward faces of a sphere."""
    surface = pv.Icosphere(radius=diameter / 2, nsub=3)
    return np.asarray(surface.points, np.float64), np.asarray(surface.regular_faces)


def solver_at_rest(resistance: float = 1e9) -> WarpFlowLB:
    """Return the tube of the solver's tests, ten cells per sphere diameter."""
    return tube_solver(
        Windkessel(resistance, 0.0, 1.0, 0.0),
        dt=0.001,
        spacing=SPACING,
        sound_speed=1.0,
        viscosity=VISCOSITY,
    )


def launch(device: WarpFlowDeviceLB, flow: float) -> None:
    """Launch a time step, checking how far the surface of the device moves."""
    center, scale = device.center, device.scale
    device.launch(flow)
    if scale > 0:
        moved = np.linalg.norm(device.center - center)
        moved += abs(device.scale - scale) * device.radius
        assert moved <= device.MOTION * SPACING * (1 + 1e-9)


def place(device: WarpFlowDeviceLB, flow: float, limit: int = 200) -> int:
    """Launch until the device is placed, and return the number of launches."""
    for count in range(limit):
        if device.placed:
            return count
        launch(device, flow)
    raise AssertionError("The device did not arrive")


def test_device_links_and_flow_match_a_vessel_with_the_device_as_wall() -> None:
    """A lattice built around the sphere has the same links and the same flow."""
    center = MIDDLE + [3e-4, -2e-4, 1e-4]
    local, faces = sphere(0.002)
    live = solver_at_rest()
    device = WarpFlowDeviceLB(live, local, faces)
    device.set_target(center)
    place(device, 0.0)

    points, tube_faces, regions = tube_surface()
    merged = WarpFlowLB(
        np.vstack([points, local + center]),
        np.vstack([tube_faces, faces[:, ::-1] + len(points)]),
        np.append(regions, np.zeros(len(faces), dtype=np.int64)),
        inlet_region=1,
        outlets={2: Windkessel(1e9, 0.0, 1.0, 0.0)},
        dt=0.001,
        spacing=SPACING,
        sound_speed=1.0,
        smagorinsky=0.0,
        viscosity=VISCOSITY,
    )
    np.testing.assert_allclose(live.origin, merged.origin, atol=1e-9)
    grid = np.full(live.nodes.max(axis=0) + 1, -1)
    grid[tuple(live.nodes.T)] = np.arange(live.n)
    match = grid[tuple(merged.nodes.T)]
    fluid = live.fluid_nodes()
    assert match.min() >= 0
    assert fluid[match].all()
    assert fluid.sum() == merged.n < live.n
    cut = merged.neighbor.numpy()[1:] < 0
    np.testing.assert_array_equal(live.neighbor.numpy()[1:, match] < 0, cut)
    np.testing.assert_allclose(
        live.fraction.numpy()[1:, match][cut],
        merged.fraction.numpy()[1:][cut],
        atol=2e-3,
    )

    for index in range(50):
        flow = FLOW * min(1.0, (index + 1) / 30)
        device.launch(flow)
        merged.launch(flow)
    device.sync()
    merged.sync()
    velocity = merged.velocity()
    error = np.linalg.norm(live.velocity()[match] - velocity)
    assert error < 1e-3 * np.linalg.norm(velocity)
    # The sphere of the merged surface feels the same force, as a part of the wall.
    force = merged.wall_force(np.arange(len(tube_faces), len(merged.surface_faces)))
    assert force[2] > 0
    np.testing.assert_allclose(device.force(), force, atol=1e-3 * force[2])
    # And the tube's wall the same force in both, without that on the device.
    wall = np.flatnonzero(live.face_slot.numpy() < 0)
    np.testing.assert_allclose(
        live.wall_force(wall), merged.wall_force(wall), atol=1e-3 * force[2]
    )
    with pytest.raises(ValueError, match="belong to the wall"):
        merged.wall_force(np.arange(len(merged.surface_faces)))
    live.close()
    merged.close()


def test_drag_of_a_sphere_in_a_tube_matches_haberman_and_sayre() -> None:
    """The steady creeping drag has the wall factor of a sphere on the axis.

    Haberman and Sayre (1958) give the drag over ``3 pi mu d U``, with U the
    undisturbed speed on the axis: 4.97 for half the tube's diameter.
    """
    diameter, mean_speed = 0.002, 0.0005
    ratio = diameter / (2 * RADIUS)
    expected = (1 - 2 / 3 * ratio**2 - 0.20217 * ratio**5) / (
        1 - 2.1050 * ratio + 2.0865 * ratio**3 - 1.7068 * ratio**5 + 0.72603 * ratio**6
    )
    solver = tube_solver(
        Windkessel(1e9, 0.0, 1.0, 0.0),
        dt=0.01,
        spacing=diameter / 10,
        sound_speed=0.6,
        viscosity=VISCOSITY,
    )
    device = WarpFlowDeviceLB(solver, *sphere(diameter))
    device.set_target(MIDDLE)
    inflow, outflow = mean_speed * np.pi * RADIUS**2, 0.0
    for _ in range(3000):
        for _ in range(10):
            device.launch(inflow)
        outflow = device.sync()["flows_m3_s"][2]
        if abs(outflow / inflow - 1) < 1e-3:
            break
    assert outflow == pytest.approx(inflow, rel=1e-3)
    force = device.force()
    factor = force[2] / (3 * np.pi * VISCOSITY * diameter * 2 * mean_speed)
    assert factor == pytest.approx(expected, rel=0.1)
    assert np.abs(force[:2]).max() < 0.01 * force[2]
    solver.close()


def test_a_removed_device_leaves_the_vessel_and_its_flow_as_they_were() -> None:
    """Insertion, a drag, a jump and removal conserve mass and restore the links."""
    # The lattice fills through this outlet in 2 ms, so the flow settles in the
    # 0.1 s that viscosity takes across the tube.
    solver = solver_at_rest(resistance=1e7)
    device = WarpFlowDeviceLB(solver, *sphere(0.002))
    for _ in range(300):
        device.launch(FLOW)
    assert device.sync()["residual"] < 1e-3
    assert solver.step(FLOW)["flows_m3_s"][2] == pytest.approx(FLOW, rel=1e-3)
    before = solver.velocity()
    links = [
        array.numpy().copy()
        for array in (solver.neighbor, solver.interpolated, solver.fluid_flag)
    ]

    for center in (MIDDLE, MIDDLE + [0, 0, 0.0015], MIDDLE - [0, 0, 0.004]):
        device.set_target(center)
        # 11 steps to grow, and for the jump 11 to shrink: not 55 to move there.
        assert place(device, FLOW) <= 22
        step = device.sync()
        assert step["residual"] < 1e-3
        assert (~solver.fluid_nodes()).sum() == pytest.approx(
            np.pi / 6 * 0.002**3 / SPACING**3, rel=0.1
        )
    assert np.abs(solver.velocity() - before).max() > 0.1 * before.max()
    device.set_target(None)
    place(device, FLOW)
    for _ in range(300):
        device.launch(FLOW)
    assert device.sync()["residual"] < 1e-3

    for array, expected in zip(
        (solver.neighbor, solver.interpolated, solver.fluid_flag), links, strict=True
    ):
        np.testing.assert_array_equal(array.numpy(), expected)
    error = np.linalg.norm(solver.velocity() - before)
    assert error < 0.01 * np.linalg.norm(before)
    solver.close()


def test_a_flow_without_the_device_starts_from_one_with_it() -> None:
    """Where the device was, the blood starts at rest at the pressure beside it."""
    live, vessel = solver_at_rest(), solver_at_rest()
    device = WarpFlowDeviceLB(live, *sphere(0.002))
    device.set_target(MIDDLE)
    place(device, FLOW)
    for _ in range(50):
        device.launch(FLOW)
    device.sync()
    vessel.start_from(live)

    fluid = live.fluid_nodes()
    pressure, started = live.pressure(), vessel.pressure()
    np.testing.assert_allclose(started[fluid], pressure[fluid], rtol=1e-6)
    np.testing.assert_allclose(
        vessel.velocity()[fluid], live.velocity()[fluid], atol=1e-6 * 0.01
    )
    assert (~fluid).sum() > 300
    assert np.abs(vessel.velocity()[~fluid]).max() == 0.0
    near = np.linalg.norm(live.node_points - MIDDLE, axis=1) < 0.0013
    beside = pressure[fluid & near]
    assert started[~fluid].min() >= beside.min() * (1 - 1e-6)
    assert started[~fluid].max() <= beside.max() * (1 + 1e-6)
    assert vessel.step(FLOW)["residual"] < 1e-3
    live.close()
    vessel.close()


def test_size_changes_keep_to_the_sizes_and_places_asked_for() -> None:
    """A device shrinks before it moves, and grows on the move only if it fitted."""
    solver = solver_at_rest()
    device = WarpFlowDeviceLB(solver, *sphere(0.002))
    device.set_target(MIDDLE)
    place(device, 0.0)

    target = MIDDLE + [0.0, 0.0, 9e-4]
    device.set_target(target, 0.5)
    while device.scale > 0.5:
        device.launch(0.0)
        np.testing.assert_array_equal(device.center, MIDDLE)
    place(device, 0.0)

    # The larger size was asked for at the new place only.
    device.set_target(MIDDLE, 1.0)
    while not np.array_equal(device.center, MIDDLE):
        assert device.scale == 0.5
        device.launch(0.0)
    place(device, 0.0)

    # A drag as fast as the device can move, from its insertion on, lets it grow.
    device.set_target(None)
    place(device, 0.0)
    for index in range(40):
        device.set_target(MIDDLE + [0.0, 0.0, 1e-4 * index])
        launch(device, 0.0)
    assert device.scale == 1.0
    assert not device.placed

    # So does one that reaches every target of a slow drag just in time.
    place(device, 0.0)
    device.set_target(device.center, 0.5)
    place(device, 0.0)
    for _ in range(30):
        device.set_target(device.center - [0.0, 0.0, 0.4 * SPACING], 1.0)
        launch(device, 0.0)
    assert device.scale == 1.0
    device.sync()
    solver.close()


def test_restore_drops_the_device_and_queued_steps() -> None:
    """A restored flow continues exactly as from its state without a device."""
    solver = solver_at_rest()
    device = WarpFlowDeviceLB(solver, *sphere(0.002))
    for _ in range(20):
        device.launch(FLOW)
    device.sync()
    state = solver.state()
    for _ in range(10):
        device.launch(FLOW)
    device.sync()
    expected = solver.velocity()

    device.set_target(MIDDLE)
    for _ in range(15):
        device.launch(FLOW)
    device.restore(state)
    assert device.placed
    assert device.scale == 0.0
    for _ in range(10):
        device.launch(FLOW)
    assert device.sync()["residual"] < 1e-3
    np.testing.assert_array_equal(solver.velocity(), expected)
    solver.close()


def test_rejects_an_open_or_inverted_surface_and_a_moving_wall() -> None:
    """The surface must enclose a volume and the vessel must be rigid."""
    points, faces = sphere(0.002)
    solver = solver_at_rest()
    with pytest.raises(ValueError, match="face outward"):
        WarpFlowDeviceLB(solver, points, faces[:, ::-1])
    device = WarpFlowDeviceLB(solver, points, faces)
    with pytest.raises(ValueError, match="scale"):
        device.set_target(MIDDLE, 0.0)
    solver.close()
    wide = tube_solver(
        Windkessel(1e9, 0.0, 1.0, 0.0),
        dt=0.001,
        spacing=4e-4,
        sound_speed=1.0,
        viscosity=VISCOSITY,
        margin=4e-4,
    )
    with pytest.raises(ValueError, match="margin"):
        WarpFlowDeviceLB(wide, points, faces)
    wide.close()
    wp.synchronize()
