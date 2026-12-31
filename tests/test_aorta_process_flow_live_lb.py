"""Tests for AortaProcessFlowLiveLB on a synthetic aortic arch.

Requires the ``[aorta]`` extra (``monai-physio[aorta]``).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pyvista as pv

pytest.importorskip("skimage")

from monai_physio.aorta import (
    AortaFlowParameters,
    AortaProcessFlow,
    AortaProcessFlowLiveLB,
    AortaProcessGeometry,
    AortaVisualizeFlowLB,
    AortaWorkflowSimulateFlow1DNS,
    AortaWorkflowSimulateFlow3DLB,
    AortaWorkflowSimulateFlow3DNS,
    AortaWorkflowSimulateFlowFSILB,
    AortaWorkflowSimulateFlowFSINS,
)
from monai_physio.process_flow_boundaries import ProcessFlowBoundaries
from monai_physio.view.process_flow_tracers import ProcessFlowTracers

from .test_aorta_process_geometry import AORTA, BRANCH, arch_labelmap
from .test_aorta_workflow_simulate_flow_3d_lb import inflow_arguments

DT_S = 0.005
SPACING_MM = 0.5
DIAMETER_MM = 4.0
#: On the centerline of the distal leg, a straight part of the arch.
PLACE_MM = np.array([16.0, 0.0, 25.0])


def sphere(diameter_mm: float = DIAMETER_MM) -> tuple[np.ndarray, np.ndarray]:
    """Return points about the origin and outward faces of a sphere."""
    surface = pv.Icosphere(radius=diameter_mm / 2, nsub=3)
    return np.asarray(surface.points, np.float64), np.asarray(surface.regular_faces)


def lattice_workflow() -> AortaWorkflowSimulateFlow3DLB:
    """Return a workflow for two beats of the arch, calibrating its outlets."""
    workflow = AortaWorkflowSimulateFlow3DLB(AortaFlowParameters())
    workflow.set_beats(2)
    workflow.set_dt_s(DT_S)
    workflow.set_spacing_mm(SPACING_MM)
    return workflow


@pytest.fixture(scope="module")
def geometry() -> dict[str, Any]:
    """Geometry of the synthetic arch with one branch."""
    return AortaProcessGeometry().prepare(arch_labelmap(), (AORTA,), {"BCT": BRANCH})


@pytest.fixture(scope="module")
def session(geometry: dict[str, Any]) -> Iterator[AortaProcessFlowLiveLB]:
    """A live flow after one beat; :func:`live` resets it for every test."""
    session = AortaProcessFlowLiveLB()
    session.set_warm_beats(1)
    session.start(lattice_workflow(), **inflow_arguments(), geometry=geometry)
    yield session
    session.close()


@pytest.fixture
def live(session: AortaProcessFlowLiveLB) -> AortaProcessFlowLiveLB:
    """The warm flow with a sphere chosen and not placed."""
    session.reset()
    session.set_device(*sphere())
    return session


def advance_until_placed(live: AortaProcessFlowLiveLB) -> list[dict[str, Any]]:
    """Advance, by four time steps a time, until the device is placed."""
    steps = []
    while not (live.device is not None and live.device.placed):
        steps.append(live.advance(4))
        assert len(steps) < 50
    return steps


@pytest.mark.requires_gpu
def test_the_warm_flow_is_that_of_the_workflow(
    geometry: dict[str, Any], tmp_path: Path
) -> None:
    """A session opened from a USD file repeats the beats of the workflow."""
    result = lattice_workflow().process(geometry=geometry, **inflow_arguments())
    path = tmp_path / "aorta_flow.usd"
    AortaVisualizeFlowLB().save_flow_usd(result, str(path))
    live = AortaProcessFlowLiveLB()
    live.set_warm_beats(2)
    live.open(str(path))
    series = result["series"]
    assert live.phase == 0.0
    assert live.time_step_s == DT_S
    assert live.steps_per_beat * 3 == len(live.inflow_m3_s)
    assert live.solver is not None
    assert live.solver.spacing == pytest.approx(SPACING_MM * 1e-3)
    inflow = series["inlet_flow_m3_s"]
    repeated = np.resize(live.inflow_m3_s, len(inflow))
    np.testing.assert_allclose(repeated, inflow, atol=1e-9 * inflow.max())
    root = live.solver.weighted_pressure(live._root_nodes, live._root_weights)
    # The file has 32-bit points, so the detail of the flow differs a little.
    assert root == pytest.approx(series["root_pressure_pa"][-1], rel=0.02)
    live.close()


@pytest.mark.requires_gpu
def test_a_navier_stokes_run_starts_a_calibrated_lattice(
    geometry: dict[str, Any],
) -> None:
    """Its outlets are fitted again, to the pressures of the patient."""
    outlets = []
    for workflow in (
        AortaWorkflowSimulateFlow3DNS(AortaFlowParameters()),
        AortaWorkflowSimulateFlow3DLB(AortaFlowParameters()),
    ):
        live = AortaProcessFlowLiveLB()
        live.set_warm_beats(1)
        live.set_spacing_mm(1.0)
        live.start(workflow, **inflow_arguments(), geometry=geometry)
        assert live.solver is not None
        assert live.solver.spacing == pytest.approx(1e-3)
        outlets.append(
            {
                region: (o.proximal_resistance, o.distal_resistance, o.compliance)
                for region, o in live.solver.outlets.items()
            }
        )
        live.close()
    assert outlets[0] == outlets[1]
    first = AortaProcessFlow().windkessels(AortaFlowParameters(), ["distal", "bct"])
    assert sum(o[2] for o in outlets[0].values()) != pytest.approx(
        sum(o.compliance for o in first.values()), rel=0.01
    )


@pytest.mark.requires_gpu
def test_a_failed_start_leaves_no_session(geometry: dict[str, Any]) -> None:
    """Neither the diverged flow nor the one before it goes on; progress restarts."""
    fractions: list[float] = []
    live = AortaProcessFlowLiveLB()
    live.set_warm_beats(1)
    live.set_spacing_mm(1.0)
    inflow = inflow_arguments()
    live.set_progress_callback(lambda fraction, _: fractions.append(fraction))
    try:
        live.start(lattice_workflow(), **inflow, geometry=geometry)
        assert fractions[-1] == 1.0
        fractions.clear()
        inflow["inflow_m3_s"] = 40 * inflow["inflow_m3_s"]
        with pytest.raises(RuntimeError, match="diverged while warming up"):
            live.start(lattice_workflow(), **inflow, geometry=geometry)
        assert max(fractions) < 1.0
    finally:
        live.set_progress_callback(None)
    with pytest.raises(RuntimeError, match="open or start"):
        live.advance(1)
    with pytest.raises(RuntimeError, match="open or start"):
        live.reset()


@pytest.mark.requires_gpu
def test_the_phase_follows_an_inflow_that_does_not_fit_the_steps(
    geometry: dict[str, Any],
) -> None:
    """A period of 0.991 beats is still one beat, warm-up included."""
    beat_s = 60.0 / AortaFlowParameters().heart_rate_bpm
    inflow = inflow_arguments()["inflow_m3_s"]
    live = AortaProcessFlowLiveLB()
    live.set_warm_beats(3)
    live.set_spacing_mm(1.0)
    beats = round(len(inflow) * inflow_arguments()["inflow_interval_s"] / beat_s)
    live.start(
        lattice_workflow(),
        inflow_m3_s=inflow,
        inflow_interval_s=beat_s * (beats - 0.009) / len(inflow),
        geometry=geometry,
    )
    assert live._index == pytest.approx(3 * len(live.inflow_m3_s) / beats, abs=0.5)
    assert min(live.phase, 1 - live.phase) < 2 / len(live.inflow_m3_s) * beats
    live.close()


@pytest.mark.requires_gpu
def test_a_device_diverts_the_flow_and_leaves_it(live: AortaProcessFlowLiveLB) -> None:
    """The sphere is inserted, dragged and removed while the flow is conserved."""
    solver = live.solver
    assert solver is not None
    nodes = solver.n
    for center_mm in (PLACE_MM, PLACE_MM - [0.0, 0.0, 3.0]):
        live.place(center_mm)
        for step in advance_until_placed(live):
            assert step["residual"] < 1e-3
            assert not step["recovered"]
        covered = ~solver.fluid_nodes()
        assert covered.sum() == pytest.approx(
            np.pi / 6 * (DIAMETER_MM / SPACING_MM) ** 3, rel=0.1
        )
        center = solver.node_points[covered].mean(axis=0) * 1e3
        np.testing.assert_allclose(center, center_mm, atol=0.5 * SPACING_MM)
    live.remove()
    advance_until_placed(live)
    live.advance(4)
    assert solver.fluid_nodes().sum() == nodes


@pytest.mark.requires_gpu
def test_the_wall_with_the_device_covers_the_same_nodes(
    live: AortaProcessFlowLiveLB, geometry: dict[str, Any]
) -> None:
    """The reference geometry has the fluid nodes of the live flow."""
    points, faces = sphere()
    faces_before = geometry["surface"].n_cells
    merged = live.with_device(geometry, points + PLACE_MM, faces)
    assert geometry["surface"].n_cells == faces_before
    assert merged["surface"].n_cells == faces_before + len(faces)
    assert (merged["surface"].cell_data["Region"][faces_before:] == 0).all()
    live.place(PLACE_MM)
    advance_until_placed(live)
    reference = AortaProcessFlowLiveLB()
    reference.set_warm_beats(1)
    reference.start(lattice_workflow(), **inflow_arguments(), geometry=merged)
    assert live.solver is not None
    assert reference.solver is not None
    np.testing.assert_allclose(
        reference.solver.node_points,
        live.solver.node_points[live.solver.fluid_nodes()],
        atol=1e-9,
    )
    reference.close()


@pytest.mark.requires_gpu
def test_a_refined_session_continues_the_flow(live: AortaProcessFlowLiveLB) -> None:
    """It has the moment, the outlets and the device of the live flow."""
    solver = live.solver
    assert solver is not None
    live.place(PLACE_MM, 0.9)
    with pytest.raises(RuntimeError, match="until the device is placed"):
        live.refined(0.4)
    advance_until_placed(live)
    live.hold(True)
    before = live.advance(1)
    velocity = solver.velocity()
    finer = live.refined(0.4)
    try:
        assert finer.solver is not None
        assert finer.solver.spacing == pytest.approx(0.4e-3)
        assert finer.device is None
        assert (finer.held, finer.phase, finer.inlet_flow_m3_s) == (
            True,
            live.phase,
            live.inlet_flow_m3_s,
        )
        assert finer.solver.outlets == solver.outlets
        outlets = [outlet.pressure for outlet in finer.solver.outlets.values()]
        started = finer.solver.velocity()
        speed, live_speed = (
            np.linalg.norm(field, axis=1).mean()
            for field in (started, velocity[solver.fluid_nodes()])
        )
        assert speed == pytest.approx(live_speed, rel=0.05)
        distance_mm = np.linalg.norm(
            finer.solver.node_points * 1e3 - PLACE_MM, axis=1
        ).min()
        assert distance_mm == pytest.approx(0.45 * DIAMETER_MM, abs=0.2)
        root = finer.solver.weighted_pressure(finer._root_nodes, finer._root_weights)
        assert root == pytest.approx(before["root_pressure_pa"], rel=5e-3)

        first = finer.advance(5)
        assert first["residual"] < 1e-3
        assert not first["recovered"]
        # Held outlets keep their pressure, and a reset returns to the start.
        assert [
            outlet.pressure for outlet in finer.solver.outlets.values()
        ] == pytest.approx(outlets, rel=1e-6)
        assert not np.array_equal(finer.solver.velocity(), started)
        finer.reset()
        assert not finer.held
        assert finer.phase == live.phase
        np.testing.assert_array_equal(finer.solver.velocity(), started)
        np.testing.assert_array_equal(solver.velocity(), velocity)
        # A refined session can be refined again, with the device in its wall.
        coarser = finer.refined(0.8)
        assert coarser.phase == live.phase
        assert coarser.geometry["surface"].n_cells == finer.geometry["surface"].n_cells
        coarser.close()
    finally:
        finer.close()


@pytest.mark.requires_gpu
def test_reset_repeats_the_flow(live: AortaProcessFlowLiveLB) -> None:
    """After a device and a held phase, the warm flow continues as before."""
    assert live.solver is not None
    first = live.advance(10)
    velocity, phase = live.solver.velocity(), live.phase
    live.place(PLACE_MM)
    live.hold(True)
    live.advance(10)
    live.reset()
    assert not live.held
    second = live.advance(10)
    assert live.phase == phase
    np.testing.assert_array_equal(live.solver.velocity(), velocity)
    assert second["root_pressure_pa"] == first["root_pressure_pa"]


@pytest.mark.requires_gpu
def test_a_held_phase_keeps_its_inflow_and_pressure(
    live: AortaProcessFlowLiveLB,
) -> None:
    """At peak inflow the pressure settles; it would climb behind free outlets."""
    live.advance(int(np.argmax(live.inflow_m3_s)) + 1)
    peak, phase = live.inlet_flow_m3_s, live.phase
    assert peak == pytest.approx(live.inflow_m3_s.max())
    live.hold(True)
    settled = live.advance(100)["root_pressure_pa"]
    later = live.advance(200)
    assert (live.inlet_flow_m3_s, live.phase) == (peak, phase)
    mmhg = ProcessFlowBoundaries.MMHG_PA
    assert later["root_pressure_pa"] / mmhg == pytest.approx(settled / mmhg, abs=3)
    outflow = later["flows_m3_s"]
    root = live.geometry["ports"]["root"]["label_id"]
    leaving = sum(flow for region, flow in outflow.items() if region != root)
    assert leaving == pytest.approx(peak, rel=0.02)
    live.hold(False)
    live.advance(1)
    assert live.phase > phase


@pytest.mark.requires_gpu
def test_placement_is_refused_near_walls_and_ports(
    live: AortaProcessFlowLiveLB,
) -> None:
    """The limits name what is wrong, and a refused place changes nothing."""
    assert live.placement_problem(PLACE_MM) is None
    line = live.geometry["centerline"]
    arc = line.point_data["arc_length_mm"]
    np.testing.assert_allclose(live.centerline_point_mm(arc[5]), line.points[5])
    problems = {
        "outside the vessel": (np.array([0.0, 0.0, 10.0]), 1.0),
        "from the wall": (PLACE_MM + [2.0, 0.0, 0.0], 1.0),
        "wider than": (PLACE_MM, 1.95),
        "from a port": (live.centerline_point_mm(arc[-1] - 5.0), 1.0),
    }
    for text, (center_mm, scale) in problems.items():
        problem = live.placement_problem(center_mm, scale)
        assert problem is not None
        assert text in problem
    live.place(PLACE_MM)
    with pytest.raises(ValueError, match="from the wall"):
        live.place(PLACE_MM + [2.0, 0.0, 0.0])
    advance_until_placed(live)
    assert live.device is not None
    np.testing.assert_allclose(live.device.center * 1e3, PLACE_MM)
    with pytest.raises(RuntimeError, match="Remove the last device"):
        live.set_device(*sphere(3.0))


@pytest.mark.requires_gpu
def test_a_free_place_is_found_near_the_middle(live: AortaProcessFlowLiveLB) -> None:
    """It is on the centerline, and there is none for a device that is too wide."""
    center_mm = live.free_place_mm()
    assert center_mm is not None
    assert live.placement_problem(center_mm) is None
    line = live.geometry["centerline"]
    arcs = np.asarray(line.point_data["arc_length_mm"])
    nearest = np.linalg.norm(np.asarray(line.points) - center_mm, axis=1).argmin()
    assert abs(arcs[nearest] - arcs[-1] / 2) < arcs[-1] / 4
    assert live.free_place_mm(5.0) is None


@pytest.mark.requires_gpu
def test_a_diverged_flow_is_reset(live: AortaProcessFlowLiveLB) -> None:
    """A value that is not finite brings back the warm flow without a device."""
    assert live.solver is not None
    assert live.device is not None
    live.place(PLACE_MM)
    advance_until_placed(live)
    populations = live.solver.populations[0].numpy()
    populations[:, : live.solver.n // 2] = np.nan
    live.solver.populations[0].assign(populations)
    step = live.advance(2)
    assert step["recovered"]
    assert np.isfinite(step["root_pressure_pa"])
    assert live.device.scale == 0.0
    assert live.solver.fluid_nodes().all()
    assert not live.advance(2)["recovered"]


@pytest.mark.requires_gpu
def test_tracers_follow_every_time_step_around_the_device(
    live: AortaProcessFlowLiveLB,
) -> None:
    """Tracers moved after each launch stay in the blood, outside the sphere."""
    solver = live.solver
    assert solver is not None
    live.place(PLACE_MM)
    advance_until_placed(live)
    tracers = ProcessFlowTracers(tuple(solver.origin), solver.spacing)
    dimensions = tuple(int(n) for n in solver.nodes.max(axis=0) + 1)
    rng = np.random.default_rng(3)
    fluid = solver.node_points[solver.fluid_nodes()].astype(np.float32)
    seeds = tracers.seeds(rng.choice(fluid, 5000, replace=False))
    positions = tracers.seeds(rng.choice(fluid, 5000, replace=False))
    calls: list[int] = []

    def follow() -> None:
        tracers.load_lattice(
            solver.node_index,
            solver.fluid_flag,
            solver.u,
            solver.speed_unit,
            dimensions,  # type: ignore[arg-type]
        )
        tracers.advect(positions, seeds, solver.dt, len(calls))
        calls.append(1)

    before = positions.numpy().copy()
    live.advance(60, follow)
    assert len(calls) == 60
    after = positions.numpy()
    assert np.linalg.norm(after - before, axis=1).max() > 5e-3
    distance_mm = np.linalg.norm(after * 1e3 - PLACE_MM, axis=1)
    assert distance_mm.min() > DIAMETER_MM / 2 - SPACING_MM


def test_other_flows_and_settings_are_rejected() -> None:
    """Only rigid 3D runs start a live flow, and it must be started first."""
    live = AortaProcessFlowLiveLB()
    for workflow in (
        AortaWorkflowSimulateFlow1DNS(),
        AortaWorkflowSimulateFlowFSILB(),
        AortaWorkflowSimulateFlowFSINS(),
    ):
        with pytest.raises(TypeError, match=type(workflow).__name__):
            live.start(workflow, **inflow_arguments(), geometry={})
    with pytest.raises(RuntimeError, match="open or start"):
        live.advance(1)
    with pytest.raises(RuntimeError, match="open or start"):
        live.refined(0.5)
    with pytest.raises(ValueError, match="warm_beats"):
        live.set_warm_beats(0)
    with pytest.raises(ValueError, match="spacing_mm"):
        live.set_spacing_mm(0.0)
