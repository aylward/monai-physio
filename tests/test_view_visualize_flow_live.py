"""Tests of VisualizeFlowLive, its panel and handle and the viewer's --live option.

The flow is that of the synthetic arch of the tests of AortaProcessFlowLiveLB.
Requires the ``[aorta]`` extra (``monai-physio[aorta]``).
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest
import pyvista as pv
import warp as wp
from PIL import Image
from pxr import Usd

pytest.importorskip("skimage")

from monai_physio.aorta import (
    AortaProcessFlowLiveLB,
    AortaProcessGeometry,
    AortaVisualizeFlowLB,
)
from monai_physio.convert_fields_to_usd import ConvertFieldsToUSD
from monai_physio.convert_image_to_usd import ConvertImageToUSD
from monai_physio.view import VisualizeFlowLive, visualize_flow_live
from monai_physio.view.panels import ViewerPanels
from monai_physio.view.process_usd_source import ProcessUSDSource
from monai_physio.view.visualize_image_usd import VisualizeImageUSD
from monai_physio.view.visualize_usd import VisualizeUSD

from .test_aorta_process_flow_live_lb import (
    DIAMETER_MM,
    PLACE_MM,
    SPACING_MM,
    lattice_workflow,
    sphere,
)
from .test_aorta_process_geometry import AORTA, BRANCH, arch_labelmap
from .test_aorta_workflow_simulate_flow_3d_lb import inflow_arguments
from .test_convert_image_to_usd import _image, _voxels
from .test_view_panels import _Imgui
from .test_view_visualize_arrays import _Overlay
from .test_view_visualize_flow_usd import _Recorder, write_flow_stage

pytestmark = pytest.mark.requires_gpu

PLACE_M = 1e-3 * PLACE_MM


@pytest.fixture(scope="module")
def arch_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The USD file of two beats of the arch on a 1 mm lattice."""
    workflow = lattice_workflow()
    workflow.set_spacing_mm(1.0)
    geometry = AortaProcessGeometry().prepare(
        arch_labelmap(), (AORTA,), {"BCT": BRANCH}
    )
    result = workflow.process(geometry=geometry, **inflow_arguments())
    path = tmp_path_factory.mktemp("arch") / "aorta_flow.usd"
    AortaVisualizeFlowLB().save_flow_usd(result, str(path))
    return path


@pytest.fixture(scope="module")
def session(arch_file: Path) -> Iterator[AortaProcessFlowLiveLB]:
    """The flow of the file on a finer lattice, after one beat."""
    session = AortaProcessFlowLiveLB()
    session.set_warm_beats(1)
    session.set_spacing_mm(SPACING_MM)
    session.open(str(arch_file))
    yield session
    session.close()


@pytest.fixture
def shown(session: AortaProcessFlowLiveLB, arch_file: Path) -> VisualizeFlowLive:
    """The warm flow, with a sphere chosen and not inserted."""
    session.reset()
    session.set_device(*sphere())
    return VisualizeFlowLive(arch_file, session)


def draw(shown: VisualizeFlowLive) -> dict[str, dict[str, Any]]:
    """What a drawn frame sends, by the last part of its name."""
    recorder = _Recorder()
    shown.draw(recorder)  # type: ignore[arg-type]
    return {name.split("/")[-1]: call for name, call in recorder.calls.items()}


def in_flow(shown: VisualizeFlowLive) -> bool:
    """Whether the device is in the flow, or on its way in."""
    return shown.inserted


def insert_at_place(shown: VisualizeFlowLive) -> None:
    """Insert the sphere in the straight leg of the arch and wait until it is there."""
    shown.center_m = PLACE_M
    shown.insert()
    assert in_flow(shown) and not shown.problem
    for _ in range(50):
        shown.run(0.0)
        if shown.flow.device is not None and shown.flow.device.placed:
            return
    raise AssertionError("The device did not arrive")


def test_each_frame_advances_the_flow_and_its_particles(
    shown: VisualizeFlowLive,
    session: AortaProcessFlowLiveLB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Particles take every time step; drawing, or a paused flow, moves nothing."""
    assert shown.mode == "particles" and shown.frame_count == 1
    taken: list[float] = []
    advect = shown.tracers.advect

    def record(positions: Any, seeds: Any, dt: float, *how: Any, **more: Any) -> None:
        taken.append(dt)
        advect(positions, seeds, dt, *how, **more)

    monkeypatch.setattr(shown.tracers, "advect", record)
    started = session.phase
    steps = shown.run(0.0)
    assert 1 < steps <= shown.MAX_STEPS
    assert taken == [session.time_step_s] * steps
    turns = (session.phase - started) * session.steps_per_beat
    assert turns == pytest.approx(steps, rel=0.02)
    first = draw(shown)
    assert "device" not in first
    np.testing.assert_array_equal(
        draw(shown)["particles"]["points"], first["particles"]["points"]
    )
    shown.set_running(False)
    assert shown.run(0.1) == 0
    np.testing.assert_array_equal(
        draw(shown)["particles"]["points"], first["particles"]["points"]
    )
    shown.set_running(True)
    shown.run(0.0)
    moved = draw(shown)["particles"]["points"] - first["particles"]["points"]
    assert np.median(np.linalg.norm(moved, axis=1)) > 0
    # The file has the scene in metres with Z up, as the lattice is.
    lower, upper = shown.bounds()
    margin = 2e-3 * SPACING_MM
    points = first["particles"]["points"]
    assert (points > lower - margin).all() and (points < upper + margin).all()


def test_streamlines_follow_the_running_flow(shown: VisualizeFlowLive) -> None:
    """They are traced again after every step, and not while the flow is paused."""
    shown.set_mode("streamlines")
    first = draw(shown)["streamlines"]["ends"]
    for _ in range(5):
        shown.run(0.0)
    later = draw(shown)["streamlines"]["ends"]
    assert np.abs(later - first).max() > 1e-4
    shown.set_running(False)
    shown.run(0.0)
    np.testing.assert_array_equal(draw(shown)["streamlines"]["ends"], later)
    # A reset is seen at once, also while the flow is paused.
    shown.reset()
    np.testing.assert_allclose(draw(shown)["streamlines"]["ends"], first, atol=1e-6)
    # The device stays visible in the vessel when no flow is drawn.
    shown.set_mode("none")
    assert draw(shown)["streamlines"]["hidden"]
    assert shown.shown


def test_seeds_are_spread_over_the_blood(shown: VisualizeFlowLive) -> None:
    """They are not the nodes, which would show as columns, but near them."""
    solver = shown.flow.solver
    assert solver is not None
    _, seeds = shown._seed_points(2000)
    cells = (seeds.numpy() - np.asarray(solver.origin)) / solver.spacing
    nodes = np.rint(cells).astype(int)
    assert np.abs(cells - nodes).mean() == pytest.approx(0.25, abs=0.02)
    assert shown.tracers.mask is not None
    assert (shown.tracers.mask.numpy()[tuple(nodes.T)] == 1).all()  # type: ignore[attr-defined]


def test_the_steps_fit_the_time_of_a_frame(
    shown: VisualizeFlowLive, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A step that takes 1 ms and 11 ms of drawing leave 20 steps in 31 ms."""
    clock = [0.0]

    def advance(
        launches: int, after_launch: Optional[Callable[[], None]] = None
    ) -> dict[str, Any]:
        clock[0] += 1e-3 * launches
        return {"recovered": False}

    monkeypatch.setattr(shown.flow, "advance", advance)
    monkeypatch.setattr(visualize_flow_live.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(shown, "FRAME_S", 0.0315)
    steps = shown.run(0.0)
    for _ in range(100):
        steps = shown.run(1e-3 * steps + 0.011)
    assert steps == 20
    assert shown.speed == pytest.approx(20 * shown.flow.time_step_s / 0.031, rel=0.05)
    # Drawing that takes longer than a frame still leaves one step.
    for _ in range(100):
        steps = shown.run(1e-3 * steps + 0.1)
    assert steps == 1
    # A given number does not depend on the clock.
    shown.steps_per_frame = 7
    assert shown.run(1.0) == 7


def test_particles_flow_around_the_inserted_device(shown: VisualizeFlowLive) -> None:
    """None is in the sphere, although it covers some of their seeds."""
    insert_at_place(shown)
    for _ in range(20):
        shown.run(0.0)
    drawn = draw(shown)
    centers = drawn["device"]["points"].mean(axis=0)
    np.testing.assert_allclose(centers, PLACE_M, atol=1e-5)
    assert drawn["device"]["color"] == shown.DEVICE_COLOR
    distance_mm = 1e3 * np.linalg.norm(drawn["particles"]["points"] - PLACE_M, axis=1)
    assert distance_mm.min() > DIAMETER_MM / 2 - SPACING_MM
    assert (distance_mm < DIAMETER_MM).sum() > 20
    _, seeds = shown._seed_points(shown.particle_count)
    seeds_mm = 1e3 * np.linalg.norm(seeds.numpy() - PLACE_M, axis=1)
    assert (seeds_mm < DIAMETER_MM / 2 - SPACING_MM).sum() > 20


def test_a_place_or_size_that_does_not_fit_is_refused(
    shown: VisualizeFlowLive,
) -> None:
    """The device keeps the last accepted ones, says why and shows it."""
    insert_at_place(shown)
    shown.move(PLACE_M + [3e-3, 0.0, 0.0])
    assert "vessel" in shown.problem or "wall" in shown.problem
    np.testing.assert_array_equal(shown.center_m, PLACE_M)
    assert draw(shown)["device"]["color"] == shown.REFUSED_COLOR != shown.DEVICE_COLOR
    shown.drop()
    assert not shown.problem
    shown.set_radius(3.9e-3)
    assert "wider" in shown.problem
    assert shown.radius_m == pytest.approx(0.5e-3 * DIAMETER_MM, rel=0.01)
    shown.set_radius(1.5e-3)
    assert not shown.problem and shown.radius_m == pytest.approx(1.5e-3)
    lower = PLACE_M + [0.0, 0.0, 2e-3]
    shown.move(lower)
    np.testing.assert_array_equal(shown.center_m, lower)
    # The viewpoint close to the device follows it.
    assert shown.cameras["device"].target == pytest.approx(tuple(lower))


def test_the_device_leaves_and_returns(shown: VisualizeFlowLive) -> None:
    """It comes back where it was; without a place it goes near the middle."""
    shown.insert()
    first = shown.center_m
    assert in_flow(shown) and first is not None
    shown.run(0.0)
    assert not draw(shown)["device"]["hidden"]
    shown.remove()
    assert not in_flow(shown)
    for _ in range(50):
        shown.run(0.0)
    assert draw(shown)["device"]["hidden"]
    assert "device" not in draw(shown)
    # A handle that is still held does not bring it back.
    shown.move(PLACE_M)
    assert shown.center_m is first
    shown.insert()
    np.testing.assert_array_equal(shown.center_m, first)
    shown.reset()
    assert not in_flow(shown)
    # A size that fits nowhere is refused when it is inserted, also the second time.
    for radius_m in (9e-3, 9e-3):
        shown.set_radius(2e-3)
        shown.set_radius(radius_m)
        shown.insert()
        assert not in_flow(shown) and "too large" in shown.problem


def test_a_flow_that_was_reset_says_so(
    shown: VisualizeFlowLive, monkeypatch: pytest.MonkeyPatch
) -> None:
    insert_at_place(shown)
    monkeypatch.setattr(shown.flow, "MAX_MACH", 1e-6)
    shown.run(0.0)
    assert not in_flow(shown)
    assert "unstable" in shown.problem
    monkeypatch.undo()
    shown.insert()
    assert in_flow(shown) and not shown.problem


def test_only_a_started_flow_with_a_device_is_shown(tmp_path: Path) -> None:
    path = write_flow_stage(tmp_path / "flow.usda")
    with pytest.raises(ValueError, match="started and its device chosen"):
        VisualizeFlowLive(path, AortaProcessFlowLiveLB())


def test_the_blood_is_found_among_other_fields(
    shown: VisualizeFlowLive, arch_file: Path, tmp_path: Path
) -> None:
    """A motion field of the file is not the flow, even if it comes first."""
    path = Path(shutil.copy(arch_file, tmp_path))
    grid = pv.ImageData(dimensions=(3, 3, 3), spacing=(20.0, 20.0, 20.0))
    grid["displacement_mm"] = np.ones((27, 3))
    ConvertFieldsToUSD("motion", [grid]).add_to_usd(path)
    stage = Usd.Stage.Open(str(path))
    world = stage.GetPrimAtPath("/World")
    names = [child.GetName() for child in world.GetChildren()]
    world.SetChildrenReorder(sorted(names, key=lambda name: name != "Fields"))
    stage.Save()
    assert VisualizeFlowLive.flow_prims(path)[0].startswith("/World/Fields/")
    source = ProcessUSDSource(path)
    _, live = source.layers(live=shown.flow)
    assert isinstance(live, VisualizeFlowLive) and live.quantity == "velocity"
    assert live.name == shown.name and "arrows" in live.modes
    source.close()

    only = ConvertFieldsToUSD("motion", [grid]).add_to_usd(tmp_path / "motion.usd")
    with pytest.raises(ValueError, match="No tetrahedral mesh with a velocity"):
        VisualizeFlowLive(Path(only), shown.flow)


def test_the_panel_controls_the_flow_and_the_device(shown: VisualizeFlowLive) -> None:
    def press(**picks: Any) -> tuple[Optional[str], _Imgui]:
        imgui = _Imgui(**picks)
        return ViewerPanels(imgui).live_flow(shown), imgui

    _, imgui = press(pause=True, insert=True, **{"hold phase": True})
    assert "paused" in imgui.texts and in_flow(shown) and shown.flow.held
    assert any("held" in text for text in imgui.texts)
    # What the picture is worth is always said.
    assert set(shown.CAVEATS) <= set(imgui.texts) and shown.label in imgui.texts
    camera, imgui = press(run=True, **{"look at it": True, "radius (mm)": 1.5})
    assert camera == "device" and camera in shown.cameras
    assert shown.running and shown.radius_m == pytest.approx(1.5e-3)
    assert "Drag its handle in the view to move it" in imgui.texts
    _, imgui = press(**{"radius (mm)": 9.0})
    assert shown.problem and shown.problem in imgui.texts
    camera, _ = press(remove=True)
    assert camera is None and not in_flow(shown)
    press(insert=True)
    press(reset=True)
    assert not in_flow(shown) and "held" not in shown.status
    # The flow panel offers no step of the particles and no field of the file.
    imgui = _Imgui()
    ViewerPanels(imgui)._flow_controls(shown)
    assert "particles" in imgui.labels
    assert not {"step (ms)", "colored by"} & set(imgui.labels)


def test_the_file_gives_its_surfaces_without_their_values(
    shown: VisualizeFlowLive, arch_file: Path, tmp_path: Path
) -> None:
    """Its pressure is not that of the running flow, which images would hide."""
    path = Path(shutil.copy(arch_file, tmp_path))
    ConvertImageToUSD("ct", [_image(_voxels())]).add_to_usd(path)
    source = ProcessUSDSource(path)
    stored, _, image = source.layers()
    assert isinstance(image, VisualizeImageUSD) and image.visible
    assert isinstance(stored, VisualizeUSD) and "pressure_pa" in stored.fields
    surfaces, live, image = source.layers(live=shown.flow)
    assert isinstance(image, VisualizeImageUSD) and not image.visible
    assert isinstance(surfaces, VisualizeUSD) and isinstance(live, VisualizeFlowLive)
    assert list(surfaces.fields) == [surfaces.USD_COLOR]
    assert surfaces.field == surfaces.USD_COLOR
    source.close()


def test_the_viewer_moves_the_device_with_its_handle(
    shown: VisualizeFlowLive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The handle can be dragged anywhere, and returns to the device."""
    pytest.importorskip("newton")
    from monai_physio.view.viewer_newton import ViewerNewton

    with pytest.raises(ValueError, match="OpenGL"):
        ViewerNewton([shown], renderer="rtx", headless=True)
    viewer = ViewerNewton([shown], headless=True, width=640, height=480)
    handles: list[Any] = []
    elapsed: list[float] = []
    run = shown.run

    def timed(elapsed_s: float) -> int:
        elapsed.append(elapsed_s)
        return run(elapsed_s)

    monkeypatch.setattr(shown, "run", timed)

    def frame(moved_m: Optional[np.ndarray] = None, held: bool = True) -> None:
        """Draw a frame after the handle was moved to a place, if any, and perhaps
        let go there."""
        gl.gizmo_is_using = moved_m is not None and held
        if moved_m is not None:
            viewer._handle[:] = wp.transform(wp.vec3(*moved_m), wp.quat_identity())
        viewer.frame()

    def caption() -> list[str]:
        """The lines of text over the view."""
        overlay = _Overlay()
        viewer._overlays(overlay)
        return overlay.texts

    try:
        gl = viewer.viewer
        gl.log_gizmo = lambda name, handle, **options: handles.append(handle)
        assert viewer.live is shown
        frame()
        frame()
        assert not handles
        # The number of steps follows from the time that a frame takes.
        assert elapsed[-1] > 0
        shown.center_m = PLACE_M
        shown.insert()
        frame()
        np.testing.assert_allclose(handles[-1][:3], PLACE_M, atol=1e-6)
        upward = PLACE_M + [0.0, 0.0, 2e-3]
        frame(upward)
        np.testing.assert_allclose(shown.center_m, upward, atol=1e-6)
        assert {shown.label, shown.CAVEATS[0]} <= set(caption())
        frame(PLACE_M + [0.05, 0.0, 0.0])
        assert shown.problem
        assert {shown.label, shown.CAVEATS[0], shown.problem} <= set(caption())
        # Held, the handle stays under the mouse; let go, it returns.
        assert handles[-1][0] == pytest.approx(PLACE_M[0] + 0.05)
        frame()
        assert not shown.problem
        np.testing.assert_allclose(handles[-1][:3], upward, atol=1e-6)
        # The motion of the frame in which the handle is let go counts too.
        frame(upward)
        frame(PLACE_M, held=False)
        np.testing.assert_allclose(shown.center_m, PLACE_M, atol=1e-6)
        np.testing.assert_allclose(handles[-1][:3], PLACE_M, atol=1e-6)
        # A flow that is reset during a drag says why the device is gone.
        with monkeypatch.context() as unstable:
            unstable.setattr(shown.flow, "MAX_MACH", 1e-6)
            frame(upward)
        count = len(handles)
        for _ in range(3):
            frame(upward if viewer._handle is not None else None)
        assert not in_flow(shown) and len(handles) == count
        assert "unstable" in shown.problem and shown.problem in caption()
        imgui = _Imgui(**{"look at it": True})
        shown.insert()
        viewer._panels(imgui)
        assert viewer.camera_name == "device"
        assert next(iter(imgui.headers)) == "Live flow"
        assert "Time" not in imgui.headers
        # The running flow is not replaced when its file is written again.
        rewritten: Any = SimpleNamespace(changed=lambda: True, close=lambda: None)
        viewer.source = rewritten
        frame()
        assert viewer.live is shown
        viewer.screenshot(tmp_path / "live.png")
        plain = viewer.pixels()
        captioned = np.asarray(Image.open(tmp_path / "live.png").convert("RGB"))
        changed = (captioned != plain).any(axis=2)
        assert changed[:60].any() and changed[-60:].any()
    finally:
        viewer.close()


def test_the_command_starts_the_flow_on_its_own_lattice(
    arch_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The spacing and the sphere do not follow from the file."""
    from monai_physio.cli import view

    opened: list[Path] = []

    def start(flow: AortaProcessFlowLiveLB, usd_file: str) -> None:
        opened.append(Path(usd_file))
        assert flow.spacing_mm == 1.0

    chosen: list[np.ndarray] = []
    monkeypatch.setattr(AortaProcessFlowLiveLB, "open", start)
    monkeypatch.setattr(
        AortaProcessFlowLiveLB,
        "set_device",
        lambda _, points, faces: chosen.append(points),
    )
    view._start_live(arch_file)
    assert opened == [arch_file]
    np.testing.assert_allclose(np.linalg.norm(chosen[0], axis=1), 5.0, rtol=1e-6)
    monkeypatch.setattr(wp, "get_device", lambda: SimpleNamespace(is_cuda=False))
    with pytest.raises(ValueError, match="CUDA"):
        view._start_live(arch_file)


def test_the_command_shows_a_live_flow_or_says_why_it_cannot(
    arch_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("newton")
    from monai_physio.cli.view import main
    from monai_physio.view.viewer_newton import ViewerNewton

    pictures: list[tuple[float, Optional[str]]] = []
    save = ViewerNewton.screenshot

    def screenshot(viewer: ViewerNewton, path: Any) -> Any:
        assert viewer.live is not None
        pictures.append((viewer.live.flow.phase, viewer.camera_name))
        return save(viewer, path)

    monkeypatch.setattr(ViewerNewton, "screenshot", screenshot)

    def run(path: Path) -> int:
        arguments = [str(path), "--live", "--screenshot", str(image)]
        monkeypatch.setattr("sys.argv", ["monai-physio-view", *arguments])
        return main()

    image = tmp_path / "live.png"
    assert run(arch_file) == 0
    # Half a beat after late filling, with the whole vessel in view.
    ((phase, camera),) = pictures
    assert phase == pytest.approx(0.5, abs=0.01) and camera == "vessel"
    with Image.open(image) as picture:
        assert len(np.unique(np.asarray(picture).reshape(-1, 3), axis=0)) > 100
    image.unlink()
    assert run(write_flow_stage(tmp_path / "flow.usda")) == 1
    assert "Error:" in capsys.readouterr().err

    def moving(flow: AortaProcessFlowLiveLB, usd_file: str) -> None:
        raise TypeError("a moving wall")

    monkeypatch.setattr(AortaProcessFlowLiveLB, "open", moving)
    assert run(arch_file) == 1
    assert "--live cannot continue" in capsys.readouterr().err
    assert not image.exists()
