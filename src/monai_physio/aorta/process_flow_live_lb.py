"""Live aortic blood flow that reacts to an inserted device.

:class:`AortaProcessFlowLiveLB` runs the rigid-wall lattice-Boltzmann (LB) flow of
:class:`AortaWorkflowSimulateFlow3DLB` step by step for an interactive display, and
lets a device, such as a sphere, be placed, moved and removed while it runs
(:class:`monai_physio.WarpFlowDeviceLB`). It starts from the USD file of a finished
simulation::

    live = AortaProcessFlowLiveLB()
    live.open("aorta_flow.usd")
    live.set_device(points_mm, faces)
    live.place(live.centerline_point_mm(175.0))
    while drawing:
        status = live.advance(8)

The flow is slower than real time, and a drawn frame holds only a few milliseconds
of it. At the default 1 mm spacing it shows roughly how the flow is diverted beside a
device, but not the wake: more than one diameter behind a 10 mm sphere the change that
the sphere makes was further from that on a 0.25 mm lattice than no change at all. The
force on the sphere was twice as large. :meth:`AortaProcessFlowLiveLB.refined`
continues the same moment on a finer lattice. This is for research and education, not
for choosing a device. ``experiments/BloodFlow-3D-LB-Device`` has the measurements.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Mapping
from typing import Any, ClassVar, Optional

import numpy as np
import pyvista as pv
import warp as wp

from ..monai_physio_base import MONAIPhysioBase
from ..process_flow_boundaries import ProcessFlowBoundaries
from ..warp_flow_device_lb import WarpFlowDeviceLB
from ..warp_flow_lb import WarpFlowLB, distance_to_mesh, inside_surface
from .process_flow import AortaProcessFlow
from .process_flow_usd import AortaProcessFlowUSD
from .workflow_simulate_flow_3d_lb import AortaWorkflowSimulateFlow3DLB
from .workflow_simulate_flow_3d_ns import AortaWorkflowSimulateFlow3DNS
from .workflow_simulate_flow_fsi_base import AortaWorkflowSimulateFlowFSIBase


@wp.kernel
def _inside_kernel(
    mesh: wp.uint64,
    points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    inside: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
) -> None:
    """One for each point inside the closed surface, and zero for the others."""
    index = wp.tid()
    inside[index] = float(inside_surface(mesh, points[index]))


class AortaProcessFlowLiveLB(MONAIPhysioBase):
    """Step the blood flow of an aorta interactively, with a device in it.

    :meth:`open` or :meth:`start` simulates a few beats from rest and keeps that
    warm flow. Each :meth:`advance` then continues it by a number of time steps,
    and :meth:`reset` returns to it. All positions are LPS mm.
    """

    #: Largest device, relative to the diameter of the lumen around it.
    MAX_LUMEN_FRACTION: ClassVar[float] = 0.7
    #: Smallest distance of a device from the vessel wall, in lattice spacings.
    WALL_CLEARANCE_SPACINGS: ClassVar[float] = 2.0
    #: Smallest distance of a device from a port, in mm and in lattice spacings.
    PORT_CLEARANCE_MM: ClassVar[float] = 5.0
    PORT_CLEARANCE_SPACINGS: ClassVar[float] = 3.0
    #: Largest speed over the lattice sound speed; :meth:`advance` resets a flow
    #: that exceeds it. The lattice is meant for nearly incompressible flow, whose
    #: density varies by about half the square of this number.
    MAX_MACH: ClassVar[float] = 0.3
    #: Time steps between readbacks while the flow warms up.
    WARM_BATCH: ClassVar[int] = 50

    def __init__(self, log_level: int | str = logging.INFO) -> None:
        """Initialize AortaProcessFlowLiveLB.

        Args:
            log_level: Logging level.  Default: ``logging.INFO``.
        """
        super().__init__(class_name=self.__class__.__name__, log_level=log_level)
        self.warm_beats = 5
        self.spacing_mm: Optional[float] = None
        self.geometry: Mapping[str, Any] = {}
        self.solver: Optional[WarpFlowLB] = None
        self.device: Optional[WarpFlowDeviceLB] = None
        #: Whether :meth:`hold` keeps the phase of the beat.
        self.held = False
        self._state: dict[str, Any] = {}
        # The workflow with its calibrated outlets and the inflow, for refined.
        self._workflow: Optional[AortaWorkflowSimulateFlow3DLB] = None
        self._inflow: tuple[np.ndarray, float] = (np.zeros(1), 1.0)
        #: Inflow at the end of every time step of one period.
        self.inflow_m3_s = np.zeros(1)
        self._index = 0
        self._beats = 1
        self._wall_mesh: Optional[wp.Mesh] = None
        self._port_mesh: Optional[wp.Mesh] = None

    def set_warm_beats(self, warm_beats: int) -> None:
        """Set the number of beats simulated from rest before the live flow.

        Args:
            warm_beats: Beats, at least one. Default: 5

        Raises:
            ValueError: If it is less than one.
        """
        if warm_beats < 1:
            raise ValueError(f"warm_beats must be at least 1, got {warm_beats}")
        self.warm_beats = warm_beats

    def set_spacing_mm(self, spacing_mm: Optional[float]) -> None:
        """Set the lattice spacing.

        Args:
            spacing_mm: Spacing in millimetres, or None (default) for that of the
                simulation started from, which is 1 mm for a Navier-Stokes one.

        Raises:
            ValueError: If it is not positive.
        """
        if spacing_mm is not None and not spacing_mm > 0:
            raise ValueError(f"spacing_mm must be > 0, got {spacing_mm}")
        self.spacing_mm = spacing_mm

    # ─────────────────────────── Starting ──────────────────────────────────

    def open(self, usd_file: str) -> None:
        """Start from the USD file of a rigid-wall 3D flow simulation.

        Args:
            usd_file: File of :meth:`AortaVisualizeFlow.save_flow_usd`.

        Raises:
            TypeError: As :meth:`start`.
            ValueError: As :meth:`AortaProcessFlowUSD.load_run` and :meth:`start`.
        """
        workflow, inputs = AortaProcessFlowUSD(log_level=self.log_level).load_run(
            usd_file
        )
        # The lattice needs no mesh, which only a Navier-Stokes file has.
        inputs.pop("mesh", None)
        self.start(workflow, **inputs)

    def start(
        self,
        workflow: Any,
        *,
        inflow_m3_s: np.ndarray,
        inflow_interval_s: float,
        geometry: Mapping[str, Any],
    ) -> None:
        """Build the flow and simulate the warm-up beats from rest.

        A lattice-Boltzmann workflow gives the live flow its settings. From a
        Navier-Stokes one only the flow parameters are used: the outlets are
        calibrated anew to the patient's pressures, because the lattice stores
        blood too.

        A session that runs already ends here, also when the new one then fails;
        it goes on only if the workflow or the timing of the inflow is rejected.

        Args:
            workflow: An :class:`AortaWorkflowSimulateFlow3DLB` or
                :class:`AortaWorkflowSimulateFlow3DNS`.
            inflow_m3_s: Mean inflow of each interval of a periodic series.
            inflow_interval_s: Duration of each inflow interval in seconds.
            geometry: An :meth:`AortaProcessGeometry.prepare` result.

        Raises:
            TypeError: If *workflow* is of another kind, such as one with a moving
                wall.
            ValueError: If the inflow, the time step and the heart rate do not fit
                each other, or if the lattice needs more memory than the workflow
                allows.
            RuntimeError: If the flow diverges.
        """
        self._start_progress("Live flow starting")
        moving = isinstance(workflow, AortaWorkflowSimulateFlowFSIBase)
        if isinstance(workflow, AortaWorkflowSimulateFlow3DNS) and not moving:
            lattice = AortaWorkflowSimulateFlow3DLB(
                workflow.flow_parameters, log_level=self.log_level
            )
        elif isinstance(workflow, AortaWorkflowSimulateFlow3DLB) and not moving:
            lattice = copy.copy(workflow)
        else:
            raise TypeError(
                "The live flow starts from a rigid-wall 3D simulation, not from "
                f"{type(workflow).__name__}"
            )
        if self.spacing_mm is not None:
            lattice.set_spacing_mm(self.spacing_mm)
        series = np.asarray(inflow_m3_s, dtype=np.float64)
        lattice._check_timing(series, inflow_interval_s, lattice.dt_s)
        self.close()
        try:
            self._build(lattice, series, inflow_interval_s, geometry)
            self._warm_up()
        except BaseException:
            # Not a session that looks started.
            self.close()
            raise

    def _build(
        self,
        lattice: AortaWorkflowSimulateFlow3DLB,
        series: np.ndarray,
        interval_s: float,
        geometry: Mapping[str, Any],
    ) -> None:
        """Build the solver at rest and what a session needs besides it."""
        dt_s, ports = lattice.dt_s, geometry["ports"]
        self.solver, flow_parameters, _ = lattice._build_stepper(
            geometry,
            lattice._prepare_domain(geometry),
            [name for name, port in ports.items() if port["role"] == "outlet"],
            (series, interval_s),
            dt_s=dt_s,
            calibrate_outlets=lattice.calibrate_outlets,
        )
        self._workflow, self._inflow = copy.copy(lattice), (series, interval_s)
        self._workflow.flow_parameters = flow_parameters
        self._workflow.set_calibrate_outlets(False)
        # One period of the inflow, from the middle of the filling gap.
        period_s = len(series) * interval_s
        steps = round(period_s / dt_s)
        self._beats = round(period_s * flow_parameters.heart_rate_bpm / 60.0)
        self.inflow_m3_s = ProcessFlowBoundaries.inlet_flow(
            AortaProcessFlow.beat_start_s(series, interval_s)
            + np.arange(1, steps + 1) * period_s / steps,
            series,
            interval_s,
            flow_parameters.inflow_smoothing_s,
        )[0]
        self.geometry = geometry
        self._prepare_placement()
        root = self.solver.port_weights(ports["root"]["label_id"])
        self._root_nodes = np.flatnonzero(root)
        self._root_weights = root[self._root_nodes]
        self._index, self.held = 0, False

    def _warm_up(self) -> None:
        """Simulate the warm-up beats and keep their last state.

        Raises:
            RuntimeError: If the flow diverges.
        """
        count = round(self.warm_beats * len(self.inflow_m3_s) / self._beats)
        for first in range(0, count, self.WARM_BATCH):
            batch = min(self.WARM_BATCH, count - first)
            step = self._launch(batch, None)
            if self._diverged(step):
                raise RuntimeError(f"The flow diverged while warming up: {step}")
            self.log_progress(first + batch, count, "Warm-up step")
        self._state = {**self._running().state(), "index": self._index}

    def refined(self, spacing_mm: float) -> AortaProcessFlowLiveLB:
        """Return a session that continues this flow on another lattice.

        It starts at the present moment of the heart beat, held or not, with the same
        inflow and outlets, and returns to that start on :meth:`reset`. The device is
        part of its vessel wall, so it stays where it is. This session does not
        change and goes on too. Both keep their lattice on the GPU: close either when
        it is done.

        A finer lattice resolves more of the flow, but at first the new flow is that
        of the old lattice, disturbed by the start (:meth:`WarpFlowLB.start_from`):
        to compare the two, let the wake of the device develop for about three beats.
        Neither spacing makes the flow exact.

        Args:
            spacing_mm: Lattice spacing of the new session in millimetres.

        Raises:
            RuntimeError: If no flow is running, or while a device is inserted, moved
                or removed.
            ValueError: If *spacing_mm* is not positive, or if the lattice needs more
                memory than the workflow allows.
        """
        solver, device, geometry = self._running(), self.device, self.geometry
        if device is not None and not device.placed:
            raise RuntimeError("Advance the flow until the device is placed")
        if device is not None and device.scale > 0:
            points_mm = (device.center + device.scale * device.points) * 1e3
            geometry = self.with_device(geometry, points_mm, device.faces)
        workflow = copy.copy(self._workflow)
        assert workflow is not None
        workflow.set_spacing_mm(spacing_mm)
        finer = AortaProcessFlowLiveLB(log_level=self.log_level)
        finer._build(workflow, *self._inflow, geometry)
        started = finer._running()
        started.start_from(solver)
        finer._index = self._index
        finer._state = {**started.state(), "index": self._index}
        finer.hold(self.held)
        return finer

    def close(self) -> None:
        """Release the GPU resources; :meth:`open` and :meth:`start` work again."""
        if self.solver is not None:
            self.solver.close()
        self.solver, self.device, self.held = None, None, False
        self._state = {}
        self._wall_mesh, self._port_mesh = None, None

    def _running(self) -> WarpFlowLB:
        """Return the solver.

        Raises:
            RuntimeError: Before :meth:`start`.
        """
        if self.solver is None:
            raise RuntimeError("Call open or start first")
        return self.solver

    # ─────────────────────────── Stepping ──────────────────────────────────

    @property
    def time_step_s(self) -> float:
        """Time that one step of :meth:`advance` simulates."""
        return self._running().dt

    @property
    def steps_per_beat(self) -> int:
        """Time steps of a heart beat, rounded."""
        return round(len(self.inflow_m3_s) / self._beats)

    @property
    def phase(self) -> float:
        """Time in the heart beat as a fraction of it; 0 is late filling."""
        return (self._index * self._beats % len(self.inflow_m3_s)) / len(
            self.inflow_m3_s
        )

    @property
    def inlet_flow_m3_s(self) -> float:
        """Inflow of the last time step."""
        return float(self.inflow_m3_s[(self._index - 1) % len(self.inflow_m3_s)])

    def advance(
        self, launches: int, after_launch: Optional[Callable[[], None]] = None
    ) -> dict[str, Any]:
        """Advance the flow by some time steps and read their results once.

        The steps are queued on the GPU, so the time that this takes grows with
        their number: choose it from the time that the last frame took.

        Args:
            launches: Number of time steps, at least one.
            after_launch: Called after each time step is queued, for example to move
                the particles of
                :class:`~monai_physio.view.process_flow_tracers.ProcessFlowTracers`;
                it should only queue work on the GPU too.

        Returns:
            The entries of :meth:`monai_physio.WarpFlowLB.sync`, with
            ``"root_pressure_pa"``, and ``"recovered"``: whether the flow diverged
            (a value is not finite, or the speed exceeds :attr:`MAX_MACH`) and was
            therefore reset to the warm flow, without the device.

        Raises:
            ValueError: If *launches* is below one.
        """
        solver = self._running()
        if launches < 1:
            raise ValueError(f"launches must be at least 1, got {launches}")
        step = self._launch(launches, after_launch)
        step["recovered"] = self._diverged(step)
        if step["recovered"]:
            self.log_warning(
                "The flow diverged (Mach number %.3g); it was reset and the device "
                "removed",
                step["mach"],
            )
            self.reset()
        step["root_pressure_pa"] = solver.weighted_pressure(
            self._root_nodes, self._root_weights
        )
        return step

    def _launch(
        self, launches: int, after_launch: Optional[Callable[[], None]]
    ) -> dict[str, Any]:
        """Queue time steps and return their results."""
        stepper = self.device or self._running()
        for _ in range(launches):
            if not self.held:
                self._index += 1
            stepper.launch(self.inlet_flow_m3_s)
            if after_launch is not None:
                after_launch()
        return stepper.sync()

    def _diverged(self, step: Mapping[str, Any]) -> bool:
        """Return whether the results of some time steps cannot be used."""
        return not (np.isfinite(step["residual"]) and step["mach"] <= self.MAX_MACH)

    def hold(self, held: bool) -> None:
        """Hold the phase of the heart beat, or let the heart beat on.

        While held, the inflow and the pressures behind the outlets stay as they
        are, and the flow settles to them.

        Args:
            held: Whether to hold it.
        """
        self._running().hold_outlets(held)
        self.held = held

    def reset(self) -> None:
        """Return to the warm flow, without the device and with the heart beating."""
        solver = self._running()
        self.hold(False)
        state = {key: value for key, value in self._state.items() if key != "index"}
        (self.device or solver).restore(state)
        self._index = self._state["index"]

    # ─────────────────────────── The device ────────────────────────────────

    def set_device(self, points_mm: np.ndarray, faces: np.ndarray) -> None:
        """Choose the device; :meth:`place` puts it into the flow.

        Args:
            points_mm: Vertices of the device's closed surface, about its center.
            faces: Outward oriented triangles of the surface.

        Raises:
            RuntimeError: If the last device is still in the flow.
            ValueError: If the surface encloses no positive volume.
        """
        solver = self._running()
        if self.device is not None:
            if self.device.scale > 0:
                raise RuntimeError("Remove the last device and let it disappear first")
            self.device.remove()
        self.device = WarpFlowDeviceLB(solver, np.asarray(points_mm) * 1e-3, faces)

    def place(self, center_mm: np.ndarray, scale: float = 1.0) -> None:
        """Insert the device, or move it, over the next time steps.

        Args:
            center_mm: Position of the device's center.
            scale: Size relative to the surface given to :meth:`set_device`.

        Raises:
            ValueError: If :meth:`placement_problem` finds a problem; the device
                then keeps its last target.
        """
        problem = self.placement_problem(center_mm, scale)
        if problem is not None:
            raise ValueError(problem)
        self._chosen_device().set_target(np.asarray(center_mm) * 1e-3, scale)

    def remove(self) -> None:
        """Take the device out of the flow over the next time steps."""
        self._chosen_device().set_target(None)

    def _chosen_device(self) -> WarpFlowDeviceLB:
        """Return the device.

        Raises:
            RuntimeError: Before :meth:`set_device`.
        """
        if self.device is None:
            raise RuntimeError("Call set_device first")
        return self.device

    def centerline_point_mm(self, arc_length_mm: float) -> np.ndarray:
        """Return the point of the centerline at a distance along it from the root."""
        line = self.geometry["centerline"]
        arc = np.asarray(line.point_data["arc_length_mm"])
        points = np.asarray(line.points, dtype=np.float64)
        return np.array([np.interp(arc_length_mm, arc, points[:, k]) for k in range(3)])

    def free_place_mm(self, scale: float = 1.0) -> Optional[np.ndarray]:
        """Return the point of the centerline nearest its middle where the device fits.

        Args:
            scale: Size relative to the surface given to :meth:`set_device`.

        Returns:
            The point, or None if the device fits nowhere on the centerline.
        """
        length_mm = float(self.geometry["centerline"].point_data["arc_length_mm"][-1])
        arcs_mm = np.linspace(0, length_mm, max(3, 2 * round(length_mm / 10) + 1))
        for arc_mm in sorted(arcs_mm, key=lambda arc: abs(arc - length_mm / 2)):
            center_mm = self.centerline_point_mm(arc_mm)
            if self.placement_problem(center_mm, scale) is None:
                return center_mm
        return None

    def _prepare_placement(self) -> None:
        """Keep the surfaces that :meth:`placement_problem` measures from."""
        solver = self._running()
        is_port = solver.face_slot.numpy() >= 0
        self._wall_mesh, self._port_mesh = (
            wp.Mesh(
                points=wp.array(solver.surface_points, dtype=wp.vec3),
                indices=wp.array(solver.surface_faces[chosen].ravel(), dtype=wp.int32),
            )
            for chosen in (~is_port, is_port)
        )

    def placement_problem(
        self, center_mm: np.ndarray, scale: float = 1.0
    ) -> Optional[str]:
        """Return why the device cannot be at a position, or None if it can.

        It must lie inside the vessel, at least :attr:`WALL_CLEARANCE_SPACINGS` from
        its wall, be no wider than :attr:`MAX_LUMEN_FRACTION` of the lumen there, and
        keep clear of the ports.

        Args:
            center_mm: Position of the device's center.
            scale: Size relative to the surface given to :meth:`set_device`.
        """
        device, solver = self._chosen_device(), self._running()
        center_mm = np.asarray(center_mm, dtype=np.float64)
        spacing_mm = solver.spacing * 1e3
        points = wp.array(
            np.vstack([center_mm * 1e-3, center_mm * 1e-3 + scale * device.points]),
            dtype=wp.vec3,
        )
        # Read back once, because a handle that is dragged asks in every frame.
        measured = wp.zeros((3, len(points)), dtype=wp.float32)
        for kernel, mesh, values in (
            (_inside_kernel, solver.mesh, measured[0]),
            (distance_to_mesh, self._wall_mesh, measured[1]),
            (distance_to_mesh, self._port_mesh, measured[2]),
        ):
            assert mesh is not None
            wp.launch(kernel, dim=len(points), inputs=[mesh.id, points, values])
        inside, from_wall_m, from_port_m = measured.numpy()
        if not inside.all():
            return "The device would be outside the vessel"
        line = self.geometry["centerline"]
        nearest = np.linalg.norm(np.asarray(line.points) - center_mm, axis=1).argmin()
        lumen_mm = 2 * np.sqrt(float(line.point_data["area_mm2"][nearest]) / np.pi)
        diameter_mm = 2e3 * device.radius * scale
        if diameter_mm > self.MAX_LUMEN_FRACTION * lumen_mm:
            return (
                f"The device ({diameter_mm:.3g} mm) would be wider than "
                f"{self.MAX_LUMEN_FRACTION:.0%} of the {lumen_mm:.3g} mm lumen"
            )
        port_mm = max(self.PORT_CLEARANCE_MM, self.PORT_CLEARANCE_SPACINGS * spacing_mm)
        if 1e3 * from_port_m.min() < port_mm:
            return f"The device would be less than {port_mm:.3g} mm from a port"
        wall_mm = self.WALL_CLEARANCE_SPACINGS * spacing_mm
        if 1e3 * from_wall_m.min() < wall_mm:
            return f"The device would be less than {wall_mm:.3g} mm from the wall"
        return None

    @staticmethod
    def with_device(
        geometry: Mapping[str, Any], points_mm: np.ndarray, faces: np.ndarray
    ) -> dict[str, Any]:
        """Return a geometry whose vessel wall includes a device.

        A flow workflow run on it is the reference for the live flow around the
        same device.

        Args:
            geometry: An :meth:`AortaProcessGeometry.prepare` result; not changed.
            points_mm: Vertices of the device's closed surface where it is placed.
            faces: Outward oriented triangles of the surface.

        Returns:
            A copy of *geometry* with another ``"surface"``.
        """
        surface = geometry["surface"]
        points = np.asarray(surface.points, dtype=np.float64)
        # The blood is outside the device: its triangles are reversed.
        device_faces = np.asarray(faces)[:, ::-1] + len(points)
        merged = pv.PolyData.from_regular_faces(
            np.vstack([points, points_mm]),
            np.vstack([np.asarray(surface.regular_faces), device_faces]),
        )
        regions = np.asarray(surface.cell_data["Region"])
        merged.cell_data["Region"] = np.append(
            regions, np.zeros(len(device_faces), dtype=regions.dtype)
        )
        return {**geometry, "surface": merged}
