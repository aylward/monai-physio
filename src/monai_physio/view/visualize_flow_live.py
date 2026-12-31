"""Show a blood flow that is simulated while it is watched, with a device in it.

:class:`VisualizeFlowLive` draws like
:class:`~monai_physio.view.VisualizeFlowUSD`, whose colors and settings it takes from
the USD file of a finished simulation. The velocity, however, is that of a running
flow, a :class:`LiveFlow`. Each drawn frame advances it by as many time steps as fit,
and the particles take every one of those steps. A device, such as a sphere, can be
put into the flow, moved, resized and removed meanwhile.

On the 1 mm lattice of the viewer this is an illustration: the pattern more than one
diameter behind the device is not reliable, and neither are the force on the device
and the pressure loss that it causes, which are therefore not shown.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Optional, Protocol

import numpy as np
import warp as wp
from numpy.typing import NDArray
from pxr import Usd, UsdGeom

from ..usd_schema import FIELD_PREFIX
from .process_flow_tracers import ProcessFlowTracers
from .visualize_base import Camera, DrawTarget
from .visualize_flow_usd import VisualizeFlowUSD

if TYPE_CHECKING:
    from ..warp_flow_device_lb import WarpFlowDeviceLB
    from ..warp_flow_lb import WarpFlowLB


class LiveFlow(Protocol):
    """A running flow, as :class:`monai_physio.aorta.AortaProcessFlowLiveLB` is one.

    Its device is chosen, and its positions are millimetres in the axes of the viewer
    (Z up), which are the patient's LPS axes.
    """

    solver: Optional[WarpFlowLB]
    device: Optional[WarpFlowDeviceLB]
    held: bool

    @property
    def time_step_s(self) -> float:
        """Time that one step of :meth:`advance` simulates."""

    @property
    def phase(self) -> float:
        """Time in the heart beat as a fraction of it; 0 is late filling."""

    @property
    def inlet_flow_m3_s(self) -> float:
        """Inflow of the last time step."""

    def advance(
        self, launches: int, after_launch: Optional[Callable[[], None]] = None
    ) -> dict[str, Any]:
        """Advance by some time steps, calling ``after_launch`` after each.

        The result has ``"recovered"``: whether the flow was reset, without the
        device, because it had become unstable.
        """

    def hold(self, held: bool) -> None:
        """Hold the phase of the heart beat, or let the heart beat on."""

    def reset(self) -> None:
        """Return to the first flow, without the device and with the heart beating."""

    def place(self, center_mm: NDArray[np.float64], scale: float = 1.0) -> None:
        """Insert or move the device; raise ``ValueError`` with the reason if it
        does not fit there."""

    def remove(self) -> None:
        """Take the device out of the flow."""

    def free_place_mm(self, scale: float = 1.0) -> Optional[NDArray[np.float64]]:
        """A place in the middle of the vessel where the device fits, if any."""


class VisualizeFlowLive(VisualizeFlowUSD):
    """Advance a flow while drawing it, and move a device in it."""

    #: Time [s] of a drawn frame that the number of time steps is chosen for: a
    #: little under a thirtieth of a second, so that 30 frames per second are kept.
    FRAME_S: ClassVar[float] = 0.031
    #: Most time steps of the flow in a drawn frame.
    MAX_STEPS: ClassVar[int] = 40
    #: Smallest and largest radius [m] of the device that the viewer offers.
    RADII_M: ClassVar[tuple[float, float]] = (0.002, 0.010)
    #: Half the width [m] of the viewpoint close to the device.
    CLOSE_M: ClassVar[float] = 0.025
    #: Color of the device, and while it cannot go where it was asked to: one that
    #: the default colormap of the speed does not have.
    DEVICE_COLOR: ClassVar[tuple[float, float, float]] = (0.75, 0.76, 0.78)
    REFUSED_COLOR: ClassVar[tuple[float, float, float]] = (0.90, 0.20, 0.75)
    #: What must be known to read the picture.
    CAVEATS: ClassVar[tuple[str, ...]] = (
        "The pattern more than one diameter behind the device is not reliable.",
        (
            "Beside a 10 mm sphere at rest, its effect differed by more than half "
            "from a finer simulation."
        ),
        "Other sizes and a moving device were not checked.",
        "For research and education, not for choosing or placing a device.",
    )
    #: Weight of the last frame in the measured times.
    _NEWEST: ClassVar[float] = 0.2

    def __init__(
        self, path: Path, flow: LiveFlow, prim_path: Optional[str] = None
    ) -> None:
        """Show a running flow in place of the one that a file holds.

        Args:
            path: USD file of the simulation that ``flow`` continues; it gives the
                colors and the first settings.
            flow: The running flow, with its device chosen and not inserted.
            prim_path: The tetrahedral mesh of the file; its first one with a
                velocity when omitted.
        """
        if prim_path is None:
            prim_path = self._blood_mesh(path)
        super().__init__(path, prim_path)
        solver, device = flow.solver, flow.device
        if solver is None or device is None:
            raise ValueError("The flow must be started and its device chosen")
        self.flow, self._solver, self._device = flow, solver, device
        # The flow runs by itself, not by the clock of the viewer, and the fields
        # of the file are those of another flow.
        self.times, self.timecodes = self.times[:1], self.timecodes[:1]
        self.cut_fields, self.cut_face = [], ""
        self._origin = np.asarray(solver.origin, dtype=np.float64)
        self.tracers = ProcessFlowTracers(self._origin.tolist(), solver.spacing)
        x, y, z = (int(count) + 1 for count in solver.nodes.max(axis=0))
        self._dimensions = (x, y, z)
        # Seeds are spread around the nodes, which else show as columns.
        spread = np.random.default_rng(0).uniform(-0.49, 0.49, solver.node_points.shape)
        self._lumen = (solver.node_points + solver.spacing * spread).astype(np.float32)
        self.cameras["vessel"] = Camera.framing(*self.bounds())
        self.particle_step_s = flow.time_step_s
        self.particle_count = 20000

        #: Whether the flow advances.
        self.running = True
        #: Time steps in a drawn frame; ``None`` for as many as fit.
        self.steps_per_frame: Optional[int] = None
        #: Whether the device is in the flow, or on its way in.
        self.inserted = False
        #: Center [m] and size, relative to the chosen surface, that the device was
        #: last given; the center is ``None`` before the first.
        self.center_m: Optional[NDArray[np.float64]] = None
        self.scale = 1.0
        #: Why the device is not where, or as large as, it was last asked to be.
        self.problem = ""
        #: Simulated time per real time, averaged over some frames.
        self.speed = 0.0
        self._asked: tuple[float, ...] = ()
        # Averages of the real time [s] that a time step takes, and of that which a
        # frame takes besides; the time steps of the last frame and their time [s].
        self._step_s, self._other_s = 0.25 * self.FRAME_S, 0.0
        self._last: tuple[int, float] = (0, 0.0)
        self._device_faces = wp.array(device.faces.ravel(), dtype=wp.int32)
        self._device_drawn = False
        self._load_lattice()

    @classmethod
    def _blood_mesh(cls, path: Path) -> str:
        """Path of the first tetrahedral mesh with a velocity: the file can also
        hold grids and displacements, which are not those of the blood."""
        prims, stage = cls.flow_prims(path), Usd.Stage.Open(str(path))
        for prim_path in prims:
            prim = stage.GetPrimAtPath(prim_path)
            primvar = cls._vector_primvar(prim)
            if prim.IsA(UsdGeom.TetMesh) and primvar is not None:
                name = primvar.GetPrimvarName().removeprefix(FIELD_PREFIX)
                if name.startswith("velocity"):
                    return prim_path
        raise ValueError(f"No tetrahedral mesh with a velocity in {path}")

    # ─────────────────────────── The flow ──────────────────────────────────

    @property
    def shown(self) -> bool:
        """True: the device is inside the vessel also when no flow is drawn."""
        return True

    @property
    def label(self) -> str:
        """What is shown, for a caption."""
        return (
            f"Live flow on a {1e3 * self._solver.spacing:.3g} mm lattice: "
            "an illustration, in slow motion"
        )

    @property
    def status(self) -> str:
        """The phase of the heart beat and the inflow, for a caption."""
        held = ", held" if self.flow.held else ""
        return (
            f"Phase {self.flow.phase:.2f} of the beat{held}, "
            f"inflow {1e6 * self.flow.inlet_flow_m3_s:.0f} mL/s"
        )

    def set_running(self, running: bool) -> None:
        """Let the flow run, or pause it. The device moves only while it runs."""
        self.running = bool(running)
        self._last = (0, 0.0)

    def hold(self, held: bool) -> None:
        """Hold the phase of the heart beat, or let the heart beat on."""
        self.flow.hold(held)

    def reset(self) -> None:
        """Return to the first flow, without the device."""
        self.flow.reset()
        self._leave()
        self._load_lattice()

    def run(self, elapsed_s: float) -> int:
        """Advance the flow by the time steps of a drawn frame.

        Unless :attr:`steps_per_frame` gives their number, it follows from the times
        that the last frames took. Particles take every time step.

        Args:
            elapsed_s: Real time since the last call.

        Returns:
            The number of time steps, zero while the flow is paused.
        """
        if not self.running:
            return 0
        steps, flow_s = self._last
        if steps:
            other_s = max(elapsed_s - flow_s, 0.0)
            speed = steps * self.flow.time_step_s / max(elapsed_s, 1e-6)
            self._other_s += self._NEWEST * (other_s - self._other_s)
            self.speed += self._NEWEST * (speed - self.speed)
        fitting = (self.FRAME_S - self._other_s) / self._step_s
        steps = self.steps_per_frame or int(np.clip(fitting, 1, self.MAX_STEPS))

        seeds = None
        if self.mode == "particles":
            key, seeds = self._seed_points(self.particle_count)
        if seeds is not None:
            self._prepare_particles(key, seeds)

        def follow() -> None:
            """Move the particles by the time step just queued."""
            self._load_lattice()
            self._move_particles(seeds, self.flow.time_step_s)

        started = time.perf_counter()
        result = self.flow.advance(steps, None if seeds is None else follow)
        flow_s = time.perf_counter() - started
        self._load_lattice()
        self._step_s += self._NEWEST * (flow_s / steps - self._step_s)
        self._last = (steps, flow_s)
        if result["recovered"]:
            self._leave()
            self.problem = "The flow became unstable and was reset without the device"
        return steps

    def _load_lattice(self) -> None:
        """Copy the present velocity of the lattice to the grid of the tracers."""
        solver = self._solver
        self.tracers.load_lattice(
            solver.node_index,
            solver.fluid_flag,
            solver.u,
            solver.speed_unit,
            self._dimensions,
        )
        self._lines = ((), None)

    def _load(self) -> bool:
        """The grid already holds the present flow; see :meth:`run`."""
        return True

    def _step_particles(self, seeds: Any) -> None:
        """Nothing: the particles were moved by :meth:`run`."""

    # ─────────────────────────── The device ────────────────────────────────

    @property
    def radius_m(self) -> float:
        """Radius [m] that the device was last given."""
        return self.scale * self._device.radius

    def insert(self) -> None:
        """Put the device where it was last, or near the middle of the vessel."""
        if self.center_m is not None:
            self._ask(self.center_m, self.scale)
        if self.center_m is None or self.problem:
            free_mm = self.flow.free_place_mm(self.scale)
            if free_mm is None:
                self.problem = "The device is too large for the vessel"
                return
            self._ask(1e-3 * free_mm, self.scale)
        self.inserted = not self.problem

    def remove(self) -> None:
        """Take the device out of the flow."""
        self.flow.remove()
        self._leave()

    def move(self, center_m: NDArray[np.float64]) -> None:
        """Move the inserted device, unless it does not fit there; see
        :attr:`problem`."""
        if self.inserted:
            self._ask(np.array(center_m, dtype=np.float64), self.scale)

    def drop(self) -> None:
        """End a drag: the device stays where it was last accepted."""
        self._asked, self.problem = (), ""

    def set_radius(self, radius_m: float) -> None:
        """Resize the device, unless it does not fit; see :attr:`problem`."""
        scale = radius_m / self._device.radius
        if self.inserted and self.center_m is not None:
            self._ask(self.center_m, scale)
        else:
            self.scale, self.problem, self._asked = scale, "", ()

    def _ask(self, center_m: NDArray[np.float64], scale: float) -> None:
        """Ask the flow once for a position and size of the device."""
        asked = (*center_m.tolist(), scale)
        if asked == self._asked:
            return
        self._asked = asked
        try:
            self.flow.place(1e3 * center_m, scale)
        except ValueError as error:
            self.problem = str(error)
        else:
            self.problem, self.center_m, self.scale = "", center_m, scale
            self.cameras["device"] = Camera.framing(
                center_m - self.CLOSE_M, center_m + self.CLOSE_M
            )

    def _leave(self) -> None:
        """The device is no longer in the flow."""
        self.inserted, self.problem, self._asked = False, "", ()

    # ─────────────────────────── Drawing ───────────────────────────────────

    def draw(self, target: DrawTarget) -> None:
        """Send the device and the tracers to a viewer."""
        device = self._device
        shown = device.scale > 0
        if shown or self._device_drawn:
            points = device.center + device.scale * device.points
            target.log_mesh(
                "device",
                wp.array(points, dtype=wp.vec3),
                self._device_faces,
                color=self.REFUSED_COLOR if self.problem else self.DEVICE_COLOR,
                dynamic=True,
                hidden=not shown,
            )
        self._device_drawn = shown
        super().draw(target)
