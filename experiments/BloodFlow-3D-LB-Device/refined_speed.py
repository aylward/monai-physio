"""Measure how much flow a 1 mm aorta with a finer box computes in one frame.

The sphere is part of the wall and rests. A sphere that moves is slower than this: the
nodes that it covers and its links would change besides. Run it alone on the GPU::

  python refined_speed.py

The result goes to ``output/refined_speed.json``.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import warp as wp
from compare_refinement import SPANS, RefinedFlow
from compare_spacing import start_flow
from run import OUTPUT

FRAME_MS = 33.3
#: Boxes in diameters from the sphere's center, as in ``compare_refinement.SPANS``.
BOXES = ((), ((-0.75, 1.25),), ((-1.0, 3.0),), SPANS[:1])
#: Launches between two readbacks, and the frames that are timed.
BATCH, FRAMES = 4, 100


def measure(spans: Any) -> dict[str, Any]:
    """Return the nodes and the flow per frame with one choice of boxes."""
    flow, _ = start_flow(1.0, 0.1, False, "rest", flow=RefinedFlow(spans, 0.1))
    solver: Any = flow.solver
    seconds = []
    for _ in range(FRAMES):
        tic = time.perf_counter()
        for _ in range(BATCH):
            solver.launch(flow.inflow_m3_s[0])
        solver.sync()
        seconds.append(time.perf_counter() - tic)
    cost = float(np.median(seconds)) / (BATCH * flow.time_step_s)
    result = {
        "boxes": spans,
        "nodes": [int(getattr(x, "computed", x.n)) for x in solver.lattices()],
        "seconds_per_second_of_flow": cost,
        "flow_ms_per_frame": FRAME_MS / cost,
    }
    print(result, flush=True)
    flow.close()
    return result


def main() -> None:
    """Measure every choice of boxes."""
    result = {"cases": [measure(spans) for spans in BOXES], "gpu": wp.get_device().name}
    text = json.dumps(result, indent=2)
    (OUTPUT / "refined_speed.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
