"""Compare the phase-averaged flow past the sphere between lattices.

Differences are relative to the change that the sphere makes in the first run named,
the reference, from one diameter upstream to five downstream: a flow without the
sphere scores 1. They are summed over the phases before they are divided, and given in
mm/s too. The velocity is compared over the whole beat and over systole, the
phases whose root-mean-square speed without the sphere is above half its largest value.
Each spacing's flow without the sphere is compared too, if its run exists, relative to
the flow::

  python compare_tubes.py 0.1875_s0 1 0.75 0.5 0.375 0.25 --empty 0.25_s0_empty
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sampling import rms_mm_s, systole

OUTPUT = Path(__file__).resolve().parent / "output"
#: Beats of the force record that are discarded, as for the velocity.
SKIP = 2


class Run:
    """The records of one tube run."""

    def __init__(self, name: str) -> None:
        """Read ``output/tube_<name>.npz``."""
        data = np.load(OUTPUT / f"tube_{name}.npz")
        self.valid, self.beats = data["valid"], data["velocity"]
        self.drag = data["force"][SKIP:, :, 2]

    def velocity(self, valid: np.ndarray) -> np.ndarray:
        """Return the velocity of every beat at the points *valid* in all runs."""
        return np.asarray(self.beats[:, :, valid[self.valid]], dtype=np.float64)


def main() -> None:
    """Compare every named run with the first one and print the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", help="reference first, such as 0.25_s0 1")
    parser.add_argument(
        "--empty", help="run without the sphere to compare with; default: <first>_empty"
    )
    arguments = parser.parse_args()
    names: list[str] = arguments.names
    without = arguments.empty or f"{names[0]}_empty"
    runs = {name: Run(name) for name in [*names, without]}
    empties = {name: f"{name}_empty" for name in names}
    for name in empties.values():
        if (OUTPUT / f"tube_{name}.npz").exists():
            runs[name] = Run(name)
    valid = np.all([run.valid for run in runs.values()], axis=0)
    norm = np.linalg.norm
    velocity = {name: run.velocity(valid) for name, run in runs.items()}
    mean = {name: beats.mean(axis=0) for name, beats in velocity.items()}
    reference, none = names[0], mean[without]
    change = norm(mean[reference] - none)
    early = systole(none)
    early_change = norm((mean[reference] - none)[early])
    drag = runs[reference].drag.mean(axis=0)
    result: dict[str, object] = {
        "points": int(valid.sum()),
        "reference": reference,
        "sphere_change_over_flow": float(change / norm(none)),
        "flow_mm_s": rms_mm_s(none, early),
        "sphere_change_mm_s": rms_mm_s(mean[reference] - none, early),
    }
    for name in names:
        own = runs[name].drag
        beats = velocity[name]
        spread = norm(beats - beats.mean(axis=0)) / np.sqrt(
            (len(beats) - 1) * len(beats)
        )
        result[name] = {
            "velocity": float(norm(mean[name] - mean[reference]) / change),
            "velocity_scatter": float(spread / change),
            "velocity_systole": float(
                norm((mean[name] - mean[reference])[early]) / early_change
            ),
            "velocity_mm_s": rms_mm_s(mean[name] - mean[reference], early),
            "peak_drag_mN": float(own.mean(axis=0).max()),
            "peak_drag_beats_mN": own.max(axis=1).tolist(),
            "drag_curve": float(norm(own.mean(axis=0) - drag) / norm(drag)),
        }
        if empties[name] in runs:
            result[empties[name]] = float(norm(mean[empties[name]] - none) / norm(none))
    text = json.dumps(result, indent=2)
    path = OUTPUT / f"tube_comparison_{'_vs_'.join(names)}.json"
    path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
