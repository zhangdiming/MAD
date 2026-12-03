from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_controls
import class_damage
import compare_mismatch_fraction

analyze_controls.PUBLISHED[:] = ["PLCI"]

if __name__ == "__main__":
    which = sys.argv.pop(1) if len(sys.argv) > 1 else ""
    mains = {"analyze": analyze_controls.main, "classdamage": class_damage.main,
             "halving": compare_mismatch_fraction.main}
    if which not in mains:
        raise SystemExit("first argument: " + " | ".join(mains))
    raise SystemExit(mains[which]())
