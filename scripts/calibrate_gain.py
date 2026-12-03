"""Thin CLI wrapper around ``worldloop.calibrate`` (also available as ``worldloop calibrate``).

Smoke test (<2 s, no GPU weights needed):
    python scripts/calibrate_gain.py --oracle-check --out scratch/cal_smoke
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldloop.calibrate import (  # noqa: E402, F401
    DEFAULT_CONFIGS,
    DEFAULT_FIG_REL,
    DEFAULT_OUT_REL,
    TARGET_DEG_PER_S,
    GainConfig,
    add_calibrate_args,
    build_markdown_table,
    main,
    parse_gain_configs,
    plot_gain_curve,
    run_calibrate,
    score_null_chunk,
    score_turn_chunk,
)

if __name__ == "__main__":
    raise SystemExit(main())
