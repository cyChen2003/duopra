#!/usr/bin/env python
"""Run Stage 3 (projector-only talker repair).

Example:
    python scripts/train_stage3.py --config config.yaml --max-steps 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from duopra import config as config_mod  # noqa: E402
from duopra import stage3  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--max-steps", "--max-updates", dest="max_steps", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    try:
        overrides = config_mod.parse_overrides(args.set)
    except ValueError as exc:
        parser.error(str(exc))
    config = config_mod.load(args.config, overrides=overrides or None)
    result = stage3.train(
        config, max_steps=args.max_steps, resume=not args.no_resume
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
