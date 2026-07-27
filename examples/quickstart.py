"""Run MechAtlas from a NumPy series and a serialized response atlas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mechatlas import MechAtlas, ResponseAtlas, default_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="[time, variables] .npy")
    parser.add_argument("--atlas", type=Path, required=True, help="serialized atlas .npz")
    parser.add_argument("--output", type=Path, required=True, help="result JSON")
    parser.add_argument("--max-lag", type=int, default=2)
    parser.add_argument("--seed", type=int, default=9173)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    data = np.asarray(np.load(args.data, allow_pickle=False), dtype=float)
    atlas = ResponseAtlas.load(args.atlas)
    model = MechAtlas(
        default_config(max_lag=args.max_lag, seed=args.seed),
        atlas,
    )
    result = model.discover(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

