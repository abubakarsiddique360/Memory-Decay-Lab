"""CLI for the scale experiment.

    python -m mdl.gpu.scale --sizes 1000,100000,1000000 --queries 500
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dense import run_scale


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--sizes", default="1000,100000,1000000")
    ap.add_argument("--lambdas", default="0,0.0005,0.001,0.002,0.005,0.01,0.02,0.05")
    ap.add_argument("--queries", type=int, default=500)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/scale.json")
    args = ap.parse_args(argv)

    sizes = [int(s) for s in args.sizes.split(",")]
    lambdas = [float(s) for s in args.lambdas.split(",")]
    result = run_scale(args.model, sizes, lambdas, n_queries=args.queries, device=args.device)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
