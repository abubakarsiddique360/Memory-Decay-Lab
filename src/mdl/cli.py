"""CLI: sweep one churn level, or print the policy card."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiments import build_world, run_world, summarise
from .policies import LAMBDAS, PolicySpec

POLICY_CARD = (
    ("yearly (birth date, legal name)", 0.0005),
    ("monthly (address, phone, plan)", 0.002),
    ("weekly (price, availability)", 0.005),
)


def cmd_sweep(args: argparse.Namespace) -> None:
    policies = [PolicySpec(f"decay-{lam:g}", "decay", lam=lam)
                for lam in LAMBDAS]
    if args.budget == "pruned":
        policies += [PolicySpec(f"decay-{lam:g}-pruned", "decay", lam=lam, prune=True)
                     for lam in LAMBDAS if lam > 0]
    frames = [run_world(build_world(args.churn, args.interference, seed), seed, policies)
              for seed in range(args.seeds)]
    import pandas as pd

    frame = pd.concat(frames, ignore_index=True)
    table = summarise(frame)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
    print(table[["churn", "policy", "accuracy", "contamination", "tokens"]].round(3).to_string())


def cmd_policy_card(args: argparse.Namespace) -> None:
    _ = args
    print("weight = exp(-lambda * age_days / 30)")
    print()
    for label, lam in POLICY_CARD:
        print(f"  {label:<34} lambda = {lam:g}")
    print("  never above 0.05: permanent facts die and accuracy falls below no decay")


def cmd_fit(args: argparse.Namespace) -> None:
    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    print(json.dumps(metrics["lambda_star"], indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="mdl")
    sub = ap.add_subparsers(required=True)

    s = sub.add_parser("sweep", help="run one churn level")
    s.add_argument("--churn", default="medium", choices=("slow", "medium", "fast"))
    s.add_argument("--budget", default="matched", choices=("matched", "pruned"))
    s.add_argument("--interference", action="store_true")
    s.add_argument("--seeds", type=int, default=3)
    s.add_argument("--out", default="")
    s.set_defaults(func=cmd_sweep)

    p = sub.add_parser("policy-card", help="print the decay rule")
    p.set_defaults(func=cmd_policy_card)

    f = sub.add_parser("fit", help="show lambda-star from a finished run")
    f.add_argument("--metrics", default="results/metrics.json")
    f.set_defaults(func=cmd_fit)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
