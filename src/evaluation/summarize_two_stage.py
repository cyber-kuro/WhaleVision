"""Aggregate saved two-stage fold results without retraining."""
import argparse
import json
from pathlib import Path

SEEDS = (42, 0, 1)
STAGES = ("head_only", "fine_tuned")
DEFAULT_DIR = Path(__file__).resolve().parents[2] / "experiments/resnet_two_stage/two_stage"


def summarize_results(directory):
    totals = {stage: {seed: {"whales_found": 0, "false_alarms": 0}
                      for seed in SEEDS} for stage in STAGES}
    for fold in range(5):
        for seed in SEEDS:
            path = Path(directory) / f"fold{fold}_seed{seed}.json"
            run = json.loads(path.read_text(encoding="utf-8"))
            if (run["fold"], run["seed"]) != (fold, seed):
                raise ValueError(f"Fold/seed mismatch: {path}")
            for stage in STAGES:
                for metric in ("whales_found", "false_alarms"):
                    value = run[stage][metric]
                    if type(value) is not int or value < 0:
                        raise ValueError(f"Invalid {stage}.{metric}: {path}")
                    totals[stage][seed][metric] += value
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    totals = summarize_results(args.directory)
    for stage in STAGES:
        for seed in SEEDS:
            row = totals[stage][seed]
            print(f"{stage} seed {seed}: {row['whales_found']} whales, "
                  f"{row['false_alarms']} false alarms")


if __name__ == "__main__":
    main()
