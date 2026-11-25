"""Frozen ResNet-18 head, then fine-tuning, on the Experiment 1 folds.

Usage: python -m src.integration.compare_two_stage
The rules are fixed in docs/RESNET18_PROTOCOL.md.
"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.evaluation.inference import collect_predictions
from src.integration.compare import SEEDS, summarize
from src.integration.compare_resnet import EXPECTED, pick_threshold, pool, prepare
from src.models.training import fit, set_seed
from src.models.transfer import build_resnet18
from src.preprocessing import CandidateCropDataset
from src.preprocessing.download import RAW_DIR

STAGES = ("head_only", "fine_tuned")


def hold_batchnorm(model):
    """Keep BatchNorm statistics fixed, even when fit() calls model.train()."""
    layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    for layer in layers:
        layer.eval()
        layer.train = lambda mode=True, layer=layer: layer
    return layers


def unfreeze(model, batchnorm_layers):
    """Make every layer trainable again."""
    for parameter in model.parameters():
        parameter.requires_grad = True
    for layer in batchnorm_layers:
        del layer.train


def run_one(data, root, seed, pretrained, device, checkpoint, epochs=(5, 10)):
    """Train the head, fine-tune everything, and test after each stage."""
    set_seed(seed)
    train_loader = DataLoader(
        CandidateCropDataset(data["train"], root, training=True),  # augmentation on
        batch_size=16,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(CandidateCropDataset(data["val"], root), batch_size=16)
    test_loader = DataLoader(CandidateCropDataset(data["test"], root), batch_size=16)

    def train_and_score(parameters, lr, n_epochs):
        history = fit(
            model, train_loader, val_loader, torch.optim.Adam(parameters, lr=lr),
            nn.CrossEntropyLoss(), n_epochs, checkpoint, device,
        )
        best = torch.load(checkpoint, map_location=device)  # best validation F1
        model.load_state_dict(best["model_state_dict"])
        checkpoint.unlink()
        val = collect_predictions(model, val_loader, device=device)
        threshold = pick_threshold(
            [r["label"] for r in val], [r["whale_probability"] for r in val]
        )
        probability = {
            r["candidate_id"]: r["whale_probability"]
            for r in collect_predictions(model, test_loader, device=device)
        }
        kept = [r for r in data["test"] if probability[r["candidate_id"]] >= threshold]
        return {
            "threshold": threshold,
            "best_epoch": best["epoch"],
            "history": history,
            "test_scores": probability,
            **summarize(kept, data["test_boxes"]),
        }

    # Stage 1: only the new last layer learns.
    model = build_resnet18(pretrained=pretrained, freeze_backbone=True).to(device)
    layers = hold_batchnorm(model)
    head_only = train_and_score(model.fc.parameters(), 1e-3, epochs[0])

    # Stage 2: continue from the best head with every layer learning slowly.
    unfreeze(model, layers)
    fine_tuned = train_and_score(model.parameters(), 1e-4, epochs[1])
    return {
        "fold": data["fold"], "seed": seed,
        "head_only": head_only, "fine_tuned": fine_tuned,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RAW_DIR / "Sythentic_SRW_Data")
    parser.add_argument("--output", type=Path, default=Path("data/processed/comparison_two_stage"))
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output = args.output / "two_stage"
    output.mkdir(parents=True, exist_ok=True)

    prepared = prepare(args.root)
    for name, expected in EXPECTED.items():
        if pool([data[name] for data in prepared]) != expected:
            raise SystemExit(f"{name} differs from Experiment 1")
    print("Candidates match Experiment 1. Device:", device, flush=True)

    runs = []
    for data in prepared:
        for seed in SEEDS:
            path = output / f"fold{data['fold']}_seed{seed}.json"
            if not path.exists():
                result = run_one(data, args.root, seed, True, device, output / "current.pt")
                path.write_text(json.dumps(result, indent=2))
            run = json.loads(path.read_text())
            runs.append(run)
            for stage in STAGES:
                r = run[stage]
                print(f"fold {run['fold']} seed {seed} {stage}: {r['whales_found']}/{r['whales']}"
                      f" whales, {r['false_alarms']} false alarms", flush=True)

    summary = {}
    for stage in STAGES:
        totals = {s: pool([r[stage] for r in runs if r["seed"] == s]) for s in SEEDS}
        summary[stage] = {
            **{f"seed_{s}": total for s, total in totals.items()},
            "group_1_whales_found": {r["seed"]: r[stage]["whales_found"] for r in runs if r["fold"] == 0},
            "helps": all(
                t["whales_found"] >= 224 and t["false_alarms"] < 40 for t in totals.values()
            ),
        }
    (output / "summary.json").write_text(json.dumps({"summary": summary, "runs": runs}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
