"""Release utility for fresh blind-fold predictions from the archived tensors.

See CHECKPOINTS.csv for experiment settings and docs/predictions.md for
output paths and columns. Archived predictions stay unchanged.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from experiments.adapt_blind import device, molecule_task, rna_task, rna_task5
from model.gat_gcn_rna import GAT_GCN_RNA
from utils.load_tasks import load_tasks


def read_json(path):
    with open(path, encoding="utf-8-sig") as stream:
        return json.load(stream)


def get_rna_config(fold, record):
    info = read_json(record["evidence"])
    if fold in (1, 5):
        return 5e-5, info["final_test_shuffle_seed"]
    if fold == 2:  # Candidate inferred from a separate metrics file.
        return info["reg_lr"], info["test_seed"]
    cfg = info["config"]
    return cfg["reg_lr"], cfg["shuffle_seed" if fold == 3 else "test_shuffle_seed"]


def main():
    with open("CHECKPOINTS.csv", newline="", encoding="utf-8-sig") as stream:
        records = {row["experiment"]: row for row in csv.DictReader(stream)
                   if row["experiment"].startswith("cold_")}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=sorted(records))
    parser.add_argument("--seed", type=int, help="Override the initial RNG seed")
    args = parser.parse_args()
    case = args.experiment
    record = records[case]
    print(case, record["weights"], record["attribution"])
    fold = int(case[-1])
    is_rna = case.startswith("cold_rna")
    source = Path(record["evaluation_data"])
    tasks = load_tasks(source)
    steps = int(record["test_steps"])
    if is_rna:
        lr, support_seed = get_rna_config(fold, record)
        index = source.parent / f"cold_rna{fold}_test_tasks.txt"
        ids = index.read_text(encoding="utf-8-sig").split()
        initial_seed = 2
    else:
        config = read_json(record["prediction"])
        initial_seed = support_seed = config["seed"]
        lr = config["reg_lr"]
        ids = sorted(tasks)
        if set(ids) != set(config["per_task"]):
            raise ValueError("The task names differ from the archived predictions.")
    seed = initial_seed if args.seed is None else args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    net = GAT_GCN_RNA().to(device)
    state = torch.load(record["weights"], map_location=device, weights_only=True)
    net.load_state_dict(state)
    net.eval()
    rows = []
    for tid in ids:
        support, query = tasks[tid]
        if is_rna:
            adapt = rna_task5 if fold == 5 else rna_task
            y, pred = adapt(net, support, query, lr, steps, device, shuffle_seed=support_seed)
        else:
            # Only the sweep seed survives for folds 4 and 5.
            draw = random.randint(0, 2**31) if fold in (4, 5) else support_seed
            y, pred = molecule_task(net, support, query, lr, steps, draw,
                                    use_adaptive=fold != 1)
        for i, (truth, estimate) in enumerate(zip(y, pred, strict=True)):
            rows.append((tid, i, float(truth), float(estimate)))
    dest = Path("runs/blind") / f"{case}_seed{seed}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task_id", "query_index", "true_pKd", "pred_pKd"])
        writer.writerows(rows)
    print(f"Saved {len(rows)} query predictions to {dest}")


if __name__ == "__main__":
    main()
