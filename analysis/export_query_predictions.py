"""Release utility to assemble the 12 archived query exports without PyTorch.

Preserves the sample identifiers of each source file. Molecule JSON arrays
have no explicit sample identifier, so their within-task position is used.
"""
import csv
import json
from pathlib import Path


def query_rows(case, path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix == ".json":
            obj = json.load(stream)
            if case.startswith("cold_mole"):
                for tid, task in obj["per_task"].items():
                    pairs = zip(task["true"], task["pred"], strict=True)
                    for i, (truth, estimate) in enumerate(pairs):
                        yield tid, i, truth, estimate
                return
            rows = obj["predictions"]
        else:
            rows = list(csv.DictReader(stream))
    if case == "independent":
        # The old export includes predictions for support AND query.
        if len(rows) != 48 or rows[10]["Rank"] != "1":
            raise ValueError("Expected the archived TAR 10 + 38 layout")
        for row in rows[10:]:
            yield "Target_19_independent", row["Molecule"], row["true_pKd"], row["pred_pKd"]
        return

    keys = {
        "rsim": ("task_id", "sample_id", "true_value", "predicted_value"),
        "cold_rna3": ("task_id", "sample_idx", "label", "prediction"),
    }.get(case, ("target_rna_id", "sample_idx", "true_pKd", "pred_pKd"))
    for row in rows:
        yield tuple(row[key] for key in keys)


def main():
    with open("CHECKPOINTS.csv", encoding="utf-8-sig", newline="") as stream:
        records = [r for r in csv.DictReader(stream) if r["prediction"]]
    if len(records) != 12:
        raise ValueError("Expected 12 primary prediction files")
    out = Path("runs/archived_queries.csv")
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["experiment", "task_id", "sample_id", "true_pKd", "pred_pKd", "source"])
        for record in records:
            case, source = record["experiment"], record["prediction"]
            for row in query_rows(case, Path(source)):
                writer.writerow([case, *row, source])
    print(out)


if __name__ == "__main__":
    main()
