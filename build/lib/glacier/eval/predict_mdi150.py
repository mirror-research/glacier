# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Mirror.
"""Run Glacier 4B on a locally rebuilt MDI-150 manifest and save one prediction file per case.

The output folder is the input that `python -m glacier.eval mdi150` scores.
"""
import argparse, hashlib, json
from pathlib import Path
from glacier.actions import native_score

FIELDS = ("operation_correct", "coordinate_correct", "joint_strict", "invalid")


def prediction_name(case_id):
    return hashlib.sha256(case_id.encode()).hexdigest()[:20] + ".json"


def write_predictions(manifest, output, predict_fn):
    """predict_fn(goal, image, history) -> raw model text. Returns the number of files written."""
    rows = json.loads(Path(manifest).read_text(encoding="utf-8-sig"))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        raw = predict_fn(row["goal"], row["image"], row.get("history", []))
        m = native_score(raw, row)
        record = {"id": row["id"], "operation": row["operation"], "gold": row["gold"], "raw": raw,
                  "metrics": {f: m[f] for f in FIELDS}}
        (out / prediction_name(row["id"])).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, help="manifest built by the MDI-150 reconstruct_local.py script")
    p.add_argument("--snapshot", required=True, help="local OS-Atlas-Pro-4B foundation folder")
    p.add_argument("--adapter", required=True, help="local Glacier-4B adapter folder")
    p.add_argument("--output", required=True, help="folder for the prediction files")
    a = p.parse_args()
    from glacier.model import load_local, predict
    loaded = load_local(a.snapshot, a.adapter)
    n = write_predictions(a.manifest, a.output, lambda goal, image, history: predict(loaded, goal, image, history)["raw"])
    print(f"Wrote {n} predictions to {a.output}")


if __name__ == "__main__":
    main()
