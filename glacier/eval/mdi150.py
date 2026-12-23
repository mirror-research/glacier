# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Mirror. Original AndroidControl action schema credited to Google Research; see NOTICE.
"""Recompute the exact recorded MDI-150 metrics; do not drop invalid predictions."""
import json, hashlib
from pathlib import Path
from . import __doc__
from glacier.actions import native_score

def score_saved(manifest, predictions):
 rows=json.loads(Path(manifest).read_text(encoding="utf-8-sig"))
 assert len(rows)==150 and len({r["id"] for r in rows})==150
 assert {op:sum(r["operation"]==op for r in rows) for op in ("CLICK","TYPE","OPEN_APP")}=={"CLICK":70,"TYPE":40,"OPEN_APP":40}
 paths={p.name:p for p in Path(predictions).glob("*.json") if len(p.stem)==20}
 assert len(paths)==150,"Missing or additional predictions"
 metrics=[]
 for row in rows:
  key=hashlib.sha256(row["id"].encode()).hexdigest()[:20]+".json"
  saved=json.loads(paths[key].read_text(encoding="utf-8-sig"))
  assert saved["id"]==row["id"] and saved["operation"]==row["operation"] and saved["gold"]==row["gold"]
  m=native_score(saved["raw"],row)
  for field in ("operation_correct","coordinate_correct","joint_strict","invalid"):
   assert m[field]==saved["metrics"][field],(key,field)
  metrics.append((row,m))
 return {"n":len(metrics),"operation_correct":sum(m["operation_correct"] for r,m in metrics),
 "ground_correct":sum(bool(m["coordinate_correct"]) and m["operation_correct"] for r,m in metrics if r["operation"]=="CLICK"),
 "ground_n":sum(r["operation"]=="CLICK" for r,m in metrics),
 "exact_correct":sum(m["joint_strict"] for r,m in metrics),
 "invalid":sum(m["invalid"] for r,m in metrics)}
