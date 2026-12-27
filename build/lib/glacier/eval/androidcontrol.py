# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Mirror. Original AndroidControl action schema credited to Google Research; see NOTICE.
"""Earlier pre-DPO Mirror adapter: historical validation subset scorer, not DPO652."""
import json, hashlib
from pathlib import Path
from glacier.actions import legacy_score

def score_saved(manifest,predictions):
 rows=json.loads(Path(manifest).read_text(encoding="utf-8-sig"))
 assert len(rows)==160 and len({r["episode"] for r in rows})==25
 preds={}
 for p in Path(predictions).glob("*.json"):
  x=json.loads(p.read_text(encoding="utf-8-sig"))
  if "id" in x: preds[x["id"]]=x
 assert len(preds)==160
 results=[]
 for r in rows:
  p=preds[r["id"]]
  m=legacy_score(p["raw"],r)
  for k in ("operation_correct","coordinate_correct","joint_official_reference","invalid"):
   assert m[k]==p["metrics"][k],(r["id"],k)
  results.append((r,m))
 return {"n":len(results),"operation_correct":sum(m["operation_correct"] for r,m in results),
 "ground_correct":sum(bool(m["coordinate_correct"]) and m["operation_correct"] for r,m in results if r["operation"] in ("CLICK","LONG_PRESS")),
 "ground_n":sum(r["operation"] in ("CLICK","LONG_PRESS") for r,m in results),
 "step_correct":sum(m["joint_official_reference"] for r,m in results)}
