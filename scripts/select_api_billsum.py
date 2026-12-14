#!/usr/bin/env python3
"""Choose k for the API's BillSum arm at each N from the validation outputs (scripts/api_stage_b_billsum.sh).

Rule, as for the local arm: highest mean ROUGE-L F1 over all val(N) bills, a tie goes to the smaller k. An empty
answer scores 0. The grid is {1, 2, 3}; bill length limits k to 3 (L-36), so it is not extended.

    python scripts/select_api_billsum.py --dir runs/api_stage_b_billsum --inputs runs/api_inputs --out sel.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.train.summarise import rouge_l_scores  # noqa: E402

GRID = (1, 2, 3)
_NAME = re.compile(r"^openai_n(\d+)_k(\d+)\.jsonl$")
Scorer = Callable[[Sequence[Optional[str]], Sequence[str]], List[float]]


def _lines(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def select(out_dir: Path, inputs: Path, scorer: Scorer = rouge_l_scores) -> Dict[str, dict]:
    scores: Dict[int, Dict[int, float]] = {}
    for f in sorted(out_dir.iterdir()):
        m = _NAME.match(f.name)
        if not m:
            continue
        n, k = int(m.group(1)), int(m.group(2))
        golds = {r["id"]: r["output"] for r in _lines(inputs / f"billsum_n{n}" / "val.jsonl")}
        preds = {r["item_id"]: r["parsed"] for r in _lines(f)}
        if set(preds) != set(golds):
            raise SystemExit(f"{f.name}: {len(set(golds) - set(preds))} of {len(golds)} validation items missing "
                             f"(rerun api_stage_b_billsum.sh)")
        ids = list(golds)
        per_item = scorer([preds[i] for i in ids], [golds[i] for i in ids])
        scores.setdefault(n, {})[k] = sum(per_item) / len(per_item)
    result = {}
    for n, per_k in sorted(scores.items()):
        if set(per_k) != set(GRID):
            raise SystemExit(f"N={n}: grid incomplete, k={sorted(set(GRID) - set(per_k))} not run")
        best = max(per_k, key=lambda k: (per_k[k], -k))
        result[f"openai|n{n}"] = {"k": best, "retriever": "tfidf", "val_rouge_l": per_k[best],
                                  "per_k": {str(k): per_k[k] for k in GRID},
                                  "at_grid_edge": best in (GRID[0], GRID[-1])}
    if not result:
        raise SystemExit("no validation outputs found")
    return result


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    result = select(a.dir, a.inputs)
    a.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
