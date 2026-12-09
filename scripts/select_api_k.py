#!/usr/bin/env python3
"""Choose k for each (API provider, N) from the stage-B validation outputs (scripts/api_stage_b.sh).

Rule, as for the local arms (src/icl/cli.py::select_k): highest validation accuracy over all N-validation items;
a tie goes to the smaller k. A winner on an edge of the grid gets one more value on that side (k=2 or k=128),
once (D-06). Refuses an incomplete grid: a missing answer is not silently counted as wrong.

    python scripts/select_api_k.py --dir runs/api_stage_b --inputs runs/api_inputs --out selection.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

GRID = (4, 8, 16, 32, 64)
LOW_EXT, HIGH_EXT = 2, 128
_NAME = re.compile(r"^(openai|anthropic)_n(\d+)_k(\d+)\.jsonl$")


def _lines(path: Path) -> List[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def accuracies(out_dir: Path, inputs: Path) -> Dict[Tuple[str, int], Dict[int, float]]:
    res: Dict[Tuple[str, int], Dict[int, float]] = {}
    for f in sorted(out_dir.iterdir()):
        m = _NAME.match(f.name)
        if not m:
            continue
        provider, n, k = m.group(1), int(m.group(2)), int(m.group(3))
        want = {r["id"] for r in _lines(inputs / f"b77_n{n}" / "val.jsonl")}
        got = {r["item_id"]: bool(r["parse_ok"]) and r["parsed"] == r["gold"] for r in _lines(f)}
        if set(got) != want:
            raise SystemExit(f"{f.name}: {len(want - set(got))} of {len(want)} validation items missing "
                             f"(rerun api_stage_b.sh)")
        res.setdefault((provider, n), {})[k] = sum(got.values()) / len(want)
    return res


def select(per_k: Dict[int, float]) -> Dict[str, object]:
    missing = set(GRID) - set(per_k)
    if missing:
        raise SystemExit(f"grid incomplete: k={sorted(missing)} not run")
    best = max(per_k, key=lambda k: (per_k[k], -k))
    extend = None
    if best == min(per_k) and LOW_EXT not in per_k:
        extend = LOW_EXT
    elif best == max(per_k) and HIGH_EXT not in per_k:
        extend = HIGH_EXT
    return {"k": best, "val_accuracy": per_k[best], "per_k": {str(k): per_k[k] for k in sorted(per_k)},
            "at_grid_edge": best in (min(per_k), max(per_k)), "extend_with": extend}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--extensions", action="store_true", help="print 'provider N k' lines still to run")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    acc = accuracies(a.dir, a.inputs)
    if not acc:
        raise SystemExit(f"no stage-B outputs in {a.dir}")
    sel = {f"{p}|n{n}": select(v) for (p, n), v in sorted(acc.items())}
    if a.extensions:
        for key, s in sel.items():
            if s["extend_with"]:
                p, n = key.split("|n")
                print(p, n, s["extend_with"])
        return 0
    text = json.dumps(sel, indent=1)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
