#!/usr/bin/env python3
"""Write the JSONL files the API runner reads (src/api/run.py): pool, validation items and context.

    python scripts/export_api_inputs.py --task banking77 --n 200 --sampling stratified --out-dir runs/api_inputs/b77_n200

Replicate 0 (the tuning replicate): the pool of N examples and the first min(1,000, N) rows of the fixed
validation carve-out, the same rows the other arms are tuned on. Train split only; the test split is never
read. Files: pool.jsonl, val.jsonl ({"id", "input", "output"}), context.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.api import prompts  # noqa: E402
from src.train import billsum, data, task_spec, tuning  # noqa: E402


def export(task: str, n: int, sampling: str, out_dir: Path, replicate: int = 0,
           loader: Optional[Callable[[], Tuple[List[str], List[str]]]] = None) -> Dict[str, int]:
    is_sum = task == "billsum"
    texts, golds = (loader or (billsum.load_train_split if is_sum else data.load_train_split))()
    pool_seed, _ = tuning.replicate_seeds(replicate)
    if is_sum:
        splits, iid = billsum.make_splits(pool_seed), (lambda i: billsum.item_id("train", i))
        context = {"task_description": prompts.BILLSUM_DESCRIPTION}
    else:
        splits, iid = data.make_splits(len(texts), pool_seed, sampling=sampling, labels=golds), data.item_id
        context = {"task_description": prompts.BANKING77_DESCRIPTION, "labels": list(task_spec.BANKING77_LABELS)}
    pool = splits.pool(n)
    val = list(splits.val)[: tuning.val_size(n)]
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, idx in (("pool", pool), ("val", val)):
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for i in idx:
                fh.write(json.dumps({"id": iid(i), "input": texts[i], "output": golds[i]}, ensure_ascii=False) + "\n")
    (out_dir / "context.json").write_text(json.dumps(context, ensure_ascii=False), encoding="utf-8")
    return {"pool": len(pool), "val": len(val)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=("banking77", "billsum"), required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--sampling", choices=("random", "stratified"), default="random")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    print(export(a.task, a.n, a.sampling, a.out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
