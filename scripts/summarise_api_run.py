#!/usr/bin/env python3
"""Summarise API runner outputs (validation rows): accuracy, tokens, billed cost, drift, repeat agreement.

    python scripts/summarise_api_run.py runs/api_smoke/openai_first20.jsonl runs/api_smoke/openai_first200.jsonl
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.api.config import load_specs  # noqa: E402


def load(path: str | Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def summarise(records: Sequence[Dict[str, Any]], spec) -> Dict[str, Any]:
    if not records:
        raise ValueError("no records")
    n = len(records)
    inp, out = [r["input_tokens"] for r in records], [r["output_tokens"] for r in records]
    cost = sum(i * spec.input_usd_per_mtok + o * spec.output_usd_per_mtok for i, o in zip(inp, out)) / 1e6
    extra = [r["extra"] for r in records]
    return {"n": n, "accuracy": sum(r["parse_ok"] and r["parsed"] == r["gold"] for r in records) / n,
            "unparseable": sum(not r["parse_ok"] for r in records),
            "mean_input_tokens": statistics.fmean(inp), "mean_output_tokens": statistics.fmean(out),
            "max_output_tokens": max(out), "billed_usd_sync": cost, "billed_usd_batch": cost * spec.batch_discount,
            "model_ids_returned": sorted({str(e.get("model_id_returned")) for e in extra}),
            "provider_extras": sorted({k for e in extra for k in e if k.startswith("provider_")}),
            "finish_or_stop": sorted({str(e.get("provider_finish_reason", e.get("provider_stop_reason"))) for e in extra}),
            "reasoning_tokens_seen": sorted({str(e[k]) for e in extra for k in e if "reason" in k and "token" in k}),
            "median_latency_ms": statistics.median(r["latency_ms"] for r in records if r["latency_ms"] is not None)}


def agreement(a: Sequence[Dict[str, Any]], b: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Share of identical predictions on the items two runs have in common (flip-rate evidence)."""
    pb = {r["item_id"]: r["prediction"].strip() for r in b}
    common = [r for r in a if r["item_id"] in pb]
    if not common:
        return None
    same = sum(r["prediction"].strip() == pb[r["item_id"]] for r in common)
    return {"common_items": len(common), "identical_share": same / len(common)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    specs = load_specs()
    runs = {f: load(f) for f in a.files}
    for f, recs in runs.items():
        spec = specs[recs[0]["extra"]["provider"]]
        print(f, json.dumps(summarise(recs, spec), indent=1))
    files = list(runs)
    if len(files) >= 2:
        print("agreement of first two files:", agreement(runs[files[0]], runs[files[1]]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
