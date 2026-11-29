#!/usr/bin/env python3
"""Hugging Face `generate` against vLLM for one saved BillSum adapter, on validation bills (L-44).

    python scripts/compare_gen_engines.py --adapter-dir runs/.../<run id> --n-bills 50 --out runs/engines.json

Run once on the server before any arm is tuned with --gen-engine vllm. It answers: do the vLLM
arguments work, are the summaries close to the Hugging Face ones (identical share, ROUGE-L of each
against gold, length), and how much faster is it. Validation rows only; the test split is never read.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def compare(hf: Sequence[Dict[str, Any]], vllm: Sequence[Dict[str, Any]], golds: Sequence[str],
            hf_seconds: float, vllm_seconds: float, rouge_fn) -> Dict[str, Any]:
    """Agreement and speed of two engines' outputs for the same prompts."""
    if not (len(hf) == len(vllm) == len(golds)) or not golds:
        raise ValueError("the two engines and the golds must cover the same non-empty item list")
    a, b = [g["text"].strip() for g in hf], [g["text"].strip() for g in vllm]
    ra, rb = rouge_fn(a, list(golds)), rouge_fn(b, list(golds))
    diff = [y - x for x, y in zip(ra, rb)]

    def med_tokens(gens):
        return statistics.median(g["output_tokens"] for g in gens)

    return {"n": len(golds), "identical_share": sum(x == y for x, y in zip(a, b)) / len(a),
            "rouge_l_hf": statistics.fmean(ra), "rouge_l_vllm": statistics.fmean(rb),
            "rouge_l_diff_mean": statistics.fmean(diff),
            "rouge_l_between_engines": statistics.fmean(rouge_fn(b, a)),
            "median_output_tokens_hf": med_tokens(hf), "median_output_tokens_vllm": med_tokens(vllm),
            "hit_cap_hf": sum(not g["stopped"] for g in hf), "hit_cap_vllm": sum(not g["stopped"] for g in vllm),
            "hf_seconds": hf_seconds, "vllm_seconds_incl_load": vllm_seconds,
            "speedup_incl_load": hf_seconds / vllm_seconds if vllm_seconds > 0 else None}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter-dir", type=Path, required=True)
    ap.add_argument("--model", default="qwen3-4b")
    ap.add_argument("--n-bills", type=int, default=50)
    ap.add_argument("--hf-batch", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.icl.adapter_generate import check_adapter_supported, generate_in_subprocess
    from src.train import billsum, evaluate, registry, summarise

    check_adapter_supported(a.adapter_dir)
    hf_id = registry.resolve(a.model).hf_id
    texts, golds = billsum.load_train_split()
    idx = list(billsum.make_splits(1).val)[: a.n_bills]
    tok = AutoTokenizer.from_pretrained(hf_id)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stops = summarise.summary_stop_ids(tok, golds)
    queries = [texts[i] for i in idx]

    base = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16, device_map={"": 0})
    model = PeftModel.from_pretrained(base, str(a.adapter_dir))
    t0 = time.perf_counter()
    hf = evaluate.generate_predictions(model, tok, queries, stops, pad_id, a.hf_batch, billsum.MAX_NEW_TOKENS,
                                       prompt_fn=billsum.prompt_ids, use_cache=True)
    hf_seconds = time.perf_counter() - t0
    del model, base
    gc.collect()
    torch.cuda.empty_cache()

    t0 = time.perf_counter()
    res = generate_in_subprocess(hf_id, {"final": str(a.adapter_dir)}, [billsum.prompt_ids(tok, q) for q in queries],
                                 stops, billsum.MAX_NEW_TOKENS)
    vllm_seconds = time.perf_counter() - t0
    result = compare(hf, res["adapters"]["final"]["outputs"], [golds[i] for i in idx], hf_seconds,
                     vllm_seconds, summarise.rouge_l_scores)
    result.update(adapter_dir=str(a.adapter_dir), vllm_load_seconds=res["load_seconds"],
                  vllm_generate_seconds=res["adapters"]["final"]["seconds"], eval_split="validation")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
