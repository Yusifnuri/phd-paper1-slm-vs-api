"""Greedy generation with LoRA adapters on vLLM, for the fine-tuned summarisation arm (L-44).

Why: Hugging Face `generate` needed about 2.4-3.8 s per bill in the pilot of 2026-11-28, the vLLM
engine of the local ICL arm 0.43 s (results/billsum-2026-11-28/README.md).

The caller passes PROMPT TOKEN IDS (src.train.billsum.prompt_ids), so the prompt is the one the
adapter was trained on; vLLM applies no chat template. Decoding is greedy, stop ids and the output
cap are the caller's.

Two ways to use it: `AdapterEngine` in a process that has not touched CUDA (src/final/run_final.py),
or `generate_in_subprocess` from the training process, after it has released its model.

[U] Nothing here has run against vllm: the server has 0.13.0 and the Mac has none. Argument names
(enable_lora, max_lora_rank, LoRARequest, generate with prompt_token_ids, lora_request) must be
confirmed by scripts/compare_gen_engines.py on the server before any arm is tuned with this engine.
DoRA adapters are not served by vLLM and are refused.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from src.icl.generate import hide_broken_flash_attn

ENGINES = ("hf", "vllm")
MAX_MODEL_LEN = 16384   # longest train bill about 8,000 tokens plus 1,024 new; over-long prompts raise
MAX_LORA_RANK = 64      # the tuning-bar sensitivity uses ranks up to 32
ROOT = Path(__file__).resolve().parents[2]


def check_adapter_supported(adapter_dir: str | Path) -> None:
    cfg = Path(adapter_dir) / "adapter_config.json"
    if not cfg.exists():
        raise FileNotFoundError(f"{cfg} is missing: not a saved adapter")
    if json.loads(cfg.read_text(encoding="utf-8")).get("use_dora"):
        raise ValueError("vLLM does not serve DoRA adapters; use --gen-engine hf for DoRA")


class AdapterEngine:
    """One vLLM engine serving the base model with any of `adapters` (name -> directory)."""

    def __init__(self, model: str, adapters: Mapping[str, str], *, max_model_len: int = MAX_MODEL_LEN,
                 gpu_memory_utilization: float = 0.85, llm: Any = None,
                 sampling_cls: Optional[Callable] = None, lora_cls: Optional[Callable] = None):
        if not adapters:
            raise ValueError("no adapters")
        for d in adapters.values():
            check_adapter_supported(d)
        self.model, self.adapters = model, {k: str(Path(v).resolve()) for k, v in adapters.items()}
        self._ids = {name: i + 1 for i, name in enumerate(sorted(self.adapters))}  # 0 means base model
        self._kw = dict(max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                        dtype="bfloat16", seed=0, enable_lora=True, max_lora_rank=MAX_LORA_RANK)
        self._llm, self._sampling_cls, self._lora_cls = llm, sampling_cls, lora_cls

    def load(self) -> "AdapterEngine":
        if self._llm is None:
            hide_broken_flash_attn()
            from vllm import LLM  # lazy: only the GPU server has it

            self._llm = LLM(model=self.model, **self._kw)
        if self._sampling_cls is None:
            from vllm import SamplingParams

            self._sampling_cls = SamplingParams
        if self._lora_cls is None:
            from vllm.lora.request import LoRARequest

            self._lora_cls = LoRARequest
        return self

    def generate(self, name: str, prompt_ids: Sequence[Sequence[int]], stop_ids: Sequence[int],
                 max_new_tokens: int) -> List[Dict[str, Any]]:
        """Same shape as src.train.evaluate.generate_predictions: text, input_tokens, output_tokens
        (without the stop token), stopped (False means the cap cut the output)."""
        self.load()
        params = self._sampling_cls(temperature=0.0, max_tokens=max_new_tokens, stop_token_ids=list(stop_ids))
        outs = self._llm.generate([{"prompt_token_ids": list(p)} for p in prompt_ids], params, use_tqdm=False,
                                  lora_request=self._lora_cls(name, self._ids[name], self.adapters[name]))
        if len(outs) != len(prompt_ids):
            raise RuntimeError(f"vLLM returned {len(outs)} outputs for {len(prompt_ids)} prompts")
        stops, res = set(stop_ids), []
        for p, o in zip(prompt_ids, outs):
            c = o.outputs[0]
            ids = list(c.token_ids)
            while ids and ids[-1] in stops:
                ids.pop()
            res.append({"text": c.text, "input_tokens": len(p), "output_tokens": len(ids),
                        "stopped": c.finish_reason != "length"})
        return res


def run_job(job: Mapping[str, Any], engine: Optional[AdapterEngine] = None) -> Dict[str, Any]:
    """Generate every prompt with every adapter of a job. Returns outputs and timings."""
    t0 = time.perf_counter()
    engine = (engine or AdapterEngine(job["model"], job["adapters"])).load()
    load_seconds = time.perf_counter() - t0
    out: Dict[str, Any] = {"load_seconds": load_seconds, "adapters": {}}
    for name in job["adapters"]:
        t = time.perf_counter()
        gens = engine.generate(name, job["prompt_ids"], job["stop_ids"], job["max_new_tokens"])
        out["adapters"][name] = {"outputs": gens, "seconds": time.perf_counter() - t}
    return out


def generate_in_subprocess(model: str, adapters: Mapping[str, str], prompt_ids: Sequence[Sequence[int]],
                           stop_ids: Sequence[int], max_new_tokens: int) -> Dict[str, Any]:
    """run_job in a fresh Python process, so vLLM starts without the caller's CUDA state."""
    with tempfile.TemporaryDirectory() as tmp:
        job, out = Path(tmp) / "job.json", Path(tmp) / "out.json"
        job.write_text(json.dumps({"model": model, "adapters": {k: str(Path(v).resolve()) for k, v in adapters.items()},
                                   "prompt_ids": [list(p) for p in prompt_ids], "stop_ids": list(stop_ids),
                                   "max_new_tokens": max_new_tokens}), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "src.icl.adapter_generate", str(job), str(out)], cwd=ROOT, check=True)
        return json.loads(out.read_text(encoding="utf-8"))


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2:
        print("usage: python -m src.icl.adapter_generate JOB.json OUT.json", file=sys.stderr)
        return 2
    result = run_job(json.loads(Path(argv[0]).read_text(encoding="utf-8")))
    Path(argv[1]).write_text(json.dumps(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
