"""vLLM adapter generation with fake engine classes (no vllm, no GPU)."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.icl import adapter_generate as ag

ROOT = Path(__file__).resolve().parents[2]


def adapter(tmp_path, name, **cfg):
    d = tmp_path / name
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps(cfg))
    return str(d)


class FakeLLM:
    def __init__(self):
        self.calls = []

    def generate(self, prompts, params, use_tqdm, lora_request):
        self.calls.append((prompts, params, lora_request))
        out = []
        for i, p in enumerate(prompts):
            capped = i == 1
            ids = [5, 6] if capped else [5, 6, 99]  # 99 is the stop token
            out.append(SimpleNamespace(outputs=[SimpleNamespace(
                text=f"{lora_request[0]} {p['prompt_token_ids'][0]}", token_ids=ids,
                finish_reason="length" if capped else "stop")]))
        return out


def engine(tmp_path, names=("a", "b")):
    llm = FakeLLM()
    e = ag.AdapterEngine("m", {n: adapter(tmp_path, n) for n in names}, llm=llm,
                         sampling_cls=lambda **kw: kw, lora_cls=lambda n, i, p: (n, i, p))
    return e, llm


def test_greedy_prompt_ids_stop_tokens_and_distinct_adapter_ids(tmp_path):
    e, llm = engine(tmp_path)
    out = e.generate("b", [[1, 2], [3]], [99], 1024)
    prompts, params, lora = llm.calls[0]
    assert prompts == [{"prompt_token_ids": [1, 2]}, {"prompt_token_ids": [3]}]
    assert params == {"temperature": 0.0, "max_tokens": 1024, "stop_token_ids": [99]}
    assert lora[:2] == ("b", 2) and lora[2].endswith("/b")
    assert out[0] == {"text": "b 1", "input_tokens": 2, "output_tokens": 2, "stopped": True}
    assert out[1]["stopped"] is False and out[1]["output_tokens"] == 2


def test_run_job_covers_every_adapter(tmp_path):
    e, llm = engine(tmp_path)
    job = {"model": "m", "adapters": e.adapters, "prompt_ids": [[1]], "stop_ids": [99], "max_new_tokens": 8}
    res = ag.run_job(job, engine=e)
    assert set(res["adapters"]) == {"a", "b"} and len(llm.calls) == 2


def test_dora_and_missing_adapters_are_refused(tmp_path):
    with pytest.raises(ValueError, match="DoRA"):
        ag.AdapterEngine("m", {"d": adapter(tmp_path, "d", use_dora=True)})
    with pytest.raises(FileNotFoundError):
        ag.AdapterEngine("m", {"x": str(tmp_path / "nothing")})


def test_engine_comparison_summary():
    spec = importlib.util.spec_from_file_location("cge", ROOT / "scripts/compare_gen_engines.py")
    cge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cge)
    g = lambda t: {"text": t, "output_tokens": len(t.split()), "stopped": True}
    res = cge.compare([g("a b"), g("c")], [g("a b"), g("d")], ["a b", "c"], 10.0, 2.0,
                      lambda p, gold: [float(x == y) for x, y in zip(p, gold)])
    assert res["identical_share"] == 0.5 and res["speedup_incl_load"] == 5.0
    assert res["rouge_l_hf"] == 1.0 and res["rouge_l_vllm"] == 0.5
