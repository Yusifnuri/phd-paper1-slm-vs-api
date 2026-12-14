"""BillSum API arm: TF-IDF retrieval matches the local arm, and the k selection rule. Offline."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from run_api_billsum import TfidfRetriever  # noqa: E402
from select_api_billsum import select  # noqa: E402

from src.api import prompts, run  # noqa: E402
from src.api.prompts import Example  # noqa: E402
from src.icl.render import ShotSelector, render  # noqa: E402
from src.icl.retrievers import tfidf_sims  # noqa: E402

POOL = [Example("p0", "water supply and dams act", "about water"),
        Example("p1", "tax credit for small business", "about tax"),
        Example("p2", "veterans health care act", "about veterans"),
        Example("p3", "business tax relief and credit act", "about relief")]
ITEMS = [Example("v0", "a bill on small business tax credit", "g"), Example("v1", "health care of veterans", "g")]


def test_prompts_equal_local_retrieval_icl(monkeypatch):
    monkeypatch.setattr(run, "Retriever", TfidfRetriever)
    context = {"task_description": prompts.BILLSUM_DESCRIPTION}
    planned = run.plan_items(template="summarisation", context=context, technique="icl_retrieved", k=3, seed=None,
                             pool=POOL, items=ITEMS, embedder=object(), cache_dir=None,
                             verbalised_confidence=False)
    local = ShotSelector("icl_retrieved", POOL, ITEMS,
                         sims=tfidf_sims([e.input for e in POOL], [e.input for e in ITEMS])).shots(3)
    for p, shots, item in zip(planned, local, ITEMS):
        assert p.shot_ids == [s.id for s in shots]
        assert p.prompt.system == render("billsum", shots, item.input).system
        assert p.prompt.user == render("billsum", shots, item.input).user


def _write(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _setup(tmp_path, per_k):
    _write(tmp_path / "in" / "billsum_n200" / "val.jsonl", [{"id": "a", "output": "g"}, {"id": "b", "output": "g"}])
    for k, answers in per_k.items():
        _write(tmp_path / "out" / f"openai_n200_k{k}.jsonl",
               [{"item_id": i, "parsed": p} for i, p in zip("ab", answers)])
    return tmp_path / "out", tmp_path / "in"


def exact(preds, golds):
    return [float(p == g) for p, g in zip(preds, golds)]


def test_tie_goes_to_smaller_k_and_empty_scores_zero(tmp_path):
    out, inputs = _setup(tmp_path, {1: ["g", None], 2: ["g", "g"], 3: ["g", "g"]})
    sel = select(out, inputs, scorer=exact)["openai|n200"]
    assert sel["k"] == 2 and sel["per_k"]["1"] == 0.5 and not sel["at_grid_edge"]


def test_incomplete_grid_or_items_are_refused(tmp_path):
    out, inputs = _setup(tmp_path, {1: ["g", "g"], 2: ["g", "g"]})
    with pytest.raises(SystemExit, match="grid incomplete"):
        select(out, inputs, scorer=exact)
    _write(out / "openai_n200_k3.jsonl", [{"item_id": "a", "parsed": "g"}])
    with pytest.raises(SystemExit, match="missing"):
        select(out, inputs, scorer=exact)
