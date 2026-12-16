"""API-arm held-out path, offline: toy data, toy embedder and a fake batch client in a temporary repository."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "icl"))
sys.path.insert(0, str(ROOT / "scripts"))
from icl_helpers import ToyEmbedder, WORDS, toy_billsum_loader, toy_loader  # noqa: E402

from src.api import run as api_run  # noqa: E402
from src.api.clients import BATCH_DONE, BATCH_FAILED, BATCH_PENDING, BatchResult, ChatClient, Completion  # noqa: E402
from src.api.config import ModelSpec  # noqa: E402
from src.api.prompts import Example  # noqa: E402
from src.final import api_arm as aa, ledger, run_final as rf  # noqa: E402
from src.train import data  # noqa: E402

SPEC = ModelSpec(provider="openai", model_id="gpt-6-luna", model_id_source="x", model_id_confirmed=True,
                 input_usd_per_mtok=0.10, output_usd_per_mtok=0.50, batch_discount=0.5, price_source="x",
                 price_read_date="2026-11-27", logprobs=False, supports_temperature=True, token_multiplier=1.0,
                 chars_per_token=4.0)
SEL = {"banking77": {f"openai|n{n}": {"k": 8, "val_accuracy": 0.9, "per_k": {}, "extend_with": None}
                     for n in (200, 1000, 3000)},
       "billsum": {f"openai|n{n}": {"k": 2, "retriever": "tfidf", "val_rouge_l": 0.4, "per_k": {}}
                   for n in (200, 1000)}}
B77_KEY = "banking77|gpt-6-luna|icl_retrieved|n200|stratified"
SUM_KEY = "billsum|gpt-6-luna|icl_retrieved|n200|random"
B77_ZS = "banking77|gpt-6-luna|zero_shot|n0|none"
SUM_ZS = "billsum|gpt-6-luna|zero_shot|n0|none"


def frozen_arms():
    return aa.freeze_entries(SPEC, SEL, {"banking77": "a" * 64, "billsum": "b" * 64}, ToyEmbedder().name)


class FakeBatchClient(ChatClient):
    """Answers from the query words; can refuse batches, drop items, fail items and stay pending."""
    provider = "openai"

    def __init__(self, refuse=0, pending_polls=0, fail_items=(), drop_items=(), truncate=False):
        super().__init__(SPEC, sdk=object())
        self.batches, self.refuse, self.pending_polls = {}, refuse, pending_polls
        self.fail_items, self.drop_items, self.truncate = dict(fail_items), set(drop_items), truncate
        self.submitted, self.seen = [], {}
        self.polls = 0

    def _make_sdk(self):
        raise AssertionError

    def complete(self, prompt, max_output_tokens):
        raise AssertionError("the held-out path uses batches only")

    def batch_submit(self, requests, max_output_tokens):
        bid = f"b{len(self.submitted)}"
        self.submitted.append(bid)
        self.batches[bid] = list(requests)
        return bid

    def batch_status(self, batch_id):
        self.polls += 1
        if self.refuse:
            self.refuse -= 1
            return BATCH_FAILED
        if self.pending_polls:
            self.pending_polls -= 1
            return BATCH_PENDING
        return BATCH_DONE

    @staticmethod
    def answer(prompt):
        query = prompt.user.rsplit("Input:", 1)[-1]
        if "bill" in query:
            return "This bill concerns " + query.split()[2]
        return next((lab for lab, w in WORDS.items() if w in query), "card_arrival")

    def batch_collect(self, batch_id):
        out = []
        for cid, p in self.batches[batch_id]:
            q = p.user.rsplit("Input:", 1)[-1].strip().split("\n")[0].strip()
            if any(q.startswith(x) for x in self.drop_items):
                continue
            if q in self.fail_items:  # fails in the first `rounds` batches that contain this text
                if batch_id not in self.seen.setdefault(q, []):
                    self.seen[q].append(batch_id)
                if len(self.seen[q]) <= self.fail_items[q]:
                    out.append(BatchResult(cid, None, error="server_error"))
                    continue
            status = "incomplete" if self.truncate else "completed"
            out.append(BatchResult(cid, Completion(self.answer(p), len(p.user) // 4, 3, None, {"id": cid},
                                                   SPEC.model_id, {"status": status})))
        return list(reversed(out))


def toy_prepare(tmp):
    def prep(config, train_loader=None):
        loader = toy_billsum_loader if config["task"] == "billsum" else toy_loader
        return aa.prepare(config, embedder=ToyEmbedder(), cache_dir=str(tmp / "emb"), train_loader=loader)
    return prep


def cfg(key, r=1, sampling=None):
    return rf.make_config(key, frozen_arms()[key], r, sampling)


def git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@x",
                           "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *a],
                          check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path):
    """A repository with committed API configs, a fingerprint of the toy validation rows and all three tags."""
    config = cfg(B77_KEY)
    rows, loader = rf.validation_loader(config, toy_loader, 40)
    r = tmp_path / "repo"
    r.mkdir()
    p = aa.Paths(r, r / "final_configs.json", r / "frozen_arms.json", r / "test_reads.jsonl",
                 r / "fp.json", r / "out", r / "state")
    p.frozen_arms.write_text(json.dumps(frozen_arms()), encoding="utf-8")
    h = ledger.config_hash(config)
    p.final_configs.write_text(json.dumps({"schema": 1, "frozen_arms_sha256": aa.tuning.file_hash(str(p.frozen_arms)),
                                           "configs": {h: {"task": "banking77", "arm_family": "B", "config": config}}}))
    p.fingerprint.write_text(json.dumps({"banking77": {"sha256": rows["hash"], "n": rows["n"]}}))
    git(r, "init", "-q")
    git(r, "add", "-A")
    git(r, "commit", "-q", "-m", "c")
    for t in ("prereg-v1", "arms-A", "arms-B"):
        git(r, "tag", "-a", t, "-m", t)
    p.out_dir.mkdir()
    return p, h, config, loader


def runner(p, h, config, loader, client, tmp, **kw):
    s = aa.Settings(max_usd=kw.pop("max_usd", 100.0), chunk_tokens=kw.pop("chunk_tokens", 4_000_000),
                    inflight_tokens=kw.pop("inflight_tokens", 20_000_000), poll_s=0)
    return aa.Runner([(h, config)], p, client, s, prepare_fn=toy_prepare(tmp), loader=loader,
                     train_loader=toy_loader, sleep=lambda s: None, **kw)


def predictions(p, h, config):
    return [json.loads(x) for x in p.prediction_path(h, config).read_text().splitlines()]


# ---------------------------------------------------------------- freeze and configurations

def test_freeze_has_one_arm_per_cell_and_refuses_an_open_edge():
    arms = frozen_arms()
    assert len(arms) == 5 + 2 and arms[B77_KEY]["retriever"] == "toy@0" and arms[SUM_KEY]["retriever"] == "tfidf"
    for key in (B77_ZS, SUM_ZS):
        z = arms[key]
        assert z["technique"] == "zero_shot" and z["k"] == 0 and z["retriever"] is None and z["selection"] is None
        assert z["temperature"] == 0 and z["system_prompt_sha256"] == arms[key.replace(
            "zero_shot|n0|none", "icl_retrieved|n200|" + ("stratified" if "banking" in key else "random"))][
            "system_prompt_sha256"]
    assert arms[B77_KEY]["temperature"] == 0 and arms[B77_KEY]["max_output_tokens"] == 32
    assert aa.spec_of(arms[B77_KEY]) == SPEC
    bad = json.loads(json.dumps(SEL))
    bad["banking77"]["openai|n1000"]["extend_with"] = 128
    with pytest.raises(aa.ApiArmError):
        aa.freeze_entries(SPEC, bad, {"banking77": "", "billsum": ""}, "toy@0")
    with pytest.raises(aa.ApiArmError):
        aa.freeze_entries(SPEC, {"banking77": SEL["banking77"]}, {"banking77": ""}, "toy@0")


def test_configs_match_the_local_cells_and_are_family_b(tmp_path):
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps(frozen_arms()))
    out = tmp_path / "configs.json"
    assert aa.write_configs(frozen, out) == 3 * 8 + 3 + 2 * 5 + 2
    entries = json.loads(out.read_text())["configs"]
    assert {e["arm_family"] for e in entries.values()} == {"B"}
    zs = [e["config"] for e in entries.values() if e["config"]["technique"] == "zero_shot"]
    assert sorted((c["task"], c["n"], c["replicate"]) for c in zs) == [("banking77", 0, 1), ("billsum", 0, 1)]
    order = aa.ordered(entries)
    assert [c["replicate"] for _, c in order] == sorted(c["replicate"] for _, c in order)
    assert aa.write_configs(frozen, out) == 39  # same content: accepted
    frozen.write_text(json.dumps({B77_KEY: frozen_arms()[B77_KEY]}))
    with pytest.raises(aa.ApiArmError):
        aa.write_configs(frozen, out)


def test_shots_and_prompts_equal_the_validation_runners(tmp_path):
    prep = toy_prepare(tmp_path)(cfg(B77_KEY))
    texts = ["card arrive when x", "lost stolen phone xx", "exchange rate euro"]
    planned = api_run.plan_items(template="classification", context=aa.context_for("banking77"),
                                 technique="icl_retrieved", k=8, seed=None, pool=list(prep.examples.values()),
                                 items=[Example(str(i), t, "") for i, t in enumerate(texts)], embedder=ToyEmbedder(),
                                 cache_dir=str(tmp_path / "emb"), verbalised_confidence=False)
    assert prep.shots(texts) == [p.shot_ids for p in planned]
    assert [prep.prompt(t, s) for t, s in zip(texts, prep.shots(texts))] == [p.prompt for p in planned]
    import run_api_billsum
    sp = toy_prepare(tmp_path)(cfg(SUM_KEY))
    q = ["bill about water water act number 3"]
    ref = [[e.id for e in reversed(s)] for s in run_api_billsum.TfidfRetriever(list(sp.examples.values())).top_k_many(q, 2)]
    assert sp.shots(q) == ref


# ---------------------------------------------------------------- running

def test_run_reads_once_and_writes_records_without_a_score(repo, tmp_path):
    p, h, config, loader = repo
    client = FakeBatchClient(pending_polls=2)
    done = runner(p, h, config, loader, client, tmp_path).run()
    assert len(done) == 1 and "accuracy" not in done[0] and done[0]["n_eval"] == 40
    reads = [json.loads(x) for x in p.ledger.read_text().splitlines()]
    assert len(reads) == 1 and reads[0]["arm_family"] == "B" and reads[0]["arms_tags"] == ["arms-A", "arms-B"]
    recs = predictions(p, h, config)
    pool = data.make_splits(1200, 1, sampling="stratified", labels=toy_loader()[1]).pool(200)
    assert {r["extra"]["pool_hash"] for r in recs} == {data.indices_hash(pool)}
    assert all(r["item_id"].startswith("banking77-heldout-") and r["extra"]["k"] == 8 for r in recs)
    assert sum(r["parsed"] == r["gold"] for r in recs) == 40
    assert not list(p.state_dir.glob("*.json"))
    assert runner(p, h, config, loader, FakeBatchClient(), tmp_path).run() == []  # done: no second read
    assert len(p.ledger.read_text().splitlines()) == 1


def test_stopped_process_resumes_without_a_second_read(repo, tmp_path):
    p, h, config, loader = repo

    def stop(_):
        raise KeyboardInterrupt
    client = FakeBatchClient(pending_polls=5)
    with pytest.raises(KeyboardInterrupt):
        aa.Runner([(h, config)], p, client, aa.Settings(max_usd=100, poll_s=0), prepare_fn=toy_prepare(tmp_path),
                  loader=loader, train_loader=toy_loader, sleep=stop).run()
    assert len(client.submitted) == 1
    client.pending_polls = 0
    done = aa.Runner([(h, config)], p, client, aa.Settings(max_usd=100, poll_s=0), prepare_fn=toy_prepare(tmp_path),
                     loader=lambda: (_ for _ in ()).throw(AssertionError("second read")),
                     train_loader=toy_loader, sleep=lambda s: None).run()
    assert len(done) == 1 and len(client.submitted) == 1
    assert len(p.ledger.read_text().splitlines()) == 1


def test_refused_batch_is_sent_again_with_a_lower_limit(repo, tmp_path):
    p, h, config, loader = repo
    client = FakeBatchClient(refuse=1)
    r = runner(p, h, config, loader, client, tmp_path)
    done = r.run()
    assert len(client.submitted) == 2 and r.inflight_cap == 10_000_000
    assert done[0]["batch_ids_refused"] == ["b0"] and done[0]["n_eval"] == 40


def test_failed_items_are_retried_then_recorded_invalid(repo, tmp_path):
    p, h, config, loader = repo
    rows, _ = rf.validation_loader(config, toy_loader, 40)
    first, second = rows["texts"][0], rows["texts"][1]
    client = FakeBatchClient(fail_items={first: 1, second: 99})
    done = runner(p, h, config, loader, client, tmp_path).run()
    recs = {r["item_id"]: r for r in predictions(p, h, config)}
    n_second = rows["texts"][:40].count(second)
    assert len(client.submitted) == 1 + 2  # the first text recovers at the first retry, the second never
    bad = [r for r in recs.values() if r["extra"].get("provider_status") == "error"]
    assert len(bad) == n_second and all(r["parse_ok"] is False and r["prediction"] == "" for r in bad)
    assert done[0]["n_request_errors"] == n_second and done[0]["n_eval"] == 40


def test_truncated_answers_are_invalid(repo, tmp_path):
    p, h, config, loader = repo
    done = runner(p, h, config, loader, FakeBatchClient(truncate=True), tmp_path).run()
    assert done[0]["n_truncated"] == 40 and done[0]["n_unparseable"] == 40


def test_small_chunks_and_inflight_limit(repo, tmp_path):
    p, h, config, loader = repo
    client = FakeBatchClient()
    tok = aa.prompt_tokens(SPEC, toy_prepare(tmp_path)(config).prompt("card arrive when", []))
    done = runner(p, h, config, loader, client, tmp_path, chunk_tokens=tok * 30, inflight_tokens=tok * 30).run()
    assert len(client.submitted) >= 2 and done[0]["n_eval"] == 40


def test_budget_stops_before_the_read(repo, tmp_path):
    p, h, config, loader = repo
    r = runner(p, h, config, loader, FakeBatchClient(), tmp_path, max_usd=1e-9)
    assert r.run() == [] and len(r.pending) == 1
    assert not p.ledger.exists() or p.ledger.read_text() == ""


def test_zero_shot_prompt_has_no_examples_and_equals_the_validation_runner(tmp_path):
    texts = ["card arrive when x", "exchange rate euro"]
    prep = toy_prepare(tmp_path)(cfg(B77_ZS))
    assert prep.pool is None and prep.shots(texts) == [[], []]
    planned = api_run.plan_items(template="classification", context=aa.context_for("banking77"),
                                 technique="zero_shot", k=0, seed=None, pool=[],
                                 items=[Example(str(i), t, "") for i, t in enumerate(texts)], embedder=None,
                                 cache_dir=str(tmp_path / "emb"), verbalised_confidence=False)
    assert [prep.prompt(t, []) for t in texts] == [p.prompt for p in planned]


@pytest.mark.parametrize("task", ["banking77", "billsum"])
def test_zero_shot_dry_run_writes_valid_records(tmp_path, task):
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps(frozen_arms()))
    key = B77_ZS if task == "banking77" else SUM_ZS
    loader = toy_loader if task == "banking77" else toy_billsum_loader
    res = aa.dry_run(cfg(key), frozen, tmp_path / "dry", FakeBatchClient(), limit=12,
                     prepare_fn=toy_prepare(tmp_path), train_loader=loader, sleep=lambda s: None, poll_s=0)
    assert res[0]["n_eval"] == 12 and res[0]["split"] == "validation-dryrun"
    recs = [json.loads(x) for x in next((tmp_path / "dry" / "predictions").glob("*.jsonl")).read_text().splitlines()]
    assert all(r["technique"] == "zero_shot" and r["n_budget"] == 0 and r["extra"]["k"] == 0 for r in recs)
    assert all(r["extra"]["retrieved_ids"] == [] and r["extra"]["pool_hash"] is None for r in recs)


def test_dry_run_billsum_scores_rouge(tmp_path):
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps(frozen_arms()))
    res = aa.dry_run(cfg(SUM_KEY), frozen, tmp_path / "dry", FakeBatchClient(), limit=12,
                     prepare_fn=toy_prepare(tmp_path), train_loader=toy_billsum_loader, sleep=lambda s: None, poll_s=0)
    assert res[0]["split"] == "validation-dryrun" and res[0]["n_eval"] == 12 and res[0]["rouge_l"] > 0.5
    recs = [json.loads(x) for x in next((tmp_path / "dry" / "predictions").glob("*.jsonl")).read_text().splitlines()]
    assert all(0 <= r["extra"]["rouge_l"] <= 1 and "max_jaccard_to_pool" in r["extra"] for r in recs)
    assert all(len(r["extra"]["retrieved_ids"]) == 2 for r in recs)
