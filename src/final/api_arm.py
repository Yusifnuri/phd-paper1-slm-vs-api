"""The held-out path for the API arm (family B, GPT-6 Luna retrieval ICL), after tag `arms-B`.

    python -m src.final.api_arm freeze      # selection files -> results/final_api/frozen_arms.json (before tag B)
    python -m src.final.api_arm configs     # -> results/final_api/final_configs.json (before tag B)
    python -m src.final.api_arm estimate    # cost from VALIDATION prompts; no test read, no call
    python -m src.final.api_arm dry-run --config-hash H --limit 20 [--approve-spend]
    python -m src.final.api_arm run --max-usd X --approve-spend

What is frozen (one arm per task and N): provider, model id, prices and their read date, the accepted
sampling setting (temperature 0 only if the live test accepted it), reasoning effort "none", the k chosen on
validation by the frozen rule (scripts/select_api_k.py, scripts/select_api_billsum.py) and the retriever
(bge-small for BANKING77, TF-IDF for BillSum). The configurations are the local arms' cells and replicates
(src/final/run_final.py::list_configs): BANKING77 R=8 per N plus 3 random-pool replicates at N=200; BillSum
R=5 at N=200 and 1,000. Every replicate uses the same pool as the local arms of that replicate.
Zero-shot (pre-registered arm table: every model; no examples, nothing tuned) adds one arm per task and one
configuration each (replicate 1 for identity only: there is no pool, so replicates would repeat the run).

How a configuration is run. Heavy preparation first (pool, retriever); then ONE read through `final_eval`
(the shared ledger `results/final/test_reads.jsonl`, family B needs tags prereg-v1, arms-A and arms-B);
the prompts are built at once and kept with the batch state in runs/final_api/ (not in git), so that
waiting for OpenAI, a stopped process or a reboot never needs a second read. The requests go out as
OpenAI batches of at most `chunk_tokens` estimated tokens, with at most `inflight_tokens` in flight; a
batch that OpenAI refuses (status "failed", nothing is billed) is sent again later with a halved
in-flight limit. Items whose request errored are sent again up to `item_retries` times, then recorded as
invalid (empty answer, counted wrong). A truncated answer is invalid (pre-registration section 13).
A new configuration is started only if its validation-based cost ceiling still fits under `--max-usd`,
so a configuration that has been read is always finished. When every item has a record, the prediction
file is written atomically to results/final_api/predictions/ and a summary WITHOUT a score is appended to
results/final_api/final_runs.jsonl (scores are computed by the analysis, after tag B).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.api import run as api_run
from src.api.clients import BATCH_DONE, BATCH_FAILED, ChatClient, Completion, make_client
from src.api.config import ModelSpec, load_specs
from src.api.cost import estimate_tokens, price_usd
from src.api.prompts import (BANKING77_DESCRIPTION, BILLSUM_DESCRIPTION, Example, Prompt, build_prompt,
                             get_template)
from src.train import billsum, data, env, task_spec, tuning

from . import ledger, run_final
from .final_eval import final_eval

REPO_ROOT = run_final.REPO_ROOT
API_DIR = "results/final_api"
STATE_DIR = "runs/final_api"
STAGE_B_CONFIG = "runs/api_stage_b/config_openai.yaml"  # the config the k tuning ran with (temperature test)
SELECTIONS = {"banking77": "runs/api_stage_b/selection.json",
              "billsum": "runs/api_stage_b_billsum/selection.json"}
PROVIDER = "openai"
TECHNIQUE = "icl_retrieved"
ZERO_SHOT = "zero_shot"  # pre-registered arm table: zero-shot for every model; no pool, no tuning, one run
CELLS = {"banking77": ((200, "stratified"), (1000, "random"), (3000, "random")),
         "billsum": ((200, "random"), (1000, "random"))}
TEMPLATES = {"banking77": "classification", "billsum": "summarisation"}
N_TEST = {"banking77": data.N_TEST, "billsum": 1000}
TFIDF = "tfidf"


class ApiArmError(RuntimeError):
    """Refused before any held-out read or paid call."""


# ---------------------------------------------------------------- freeze and configurations

def context_for(task: str) -> Dict[str, Any]:
    """The template context of export_api_inputs.py, i.e. of the validation runs."""
    if task == "billsum":
        return {"task_description": BILLSUM_DESCRIPTION}
    return {"task_description": BANKING77_DESCRIPTION, "labels": list(task_spec.BANKING77_LABELS)}


def system_prompt_sha256(task: str) -> str:
    p = build_prompt(TEMPLATES[task], [], "x", context_for(task))
    return hashlib.sha256(p.system.encode("utf-8")).hexdigest()


def arm_key(task: str, model_id: str, n: int, sampling: str, technique: str = TECHNIQUE) -> str:
    return f"{task}|{model_id}|{technique}|n{n}|{sampling}"


def zero_shot_key(task: str, model_id: str) -> str:
    return arm_key(task, model_id, 0, "none", ZERO_SHOT)


def is_zero_shot(config_or_arm: Mapping[str, Any]) -> bool:
    return config_or_arm.get("technique") == ZERO_SHOT


def freeze_entries(spec: ModelSpec, selections: Mapping[str, Mapping[str, Any]],
                   selection_hashes: Mapping[str, str], embedder_name: str) -> Dict[str, Dict[str, Any]]:
    """One frozen retrieval-ICL arm per (task, N) from the validation selections, plus one zero-shot arm per
    task (no examples, nothing to tune). Refuses an open grid edge."""
    out: Dict[str, Dict[str, Any]] = {}

    def common(task: str) -> Dict[str, Any]:
        return {"provider": spec.provider, "model_id": spec.model_id, "template": TEMPLATES[task],
                "max_output_tokens": get_template(TEMPLATES[task]).max_output_tokens,
                "mode": "batch", "reasoning_effort": "none",
                "temperature": 0 if spec.supports_temperature else None,
                "system_prompt_sha256": system_prompt_sha256(task),
                "spec": {f.name: getattr(spec, f.name) for f in dataclasses.fields(spec)}}

    for task, cells in CELLS.items():
        sel = selections.get(task)
        if sel is None:
            raise ApiArmError(f"no validation selection for {task} ({SELECTIONS[task]})")
        for n, sampling in cells:
            s = sel.get(f"{PROVIDER}|n{n}")
            if s is None:
                raise ApiArmError(f"{SELECTIONS[task]} has no entry {PROVIDER}|n{n}")
            if s.get("extend_with"):
                raise ApiArmError(f"{task} N={n}: the grid-edge extension k={s['extend_with']} was not run")
            out[arm_key(task, spec.model_id, n, sampling)] = {
                **common(task), "technique": TECHNIQUE,
                "k": int(s["k"]), "retriever": TFIDF if task == "billsum" else embedder_name,
                "selection": {k: v for k, v in s.items() if k != "extend_with"},
                "selection_file_sha256": selection_hashes[task],
            }
        out[zero_shot_key(task, spec.model_id)] = {**common(task), "technique": ZERO_SHOT, "k": 0,
                                                   "retriever": None, "selection": None,
                                                   "selection_file_sha256": None}
    return out


def spec_of(arm: Mapping[str, Any]) -> ModelSpec:
    return ModelSpec(**arm["spec"])


def write_json_new(path: Path, obj: Any) -> None:
    """Write once: an existing file must already hold exactly this content."""
    text = json.dumps(obj, indent=1, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ApiArmError(f"{path} exists with different content; it is frozen")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_configs(frozen: Path, out: Path) -> int:
    arms = tuning.load_arms(str(frozen))
    if not arms:
        raise ApiArmError(f"no frozen API arms in {frozen}")
    icl = {k: v for k, v in arms.items() if not is_zero_shot(v)}
    # Zero-shot has no pool, so replicates would only repeat the same prompts: one run per task (replicate 1).
    zero = [run_final.make_config(k, v, 1) for k, v in sorted(arms.items()) if is_zero_shot(v)]
    configs = {}
    for c in run_final.list_configs(icl) + zero:
        configs[ledger.config_hash(c)] = {"task": c["task"], "arm_family": "B", "config": c,
                                          "note": f"{c['arm_key']} r{c['replicate']} pool={c['sampling']}"}
    write_json_new(out, {"schema": 1, "frozen_arms_sha256": tuning.file_hash(str(frozen)), "configs": configs})
    return len(configs)


def ordered(entries: Mapping[str, Mapping[str, Any]]) -> List[Tuple[str, Dict[str, Any]]]:
    """Replicate-major (pre-registration section 8): if the money runs out, cells keep equal replicates.
    Random-pool N=200 replicates come after the cells of the same replicate."""
    def key(kv):
        c = kv[1]["config"]
        return (c["replicate"], c["sampling"] != c["arm_sampling"], c["task"] != "banking77", c["n"])
    return [(h, e["config"]) for h, e in sorted(entries.items(), key=key)]


# ---------------------------------------------------------------- preparation (no held-out data)

class TfidfRetriever:
    """TF-IDF over the whole bill text, most similar first, ties by pool order (as scripts/run_api_billsum.py)."""

    def __init__(self, pool: Sequence[Example]):
        self.pool = list(pool)

    def top_k_many(self, queries: Sequence[str], k: int) -> List[List[Example]]:
        from src.icl.retrievers import tfidf_sims

        if not queries or k <= 0:
            return [[] for _ in queries]
        sims = tfidf_sims([e.input for e in self.pool], list(queries))
        return [[self.pool[i] for i in np.argsort(-row, kind="stable")[:k]] for row in sims]


@dataclasses.dataclass
class Prepared:
    config: Dict[str, Any]
    pool: Optional[run_final.Pool]  # None for zero-shot
    examples: Dict[str, Example]
    retriever: Any

    def shots(self, texts: Sequence[str]) -> List[List[str]]:
        """Shot ids per query, nearest LAST (as src/api/run.py::plan_items)."""
        k = int(self.config["arm"]["k"])
        if k == 0 or self.retriever is None:
            return [[] for _ in texts]
        return [[e.id for e in reversed(s)] for s in self.retriever.top_k_many(list(texts), k)]

    def prompt(self, text: str, shot_ids: Sequence[str]) -> Prompt:
        task = self.config["task"]
        return build_prompt(TEMPLATES[task], [self.examples[i] for i in shot_ids], text, context_for(task))


def prepare(config: Mapping[str, Any], *, embedder=None, cache_dir: str = "runs/emb_cache",
            train_loader: Optional[Callable] = None) -> Prepared:
    arm = config["arm"]
    if arm["system_prompt_sha256"] != system_prompt_sha256(config["task"]):
        raise ApiArmError("the system prompt differs from the one the arm was frozen with")
    if is_zero_shot(config):
        return Prepared(dict(config), None, {}, None)
    pool = run_final.load_pool(config, train_loader)
    is_sum = config["task"] == "billsum"
    iid = (lambda i: billsum.item_id("train", i)) if is_sum else data.item_id
    examples = [Example(iid(i), t, g) for i, t, g in zip(pool.indices, pool.texts, pool.labels)]
    if arm["retriever"] == TFIDF:
        retriever = TfidfRetriever(examples)
    else:
        from src.api.retrieval import Retriever, SentenceTransformerEmbedder
        emb = embedder or SentenceTransformerEmbedder()
        if emb.name != arm["retriever"]:
            raise ApiArmError(f"arm was frozen with retriever {arm['retriever']}, embedder is {emb.name}")
        retriever = Retriever(examples, emb, cache_dir)
    return Prepared(dict(config), pool, {e.id: e for e in examples}, retriever)


def prompt_tokens(spec: ModelSpec, prompt: Prompt) -> int:
    return estimate_tokens(prompt.n_chars, spec)


def ceiling_usd(spec: ModelSpec, in_tokens: int, n_items: int, max_out: int) -> float:
    return price_usd(spec, in_tokens, n_items * max_out, batch=True)


def validation_estimate(prep: Prepared, n_test: int, train_loader: Optional[Callable] = None) -> Dict[str, Any]:
    """Cost of one configuration from its validation rows, scaled to the held-out size. No test read."""
    rows, _ = run_final.validation_loader(prep.config, train_loader)
    texts = rows["texts"][:n_test]
    spec, max_out = spec_of(prep.config["arm"]), int(prep.config["arm"]["max_output_tokens"])
    tok = sum(prompt_tokens(spec, prep.prompt(t, s)) for t, s in zip(texts, prep.shots(texts)))
    tok = round(tok * n_test / len(texts))
    return {"n_items": n_test, "input_tokens": tok, "usd_batch_ceiling": ceiling_usd(spec, tok, n_test, max_out)}


# ---------------------------------------------------------------- state of one configuration

@dataclasses.dataclass
class Settings:
    max_usd: float
    inflight_tokens: int = 20_000_000
    min_inflight_tokens: int = 1_000_000
    chunk_tokens: int = 4_000_000
    submit_attempts: int = 4
    item_retries: int = 2
    poll_s: float = 60.0


class Job:
    """One configuration in progress: the held-out items, prompts' shot ids, batches and records so far."""

    def __init__(self, cfg_hash: str, config: Mapping[str, Any], state_dir: Path):
        self.h, self.config = cfg_hash, dict(config)
        self.state_path = state_dir / f"{cfg_hash[:16]}.json"
        self.records_path = state_dir / f"{cfg_hash[:16]}.records.jsonl"
        self.raw_path = state_dir / f"{cfg_hash[:16]}.raw.jsonl"
        self.state: Dict[str, Any] = {}
        self.prep: Optional[Prepared] = None

    @property
    def spec(self) -> ModelSpec:
        return spec_of(self.config["arm"])

    def load(self) -> "Job":
        self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
        return self

    def save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def records(self) -> Dict[str, Dict[str, Any]]:
        if not self.records_path.exists():
            return {}
        out = {}
        for ln in self.records_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                out[r["item_id"]] = r
        return out

    def items(self) -> Dict[str, Dict[str, Any]]:
        return {it["item_id"]: it for it in self.state["items"]}

    def chunks(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        return [c for c in self.state["chunks"] if status is None or c["status"] == status]

    def make_chunks(self, item_ids: Sequence[str], settings: Settings) -> None:
        items, spec = self.items(), self.spec
        max_out = int(self.config["arm"]["max_output_tokens"])
        cur: List[str] = []
        tok = 0

        def close():
            if cur:
                self.state["chunks"].append({
                    "id": f"c{len(self.state['chunks'])}", "item_ids": list(cur), "tokens": tok,
                    "usd_ceiling": ceiling_usd(spec, tok, len(cur), max_out),
                    "status": "todo", "batch_id": None, "attempts": 0, "batch_ids_failed": []})

        for iid in item_ids:
            t = items[iid]["tokens"]
            if cur and tok + t > settings.chunk_tokens:
                close()
                cur, tok = [], 0
            cur.append(iid)
            tok += t
        close()

    def prompt_of(self, item: Mapping[str, Any]) -> Prompt:
        return self.prep.prompt(item["input"], item["shot_ids"])

    def write_record(self, item: Mapping[str, Any], comp: Completion, mode: str = "batch") -> None:
        cfg, spec = self.config, self.spec
        planned = api_run.PlannedItem(Example(item["item_id"], item["input"], item["gold"]),
                                      self.prompt_of(item), list(item["shot_ids"]))
        rec = api_run._record(run_id=run_final._rid(cfg), spec=spec, task=cfg["task"], technique=cfg["technique"],
                              n_budget=cfg["n"], seed=None, planned=planned, completion=comp,
                              template=cfg["arm"]["template"], context=context_for(cfg["task"]),
                              verbalised_confidence=False, mode=mode, k=int(cfg["arm"]["k"]))
        with open(self.raw_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"item_id": item["item_id"], "raw": comp.raw}, ensure_ascii=False, default=str) + "\n")
        with open(self.records_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def cleanup(self) -> None:
        for p in (self.state_path, self.records_path):
            p.unlink(missing_ok=True)


def invalid_completion(model_id: str, error: str) -> Completion:
    return Completion(text="", input_tokens=0, output_tokens=0, latency_ms=None,
                      raw={"error": error[:2000]}, model_id=model_id, extra={"status": "error"})


# ---------------------------------------------------------------- the scheduler

@dataclasses.dataclass(frozen=True)
class Paths:
    repo: Path
    final_configs: Path
    frozen_arms: Path
    ledger: Path
    fingerprint: Path
    out_dir: Path
    state_dir: Path

    @classmethod
    def default(cls, repo: Path = REPO_ROOT) -> "Paths":
        d = repo / API_DIR
        return cls(repo, d / "final_configs.json", d / "frozen_arms.json",
                   repo / run_final.FINAL_DIR / "test_reads.jsonl", repo / "results" / "test_split_fingerprint.json",
                   d, repo / STATE_DIR)

    def prediction_path(self, cfg_hash: str, config: Mapping[str, Any]) -> Path:
        return self.out_dir / "predictions" / f"{cfg_hash[:16]}__{run_final._rid(config)}.jsonl"


def _log(msg: str) -> None:
    print(f"{dt.datetime.now().strftime('%H:%M')} {msg}", flush=True)


class Runner:
    def __init__(self, jobs: Sequence[Tuple[str, Mapping[str, Any]]], paths: Paths, client: ChatClient,
                 settings: Settings, *, prepare_fn: Callable[[Mapping[str, Any]], Prepared] = prepare,
                 loader: Optional[Callable] = None, train_loader: Optional[Callable] = None,
                 split: str = run_final.SPLIT_REAL, rerun_reason: Optional[str] = None,
                 rerun_detail: Optional[str] = None, sleep: Callable[[float], None] = time.sleep):
        self.paths, self.client, self.s = paths, client, settings
        self.prepare_fn, self.loader, self.train_loader, self.split = prepare_fn, loader, train_loader, split
        self.rerun_reason, self.rerun_detail, self.sleep = rerun_reason, rerun_detail, sleep
        paths.state_dir.mkdir(parents=True, exist_ok=True)
        self.pending: List[Job] = []
        self.active: List[Job] = []
        self.done: List[Dict[str, Any]] = []
        for h, c in jobs:
            if paths.prediction_path(h, c).exists():
                continue
            job = Job(h, c, paths.state_dir)
            if job.state_path.exists():
                job.load()
                job.prep = prepare_fn(job.config)
                self.active.append(job)
            else:
                self.pending.append(job)
        self.inflight_cap = settings.inflight_tokens
        self.stop_starting = False
        runs = paths.out_dir / "final_runs.jsonl"  # money already spent by earlier runs of this split
        self.prior_usd = sum(json.loads(ln).get("usd_batch", 0.0) for ln in
                             (runs.read_text(encoding="utf-8").splitlines() if runs.exists() else [])
                             if ln.strip() and json.loads(ln).get("split") == split)

    def committed_usd(self) -> float:
        """Spent before (actual), plus the ceiling of every batch of the configurations in progress."""
        return (self.prior_usd + sum(d.get("usd_batch", 0.0) for d in self.done)
                + sum(c["usd_ceiling"] for j in self.active for c in j.chunks()))

    def inflight_tokens(self) -> int:
        return sum(c["tokens"] for j in self.active for c in j.chunks("submitted"))

    def start(self, job: Job) -> bool:
        """Validation-based ceiling first; then the one held-out read; then all prompts are planned.
        Returns False, before any read, if the ceiling does not fit under max_usd."""
        job.prep = self.prepare_fn(job.config)
        est = validation_estimate(job.prep, N_TEST[job.config["task"]], self.train_loader)
        if self.committed_usd() + est["usd_batch_ceiling"] > self.s.max_usd:
            _log(f"budget: not starting {job.config['arm_key']} r{job.config['replicate']} "
                 f"(ceiling ${est['usd_batch_ceiling']:.2f}, committed ${self.committed_usd():.2f}, "
                 f"limit ${self.s.max_usd:.2f}); nothing read")
            self.stop_starting = True
            return False
        read = final_eval(
            job.config, task=job.config["task"], repo_root=self.paths.repo,
            final_configs_path=self.paths.final_configs, frozen_arms_path=self.paths.frozen_arms,
            ledger_path=self.paths.ledger, fingerprint_path=self.paths.fingerprint, loader=self.loader,
            rerun_reason=self.rerun_reason if self.rerun_reason else None, rerun_detail=self.rerun_detail)
        items = run_final.items_from(job.config["task"], read.data)
        shots = job.prep.shots([i.text for i in items])
        spec = job.spec
        job.state = {"config_hash": job.h, "ledger_run_id": read.record["run_id"], "split": self.split,
                     "git_commit": read.record["git_commit"], "started_utc": env.utc_now(), "chunks": [],
                     "errors": {}, "items": []}
        for it, sh in zip(items, shots):
            row = {"item_id": it.item_id, "index": it.index, "input": it.text, "gold": it.gold, "shot_ids": sh}
            row["tokens"] = prompt_tokens(spec, job.prep.prompt(it.text, sh))
            job.state["items"].append(row)
        job.make_chunks([r["item_id"] for r in job.state["items"]], self.s)
        job.save()
        self.active.append(job)
        _log(f"read {job.config['arm_key']} r{job.config['replicate']} pool={job.config['sampling']}: "
             f"{len(items)} items, {len(job.chunks())} batches")
        return True

    def poll(self, job: Job) -> None:
        for ch in job.chunks("submitted"):
            status = self.client.batch_status(ch["batch_id"])
            if status == BATCH_FAILED:
                ch["attempts"] += 1
                ch["batch_ids_failed"].append(ch["batch_id"])
                ch["status"], ch["batch_id"] = "todo", None
                self.inflight_cap = max(self.s.min_inflight_tokens, self.inflight_cap // 2)
                _log(f"batch refused by the provider ({ch['batch_ids_failed'][-1]}); in-flight limit now "
                     f"{self.inflight_cap:,} tokens")
                if ch["attempts"] >= self.s.submit_attempts:
                    job.save()
                    raise RuntimeError(f"{job.h[:12]} {ch['id']}: refused {ch['attempts']} times; state kept")
                job.save()
                continue
            if status != BATCH_DONE:
                continue
            items, have = job.items(), job.records()
            by_cid = dict(zip(ch["custom_ids"], ch["item_ids"]))
            got = set()
            retry: List[str] = []
            for res in self.client.batch_collect(ch["batch_id"]):
                iid = by_cid.get(res.custom_id)
                if iid is None or iid in have or iid in got:
                    continue
                got.add(iid)
                if res.completion is not None:
                    job.write_record(items[iid], res.completion)
                else:
                    retry.append(iid)
                    job.state["errors"].setdefault(iid, []).append(res.error or "error")
            for iid in ch["item_ids"]:
                if iid not in got and iid not in have:  # missing from the output (e.g. an expired batch)
                    retry.append(iid)
                    job.state["errors"].setdefault(iid, []).append("no result")
            again = []
            for iid in retry:
                if len(job.state["errors"][iid]) > self.s.item_retries:
                    job.write_record(items[iid], invalid_completion(job.spec.model_id, job.state["errors"][iid][-1]))
                else:
                    again.append(iid)
            ch["status"] = "done"
            if again:
                job.make_chunks(again, self.s)
            job.save()
            _log(f"collected {job.h[:12]} {ch['id']}: {len(got) - len(retry)} answers, {len(retry)} errors")

    def submit_next(self) -> bool:
        for job in self.active:
            for ch in job.chunks("todo"):
                inflight = self.inflight_tokens()
                if inflight and inflight + ch["tokens"] > self.inflight_cap:
                    return False
                items = job.items()
                ch["custom_ids"] = [f"{ch['id']}a{ch['attempts']}i{j}" for j in range(len(ch["item_ids"]))]
                reqs = [(cid, job.prompt_of(items[iid])) for cid, iid in zip(ch["custom_ids"], ch["item_ids"])]
                ch["batch_id"] = self.client.batch_submit(reqs, int(job.config["arm"]["max_output_tokens"]))
                ch["status"] = "submitted"
                ch["submitted_utc"] = env.utc_now()
                job.save()
                _log(f"sent {job.h[:12]} {ch['id']}: {len(reqs)} requests, ~{ch['tokens']:,} tokens")
                return True
        if self.pending and not self.stop_starting and self.start(self.pending[0]):
            self.pending.pop(0)
            return True
        return False

    def finish(self, job: Job) -> Dict[str, Any]:
        cfg, items = job.config, job.state["items"]
        recs = job.records()
        missing = [it["item_id"] for it in items if it["item_id"] not in recs]
        if missing:
            raise RuntimeError(f"{job.h[:12]}: {len(missing)} items without a record")
        ordered_recs = [recs[it["item_id"]] for it in items]
        for r in ordered_recs:  # truncated or empty answers are invalid (pre-registration section 13)
            status = r["extra"].get("provider_status")
            r["extra"]["truncated"] = status == "incomplete"
            if status in ("incomplete", "error") or not str(r["prediction"]).strip():
                r["parse_ok"] = False
                r["parsed"] = None
        if cfg["task"] == "billsum":
            from src.train.summarise import rouge_l_scores
            scores = rouge_l_scores([r["parsed"] if r["parse_ok"] else None for r in ordered_recs],
                                    [r["gold"] for r in ordered_recs])
            for r, s in zip(ordered_recs, scores):
                r["extra"]["rouge_l"] = s
        its = [run_final.Item(int(it["index"]), it["item_id"], it["input"], it["gold"]) for it in items]
        if job.prep.pool is not None:
            ordered_recs = run_final._finish(ordered_recs, cfg, its, job.prep.pool, job.state["split"])
        else:  # zero-shot: same fields, no pool (so no pool hash and no near-duplicate flag)
            for r, it in zip(ordered_recs, its):
                r["item_id"] = it.item_id
                r["extra"].update({"split": job.state["split"], "replicate": cfg["replicate"], "pool_seed": None,
                                   "pool_hash": None, "sampling": cfg["sampling"]})
        from src.eval.schema import PredictionRecord, check_run_consistency
        check_run_consistency([PredictionRecord.from_dict(r) for r in ordered_recs])
        pred = self.paths.prediction_path(job.h, cfg)
        pred.parent.mkdir(parents=True, exist_ok=True)
        tmp = pred.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered_recs), encoding="utf-8")
        os.replace(tmp, pred)
        spec = job.spec
        in_tok = sum(r["input_tokens"] or 0 for r in ordered_recs)
        out_tok = sum(r["output_tokens"] or 0 for r in ordered_recs)
        summary = {"status": "ok", "config_hash": job.h, "run_id": run_final._rid(cfg), "split": job.state["split"],
                   "ledger_run_id": job.state["ledger_run_id"], "n_eval": len(ordered_recs),
                   "n_unparseable": sum(not r["parse_ok"] for r in ordered_recs),
                   "n_request_errors": sum(r["extra"].get("provider_status") == "error" for r in ordered_recs),
                   "n_truncated": sum(r["extra"]["truncated"] for r in ordered_recs),
                   "input_tokens": in_tok, "output_tokens": out_tok,
                   "usd_batch": price_usd(spec, in_tok, out_tok, batch=True),
                   "batch_ids": [c["batch_id"] for c in job.chunks()],
                   "batch_ids_refused": [b for c in job.chunks() for b in c["batch_ids_failed"]],
                   "predictions": pred.name, "git_commit": job.state["git_commit"],
                   "started_utc": job.state["started_utc"], "timestamp_utc": env.utc_now()}
        if job.state["split"] == run_final.SPLIT_DRY:  # held-out scores are never printed or stored here
            key = "rouge_l" if cfg["task"] == "billsum" else "accuracy"
            vals = [r["extra"]["rouge_l"] if key == "rouge_l" else float(r["parse_ok"] and r["parsed"] == r["gold"])
                    for r in ordered_recs]
            summary[key] = sum(vals) / len(vals)
        with open(self.paths.out_dir / "final_runs.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary, ensure_ascii=False) + "\n")
        job.cleanup()
        _log(f"finished {cfg['arm_key']} r{cfg['replicate']} pool={cfg['sampling']}: {summary['n_eval']} records")
        return summary

    def run(self) -> List[Dict[str, Any]]:
        while True:
            for job in list(self.active):
                self.poll(job)
                if all(c["status"] == "done" for c in job.chunks()):
                    self.done.append(self.finish(job))
                    self.active.remove(job)
            while self.submit_next():
                pass
            if not self.active and (not self.pending or self.stop_starting):
                break
            if self.inflight_tokens():
                self.sleep(self.s.poll_s)
        if self.pending:
            _log(f"{len(self.pending)} configurations not started (budget); nothing was read for them")
        return self.done


# ---------------------------------------------------------------- dry run on validation rows

def dry_run(config: Mapping[str, Any], frozen_arms: Path, out_dir: Path, client: ChatClient, *,
            limit: Optional[int] = None, prepare_fn: Callable = prepare, train_loader: Optional[Callable] = None,
            sleep: Callable[[float], None] = time.sleep, poll_s: float = 60.0) -> List[Dict[str, Any]]:
    """The real path, inside a throw-away repository with real gates, on validation rows."""
    rows, loader = run_final.validation_loader(config, train_loader, limit)
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)

        def git(*a: str) -> None:
            subprocess.run(["git", "-C", tmp, "-c", "user.name=dry", "-c", "user.email=dry@localhost",
                            "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *a],
                           check=True, capture_output=True)

        out_dir = out_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        p = Paths(repo, repo / "final_configs.json", repo / "frozen_arms.json", repo / "test_reads.jsonl",
                  repo / "fingerprint.json", out_dir, out_dir / "state")
        shutil.copy(frozen_arms, p.frozen_arms)
        h = ledger.config_hash(dict(config))
        p.final_configs.write_text(json.dumps({
            "schema": 1, "frozen_arms_sha256": tuning.file_hash(str(p.frozen_arms)),
            "configs": {h: {"task": config["task"], "arm_family": "B", "config": dict(config)}}}), encoding="utf-8")
        p.fingerprint.write_text(json.dumps({config["task"]: {"sha256": rows["hash"], "n": rows["n"]}}),
                                 encoding="utf-8")
        git("init", "-q")
        git("add", "-A")
        git("commit", "-q", "-m", "dry run")
        for tag in ("prereg-v1", "arms-A", "arms-B"):
            git("tag", "-a", tag, "-m", "dry run")
        runner = Runner([(h, config)], p, client, Settings(max_usd=float("inf"), poll_s=poll_s),
                        prepare_fn=lambda c: prepare_fn(c, train_loader=train_loader),
                        loader=loader, train_loader=train_loader, split=run_final.SPLIT_DRY, sleep=sleep)
        return runner.run()


# ---------------------------------------------------------------- command line

def _differs_from_tag(tag: str) -> bool:
    frozen = [API_DIR + "/final_configs.json", API_DIR + "/frozen_arms.json", "src", "scripts"]
    return subprocess.run(["git", "diff", "--quiet", tag, "--", *frozen], cwd=REPO_ROOT).returncode != 0


def _client(frozen: Mapping[str, Any], approve: bool) -> ChatClient:
    specs = {json.dumps(a["spec"], sort_keys=True) for a in frozen.values()}
    if len(specs) != 1:
        raise ApiArmError("the frozen arms do not share one model specification")
    if approve:
        from dotenv import load_dotenv
        load_dotenv()
    return make_client(spec_of(next(iter(frozen.values()))))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = Paths.default()
    f = sub.add_parser("freeze", help="frozen_arms.json from the validation selections (no data, no call)")
    f.add_argument("--stage-b-config", default=STAGE_B_CONFIG)
    sub.add_parser("configs", help="final_configs.json from frozen_arms.json")
    sub.add_parser("estimate", help="cost of every configuration from validation prompts")
    y = sub.add_parser("dry-run")
    y.add_argument("--config-hash", required=True)
    y.add_argument("--limit", type=int, default=20)
    y.add_argument("--out-dir", type=Path, default=Path("runs/dry_final_api"))
    y.add_argument("--approve-spend", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--max-usd", type=float, required=True)
    r.add_argument("--approve-spend", action="store_true")
    r.add_argument("--inflight-tokens", type=int, default=Settings.inflight_tokens)
    r.add_argument("--chunk-tokens", type=int, default=Settings.chunk_tokens)
    r.add_argument("--only", default=None, help="one configuration hash (prefix), e.g. for a rerun")
    r.add_argument("--rerun-reason", choices=ledger.INFRA_REASONS, default=None)
    r.add_argument("--rerun-detail", default=None)
    a = ap.parse_args(argv)

    if a.cmd == "freeze":
        spec = load_specs(a.stage_b_config)[PROVIDER]
        sels, hashes = {}, {}
        for task, path in SELECTIONS.items():
            p = REPO_ROOT / path
            if not p.exists():
                raise SystemExit(f"{path} is missing: run the validation stage first")
            sels[task] = json.loads(p.read_text(encoding="utf-8"))
            hashes[task] = tuning.file_hash(str(p))
        from src.api.retrieval import SentenceTransformerEmbedder
        entries = freeze_entries(spec, sels, hashes, SentenceTransformerEmbedder().name)
        write_json_new(d.frozen_arms, entries)
        print(f"wrote {d.frozen_arms}: {len(entries)} arms")
        for key, e in entries.items():
            print(f"  {key}: k={e['k']} retriever={e['retriever']} temperature={e['temperature']}")
        return 0
    if a.cmd == "configs":
        print(f"wrote {d.final_configs}: {write_configs(d.frozen_arms, d.final_configs)} configurations")
        return 0

    entries = json.loads(d.final_configs.read_text(encoding="utf-8"))["configs"]
    frozen = tuning.load_arms(str(d.frozen_arms))
    if a.cmd == "estimate":
        total = 0.0
        for h, c in ordered(entries):
            est = validation_estimate(prepare(c), N_TEST[c["task"]])
            total += est["usd_batch_ceiling"]
            print(f"{c['task']:9s} n{c['n']:<5d} k={c['arm']['k']:<3d} r{c['replicate']} {c['sampling']:10s} "
                  f"~{est['input_tokens']:>12,} tokens  ceiling ${est['usd_batch_ceiling']:.3f}", flush=True)
        print(f"TOTAL batch-price ceiling for {len(entries)} configurations: USD {total:.2f}")
        return 0

    client = _client(frozen, a.approve_spend)
    if a.cmd == "dry-run":
        config = run_final.lookup_config(d.final_configs, a.config_hash)
        if not a.approve_spend:
            est = validation_estimate(prepare(config), a.limit)
            print(f"dry run of {a.limit} validation items would cost at most USD {est['usd_batch_ceiling']:.4f}; "
                  "pass --approve-spend")
            return 0
        res = dry_run(config, d.frozen_arms, a.out_dir, client, limit=a.limit)
        print(json.dumps(res, indent=1))
        return 0

    if not a.approve_spend:
        raise SystemExit("a held-out API run needs --approve-spend")
    if _differs_from_tag("arms-B"):
        print("code or API configurations differ from tag arms-B (or the tag is missing); nothing was read")
        return 1
    jobs = ordered(entries)
    if a.only:
        jobs = [(h, c) for h, c in jobs if h.startswith(a.only)]
        if len(jobs) != 1:
            raise SystemExit(f"{len(jobs)} configurations match {a.only!r}")
    elif a.rerun_reason:
        raise SystemExit("--rerun-reason needs --only")
    settings = Settings(max_usd=a.max_usd, inflight_tokens=a.inflight_tokens, chunk_tokens=a.chunk_tokens)
    done = Runner(jobs, d, client, settings, rerun_reason=a.rerun_reason, rerun_detail=a.rerun_detail).run()
    left = [h for h, c in jobs if not d.prediction_path(h, c).exists()]
    print(f"{len(done)} configurations finished in this run; {len(left)} of {len(jobs)} still without predictions")
    if not left:
        print("ALL_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
