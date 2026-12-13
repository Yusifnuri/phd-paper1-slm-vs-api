"""Run src.final.run_final once per configuration of final_configs.json, in a fixed order.

    python scripts/run_final_all.py --adapter-root DIR [--adapter-root DIR2]                 # held-out run
    python scripts/run_final_all.py --adapter-root DIR --dry-run --limit 32 --one-per-kind   # validation rows

Every run is a separate process through the normal gates; this script adds no way around them.
Configurations that already have a prediction file are skipped, so an interrupted job can be restarted.
The adapter of a fine-tuned configuration is picked by its manifest (arm, replicate, pool hash).
Stops at the first failure. A run that crashed after its test read left a ledger line and no prediction
file; repeat it by hand: python -m src.final.run_final run --config-hash H [--adapter-dir D]
--rerun-reason crash|out_of_memory|interrupted_job --rerun-detail "what happened"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.final import run_final  # noqa: E402

ORDER = {("banking77", "knn"): 0, ("banking77", "lora"): 1, ("banking77", "icl_retrieved"): 2,
         ("billsum", "lora"): 3, ("billsum", "icl_retrieved"): 4}


def adapters_by_key(roots):
    out = {}
    for root in roots:
        for m in sorted(Path(root).glob("*/run_manifest.json")):
            d = json.loads(m.read_text(encoding="utf-8"))
            out[(d["arm_key"], d["replicate"], d["pool_hash"])] = m.parent
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter-root", action="append", default=[])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--one-per-kind", action="store_true")
    ap.add_argument("--kinds", default=None, help="comma list such as banking77:knn,billsum:lora")
    ap.add_argument("--out-dir", default="runs/dry_final", help="dry run only")
    a = ap.parse_args()

    paths = run_final.Paths.default()
    if not a.dry_run:  # the gate compares with HEAD; this compares with the frozen tag
        frozen = ["results/final/final_configs.json", "results/final/frozen_arms.json", "src", "scripts",
                  "analysis"]
        if subprocess.run(["git", "diff", "--quiet", "arms-A", "--", *frozen], cwd=ROOT).returncode != 0:
            print("code or configurations differ from tag arms-A (or the tag is missing); nothing was read")
            return 1
    entries = json.loads(paths.final_configs.read_text(encoding="utf-8"))["configs"]
    todo = sorted(entries.items(), key=lambda kv: (ORDER[(kv[1]["task"], kv[1]["config"]["technique"])],
                                                   kv[1]["config"]["n"], kv[1]["config"]["sampling"],
                                                   kv[1]["config"]["replicate"]))
    if a.kinds:
        wanted = set(a.kinds.split(","))
        todo = [kv for kv in todo if f"{kv[1]['task']}:{kv[1]['config']['technique']}" in wanted]
    if a.one_per_kind:
        first = {}
        for h, e in todo:
            first.setdefault((e["task"], e["config"]["technique"]), (h, e))
        todo = list(first.values())

    adapters = adapters_by_key(a.adapter_root)
    # Resolve every adapter before the first run, so that a missing one cannot stop the job half way.
    plan = []
    for h, e in todo:
        c = e["config"]
        adapter = None
        if c["technique"] in ("lora", "qlora"):
            pool = run_final.load_pool(c)
            adapter = adapters.get((c["arm_key"], c["replicate"], run_final.data.indices_hash(pool.indices)))
            if adapter is None:
                print(f"NO ADAPTER for {e['note']}")
                return 1
            run_final.check_adapter(adapter, c, pool)
        plan.append((h, e, adapter))
    print(f"{len(plan)} runs planned; all adapters found and checked", flush=True)

    for i, (h, e, adapter) in enumerate(plan, 1):
        c = e["config"]
        if not a.dry_run and list((paths.out_dir / "predictions").glob(f"{h[:16]}__*.jsonl")):
            print(f"[{i}/{len(plan)}] skip (done) {e['note']}", flush=True)
            continue
        cmd = [sys.executable, "-m", "src.final.run_final", "dry-run" if a.dry_run else "run",
               "--config-hash", h]
        if adapter:
            cmd += ["--adapter-dir", str(adapter)]
        if a.dry_run:
            cmd += ["--out-dir", f"{a.out_dir}/{h[:12]}"]
            if a.limit:
                cmd += ["--limit", str(a.limit)]
        t = time.time()
        r = subprocess.run(cmd, cwd=ROOT)
        print(f"[{i}/{len(plan)}] rc={r.returncode} {time.time() - t:.0f}s {c['task']} {e['note']}", flush=True)
        if r.returncode != 0:
            return r.returncode
    print("ALL_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
