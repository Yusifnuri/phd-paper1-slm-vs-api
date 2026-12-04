import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "icl"))
from icl_helpers import toy_loader  # noqa: E402


def test_export_writes_pool_validation_and_context(tmp_path):
    spec = importlib.util.spec_from_file_location("export_api_inputs", ROOT / "scripts/export_api_inputs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.export("banking77", 200, "stratified", tmp_path, loader=toy_loader)
    assert out == {"pool": 200, "val": 200}
    pool = [json.loads(x) for x in (tmp_path / "pool.jsonl").read_text().splitlines()]
    val = [json.loads(x) for x in (tmp_path / "val.jsonl").read_text().splitlines()]
    assert not {p["id"] for p in pool} & {v["id"] for v in val}
    assert set(pool[0]) == {"id", "input", "output"} and pool[0]["id"].startswith("banking77-train-")
    assert "labels" in json.loads((tmp_path / "context.json").read_text())
