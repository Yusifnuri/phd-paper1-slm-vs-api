import importlib.util
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location("sar", Path(__file__).resolve().parents[2] / "scripts/summarise_api_run.py")
sar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sar)


def rec(i, pred, gold="a"):
    return {"item_id": i, "prediction": pred, "parsed": pred, "gold": gold, "parse_ok": True, "latency_ms": 100.0,
            "input_tokens": 1000, "output_tokens": 10, "extra": {"model_id_returned": "m", "provider": "p"}}


def test_summary_cost_and_agreement():
    s = SimpleNamespace(input_usd_per_mtok=0.1, output_usd_per_mtok=0.5, batch_discount=0.5)
    out = sar.summarise([rec("1", "a"), rec("2", "b")], s)
    assert out["accuracy"] == 0.5 and abs(out["billed_usd_sync"] - 2 * (1000 * 0.1 + 10 * 0.5) / 1e6) < 1e-12
    assert sar.agreement([rec("1", "a"), rec("2", "b")], [rec("1", "a"), rec("2", "c")])["identical_share"] == 0.5
