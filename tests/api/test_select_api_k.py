"""Choice of k for the API arms from stage-B validation outputs."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import select_api_k as s  # noqa: E402


def test_tie_goes_to_the_smaller_k_and_edges_extend_once():
    flat = {k: 0.8 for k in s.GRID}
    assert s.select(flat)["k"] == 4 and s.select(flat)["extend_with"] == 2
    top = {4: 0.7, 8: 0.7, 16: 0.7, 32: 0.7, 64: 0.9}
    assert s.select(top)["extend_with"] == 128
    assert s.select({**top, 128: 0.95}) ["extend_with"] is None
    mid = {4: 0.7, 8: 0.9, 16: 0.9, 32: 0.7, 64: 0.7}
    assert s.select(mid)["k"] == 8 and s.select(mid)["extend_with"] is None
    with pytest.raises(SystemExit, match="incomplete"):
        s.select({4: 0.5})


def test_missing_items_are_refused(tmp_path):
    inputs, out = tmp_path / "in", tmp_path / "out"
    (inputs / "b77_n200").mkdir(parents=True)
    out.mkdir()
    (inputs / "b77_n200" / "val.jsonl").write_text('{"id": "a"}\n{"id": "b"}\n')
    rec = {"item_id": "a", "parse_ok": True, "parsed": "x", "gold": "x"}
    (out / "openai_n200_k8.jsonl").write_text(json.dumps(rec) + "\n")
    with pytest.raises(SystemExit, match="1 of 2"):
        s.accuracies(out, inputs)
    (out / "openai_n200_k8.jsonl").write_text("".join(json.dumps({**rec, "item_id": i}) + "\n" for i in "ab"))
    assert s.accuracies(out, inputs) == {("openai", 200): {8: 1.0}}
