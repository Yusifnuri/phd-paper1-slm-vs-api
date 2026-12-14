#!/usr/bin/env python3
"""The API runner (src/api/run.py) with TF-IDF retrieval, for BillSum. Same arguments as src.api.run.

The BillSum retriever was chosen on validation by the gold-summary ROUGE-L of the retrieved examples, a
criterion that does not depend on the model, and frozen as `tfidf` in results/final/frozen_arms.json. The API
arm uses the same retriever over the whole bill text; shots, their order (nearest last) and the prompt are the
same as in the local retrieval-ICL arm.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.api import run  # noqa: E402
from src.api.prompts import Example  # noqa: E402
from src.icl.retrievers import tfidf_sims  # noqa: E402


class TfidfRetriever:
    """Drop-in for src.api.retrieval.Retriever; the embedder argument is ignored."""

    def __init__(self, pool: Sequence[Example], embedder=None, cache_dir=None):
        self.pool = list(pool)

    def top_k_many(self, queries: Sequence[str], k: int) -> List[List[Example]]:
        """Most similar first, ties by pool order."""
        if not queries or k <= 0:
            return [[] for _ in queries]
        sims = tfidf_sims([e.input for e in self.pool], list(queries))
        return [[self.pool[i] for i in np.argsort(-row, kind="stable")[:k]] for row in sims]


if __name__ == "__main__":
    run.Retriever = TfidfRetriever
    raise SystemExit(run.main())
