"""
EvalLLM 2026 RAG Challenge — Retriever (Mac-only build)

Hybrid retrieval: BM25 + dense (BGE-M3), with TWO fusion strategies:

  - "score":         min-max normalize each retriever's scores within its
                     top-K, then take a weighted linear combination. This is
                     the v4.1 default. Preserves confidence: a doc that BM25
                     scores 15.49 (vs runner-up's 12.06) keeps its lead even
                     if dense missed it.

  - "weighted_rrf":  rank-based reciprocal rank fusion with per-retriever
                     weights. Kept for ablations.

                     score(d) = w_sparse · 1/(k + rank_sparse(d))
                              + w_dense  · 1/(k + rank_dense(d))

Why score-based by default?
---------------------------
We empirically verified on the format-reference queries that:
  - BM25 is the dominant signal on this corpus (rare proper nouns,
    technical defense terminology). When BM25 is confident (rank-1 score
    >> rank-2 score), it's almost always right.
  - Dense (BGE-M3) helps on simple paraphrase queries but hurts on
    multi-aspect synthesis queries where it averages 5 topics into a
    blurred query vector.
  - RANK-based RRF (even weighted) systematically punishes docs found
    by only one retriever — which is the failure mode for both BM25's
    rare-noun queries AND dense's paraphrase queries.

Score-based fusion lets either retriever's strong votes survive.

Why no cross-encoder rerank by default?
---------------------------------------
We tested cross-encoder/ms-marco-MiniLM-L-12-v2 (English MS-MARCO) on
French queries and it produced near-random rankings. The model has no
French training. A French-aware reranker (CamemBERT-mmarcoFR) is
supported via config but OFF by default.

Author: Sakayo Toadoum Sari (CRIL-PlotWeaver)
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from utils import RetrievedDocument, get_device
from indexer import BM25Index, DenseIndex
from processor import DocumentIndex

logger = logging.getLogger("evalllm.retriever")


# ============================================================================
# Hybrid retriever (score-based fusion + weighted RRF)
# ============================================================================

class HybridRetriever:
    """BM25 + dense with configurable fusion ('score' or 'weighted_rrf')."""

    def __init__(
        self,
        bm25: BM25Index,
        dense: DenseIndex,
        doc_index: DocumentIndex,
        config: Dict[str, Any],
    ):
        self.bm25 = bm25
        self.dense = dense
        self.doc_index = doc_index
        self.config = config

        fusion = config.get("retrieval", {}).get("fusion", {})
        self.method: str = str(fusion.get("method", "score")).lower()
        self.rrf_k: int = int(fusion.get("rrf_k", 60))
        weights = fusion.get("weights", {"sparse": 0.6, "dense": 0.4})
        self.w_sparse: float = float(weights.get("sparse", 0.6))
        self.w_dense: float = float(weights.get("dense", 0.4))

        # Skip a retriever entirely when its weight is 0 — saves time
        # and avoids loading BGE-M3 when dense is disabled.
        self.use_sparse: bool = self.w_sparse > 0
        self.use_dense: bool = self.w_dense > 0

        self.sparse_top_k: int = int(
            config.get("retrieval", {}).get("sparse", {}).get("top_k", 100)
        )
        self.dense_top_k: int = int(
            config.get("retrieval", {}).get("dense", {}).get("top_k", 100)
        )

        logger.info(
            f"HybridRetriever: method={self.method} "
            f"w_sparse={self.w_sparse} w_dense={self.w_dense} "
            f"use_sparse={self.use_sparse} use_dense={self.use_dense}"
        )

    # ------------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------------

    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievedDocument]:
        sparse_results: List[Tuple[int, float]] = []
        dense_results: List[Tuple[int, float]] = []

        if self.use_sparse:
            sparse_results = self.bm25.search(query, top_k=self.sparse_top_k)
        if self.use_dense:
            dense_results = self.dense.search(query, top_k=self.dense_top_k)

        if self.method == "weighted_rrf":
            fused = self._weighted_rrf(sparse_results, dense_results)
        else:  # "score" (default)
            fused = self._score_fusion(sparse_results, dense_results)

        return self._materialize(fused, top_k)

    def retrieve_sparse_only(self, query: str, top_k: int = 10) -> List[RetrievedDocument]:
        """Diagnostic: BM25 results without fusion."""
        results = self.bm25.search(query, top_k=top_k)
        return [
            RetrievedDocument(self.doc_index[idx], score=float(score),
                              rank=i + 1, retriever="sparse")
            for i, (idx, score) in enumerate(results) if 0 <= idx < len(self.doc_index)
        ]

    def retrieve_dense_only(self, query: str, top_k: int = 10) -> List[RetrievedDocument]:
        """Diagnostic: dense results without fusion."""
        results = self.dense.search(query, top_k=top_k)
        return [
            RetrievedDocument(self.doc_index[idx], score=float(score),
                              rank=i + 1, retriever="dense")
            for i, (idx, score) in enumerate(results) if 0 <= idx < len(self.doc_index)
        ]

    # ------------------------------------------------------------------------
    # Score-based fusion (v4.1 default)
    # ------------------------------------------------------------------------

    def _score_fusion(
        self,
        sparse: List[Tuple[int, float]],
        dense: List[Tuple[int, float]],
    ) -> List[Tuple[int, float]]:
        """
        Min-max normalize within each retriever's top-K, then weighted sum.

            For each retriever, scores are mapped to [0, 1] via
                norm(s) = (s - s_min) / (s_max - s_min)
            using the min and max OBSERVED in that retriever's top-K.

            Final score(d) = w_sparse · norm_sparse(d) + w_dense · norm_dense(d)
            where norm_*(d) = 0 if d is not in that retriever's top-K.

        Why this works better than RRF on this corpus:
            A doc that BM25 ranks #1 with score 15.49 (and runner-up at 12.06)
            gets norm_sparse = 1.0 — the gap is preserved. With weighted RRF
            the same doc would get 1/(60+1) ≈ 0.0164, only slightly higher
            than rank-2's 1/(60+2) ≈ 0.0161. Score fusion keeps confidence.
        """
        # Normalize sparse scores within their own top-K
        sparse_norm: Dict[int, float] = {}
        if sparse:
            scores = [s for _, s in sparse if s is not None]
            s_min, s_max = min(scores), max(scores)
            denom = (s_max - s_min) if (s_max > s_min) else 1.0
            for idx, s in sparse:
                if idx >= 0:
                    sparse_norm[idx] = (s - s_min) / denom

        # Normalize dense scores within their own top-K
        # BGE-M3 cosine scores are already in [0, 1], but we still min-max
        # within the top-K to make the relative gap meaningful.
        dense_norm: Dict[int, float] = {}
        if dense:
            scores = [s for _, s in dense if s is not None]
            s_min, s_max = min(scores), max(scores)
            denom = (s_max - s_min) if (s_max > s_min) else 1.0
            for idx, s in dense:
                if idx >= 0:
                    dense_norm[idx] = (s - s_min) / denom

        # Combine
        combined: Dict[int, float] = defaultdict(float)
        for idx, n in sparse_norm.items():
            combined[idx] += self.w_sparse * n
        for idx, n in dense_norm.items():
            combined[idx] += self.w_dense * n

        return sorted(combined.items(), key=lambda x: x[1], reverse=True)

    # ------------------------------------------------------------------------
    # Weighted RRF (kept for ablation; mathematically rank-based)
    # ------------------------------------------------------------------------

    def _weighted_rrf(
        self,
        sparse: List[Tuple[int, float]],
        dense: List[Tuple[int, float]],
    ) -> List[Tuple[int, float]]:
        """
        Weighted reciprocal rank fusion.

            score(d) = w_sparse · 1/(k + rank_sparse(d))
                     + w_dense  · 1/(k + rank_dense(d))

        Limitation: ignores absolute scores. A doc with a runaway BM25 score
        gets the same RRF contribution as a doc that barely edged out rank 2.
        Use score fusion instead unless you specifically want rank-only fusion.
        """
        scores: Dict[int, float] = defaultdict(float)
        k = self.rrf_k

        for rank, (idx, _) in enumerate(sparse):
            if idx >= 0:
                scores[idx] += self.w_sparse * (1.0 / (k + rank + 1))

        for rank, (idx, _) in enumerate(dense):
            if idx >= 0:
                scores[idx] += self.w_dense * (1.0 / (k + rank + 1))

        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    # ------------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------------

    def _materialize(
        self,
        ranked: List[Tuple[int, float]],
        top_k: int,
    ) -> List[RetrievedDocument]:
        out: List[RetrievedDocument] = []
        for rank, (idx, score) in enumerate(ranked[:top_k], start=1):
            if 0 <= idx < len(self.doc_index):
                out.append(RetrievedDocument(
                    document=self.doc_index[idx],
                    score=float(score),
                    rank=rank,
                    retriever="hybrid",
                ))
        return out


# ============================================================================
# Optional French cross-encoder reranker (OFF by default)
# ============================================================================

class CrossEncoderReranker:
    """
    Optional French-aware reranker. OFF by default in v4 — empirical evidence
    showed even multilingual cross-encoders hurt more than they helped on this
    corpus. Re-enable only after validating on annotated examples.
    """

    def __init__(self, config: Dict[str, Any]):
        rer = config.get("reranking", {}).get("stage1", {})
        self.model_name = rer.get(
            "model", "antoinelouis/crossencoder-camembert-large-mmarcoFR"
        )
        self.batch_size = int(rer.get("batch_size", 8))
        self.max_length = int(rer.get("max_length", 512))
        self.device = get_device()
        self.model = None

    def _load(self) -> None:
        if self.model is not None:
            return
        from sentence_transformers import CrossEncoder
        logger.info(f"Loading cross-encoder: {self.model_name}")
        self.model = CrossEncoder(self.model_name, max_length=self.max_length,
                                  device=self.device)

    def rerank(
        self,
        query: str,
        candidates: List[RetrievedDocument],
        top_k: int,
    ) -> List[RetrievedDocument]:
        if not candidates:
            return []
        self._load()
        pairs = [(query, c.document.content) for c in candidates]
        scores = self.model.predict(pairs, batch_size=self.batch_size,
                                    show_progress_bar=False)
        scored = list(zip(candidates, scores))
        scored.sort(key=lambda x: float(x[1]), reverse=True)
        out = []
        for new_rank, (cand, sc) in enumerate(scored[:top_k], start=1):
            cand.score = float(sc)
            cand.rank = new_rank
            cand.retriever = "reranked"
            out.append(cand)
        return out


# ============================================================================
# Pipeline — what pipeline.py actually calls
# ============================================================================

class RetrievalPipeline:
    """One-stop retrieval entry point. Loads on demand."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.hybrid: Optional[HybridRetriever] = None
        self.reranker: Optional[CrossEncoderReranker] = None
        self.use_reranker: bool = bool(
            config.get("reranking", {}).get("enabled", False)
        )
        self.rerank_top_k: int = int(
            config.get("reranking", {}).get("stage1", {}).get("top_k", 20)
        )

    def load_indexes(self, bm25: BM25Index, dense: DenseIndex,
                     doc_index: DocumentIndex) -> None:
        self.hybrid = HybridRetriever(bm25, dense, doc_index, self.config)
        if self.use_reranker:
            self.reranker = CrossEncoderReranker(self.config)
            logger.info(f"Cross-encoder reranking ENABLED (model={self.reranker.model_name})")
        else:
            logger.info("Cross-encoder reranking DISABLED (recommended)")

    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievedDocument]:
        if self.hybrid is None:
            raise RuntimeError("Pipeline not loaded — call load_indexes() first")
        if self.use_reranker and self.reranker is not None:
            wide = self.hybrid.retrieve(query, top_k=max(top_k, self.rerank_top_k * 2))
            return self.reranker.rerank(query, wide, top_k=top_k)
        return self.hybrid.retrieve(query, top_k=top_k)


# ============================================================================
# CLI for spot testing retrieval
# ============================================================================

if __name__ == "__main__":
    import argparse
    from utils import load_config, setup_logging
    from indexer import HybridIndexer

    parser = argparse.ArgumentParser(description="Test retrieval on one query")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--mode", choices=["hybrid", "sparse", "dense"],
                        default="hybrid")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    idx = HybridIndexer(cfg)
    idx.load()

    pipe = RetrievalPipeline(cfg)
    pipe.load_indexes(idx.bm25, idx.dense, idx.doc_index)

    if args.mode == "sparse":
        results = pipe.hybrid.retrieve_sparse_only(args.query, args.top_k)
    elif args.mode == "dense":
        results = pipe.hybrid.retrieve_dense_only(args.query, args.top_k)
    else:
        results = pipe.retrieve(args.query, args.top_k)

    print(f"\nQuery: {args.query}")
    print(f"Mode:  {args.mode}\n" + "=" * 60)
    for r in results:
        print(f"  [{r.rank:2}] {r.document.doc_name[:55]:55} p{r.document.page:<4}  "
              f"score={r.score:.4f}")
