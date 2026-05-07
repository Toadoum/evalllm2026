"""
EvalLLM 2026 RAG Challenge — Indexer (Mac-only build, v4.5 hotfix)

v4.5 changes vs v4.4:
- Honors `retrieval.dense.device` from config (default: keep on MPS)
  When set to "cpu", BGE-M3 runs on CPU, freeing MPS unified memory for
  Mistral-7B. This avoids the silent hang we hit during the test phase
  where loading both models on MPS caused a memory deadlock.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from utils import Document, get_device
from processor import DocumentIndex

logger = logging.getLogger("evalllm.indexer")


# ============================================================================
# BM25 — bm25s with French stemmer + stopwords
# ============================================================================

class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.index = None
        self.n_docs = 0

    def build(self, documents: List[Document]) -> None:
        import bm25s
        import Stemmer

        logger.info(f"Tokenizing {len(documents)} documents for BM25...")
        stemmer = Stemmer.Stemmer("french")
        corpus_tokens = bm25s.tokenize(
            [d.content for d in documents],
            stemmer=stemmer,
            stopwords="fr",
            show_progress=False,
        )
        self.index = bm25s.BM25(k1=self.k1, b=self.b)
        self.index.index(corpus_tokens)
        self.n_docs = len(documents)
        logger.info(f"BM25 index built: {self.n_docs} documents")

    def save(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        self.index.save(path)
        logger.info(f"BM25 index saved → {path}")

    def load(self, path: str) -> None:
        import bm25s
        self.index = bm25s.BM25.load(path, load_corpus=False)
        logger.info(f"BM25 index loaded ← {path}")

    def search(self, query: str, top_k: int = 100) -> List[Tuple[int, float]]:
        if self.index is None:
            raise RuntimeError("BM25 index not loaded")
        import bm25s
        import Stemmer

        stemmer = Stemmer.Stemmer("french")
        q_tokens = bm25s.tokenize([query], stemmer=stemmer,
                                  stopwords="fr", show_progress=False)
        results, scores = self.index.retrieve(q_tokens, k=top_k, corpus=None)
        return list(zip(results[0].tolist(), scores[0].tolist()))


# ============================================================================
# Dense — BGE-M3 → FAISS IndexFlatIP
# ============================================================================

class DenseIndex:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        dense_cfg = config.get("retrieval", {}).get("dense", {})
        self.model_name = dense_cfg.get("model", "BAAI/bge-m3")
        self.batch_size = dense_cfg.get("batch_size", 8)
        self.max_length = dense_cfg.get("max_length", 512)
        # v4.5: allow per-component device override. Keeping BGE-M3 on CPU
        # while Mistral is on MPS avoids the unified-memory deadlock we hit
        # during the test phase. CPU encoding for a single query (~512 tokens)
        # costs ~150ms — totally fine.
        device_override = dense_cfg.get("device", None)
        if device_override:
            self.device = device_override
            logger.info(f"DenseIndex using config-overridden device: {self.device}")
        else:
            self.device = get_device()

        self.model = None
        self.index = None
        self.dim: int = 0

    def _load_model(self) -> None:
        if self.model is not None:
            return
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model: {self.model_name} (device={self.device})")
        self.model = SentenceTransformer(self.model_name, device=self.device)
        try:
            self.model.max_seq_length = int(self.max_length)
        except Exception:
            pass
        if hasattr(self.model, "get_embedding_dimension"):
            self.dim = self.model.get_embedding_dimension()
        else:
            self.dim = self.model.get_sentence_embedding_dimension()
        logger.info(f"Embedding model loaded. Dim={self.dim}")

    def _embed(self, texts: List[str]) -> np.ndarray:
        self._load_model()
        emb = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return emb.astype(np.float32, copy=False)

    def build(self, documents: List[Document], save_dir: Path) -> None:
        import faiss

        logger.info(f"Embedding {len(documents)} documents (this is the slow step)...")
        all_emb: List[np.ndarray] = []
        chunk = 256
        for start in range(0, len(documents), chunk):
            batch = [d.content for d in documents[start:start + chunk]]
            all_emb.append(self._embed(batch))
            if (start // chunk) % 10 == 0:
                logger.info(f"  embedded {min(start + chunk, len(documents))}/{len(documents)}")
        embeddings = np.vstack(all_emb)
        del all_emb

        save_dir.mkdir(parents=True, exist_ok=True)
        emb_path = save_dir / "embeddings.npy"
        np.save(emb_path, embeddings)
        logger.info(f"Embeddings saved → {emb_path}")

        n, dim = embeddings.shape
        self.dim = dim
        logger.info(f"Building FAISS IndexFlatIP (dim={dim}, n={n})...")
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        logger.info(f"FAISS index built: {self.index.ntotal} vectors")

    def save(self, save_dir: Path) -> None:
        import faiss
        faiss.write_index(self.index, str(save_dir / "dense.faiss"))
        meta = {"model": self.model_name, "dim": self.dim,
                "metric": "INNER_PRODUCT", "normalized": True}
        with open(save_dir / "dense_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        logger.info(f"FAISS index saved → {save_dir / 'dense.faiss'}")

    def load(self, save_dir: Path) -> None:
        import faiss
        self.index = faiss.read_index(str(save_dir / "dense.faiss"))
        meta_path = save_dir / "dense_meta.json"
        meta: Dict[str, Any] = {}
        if meta_path.exists():
            try:
                with open(meta_path, "r") as f:
                    meta = json.load(f)
            except Exception as e:
                logger.warning(f"Could not read {meta_path}: {e}")
        self.dim = int(meta.get("dim", self.index.d))
        meta_model = meta.get("model")
        if meta_model and meta_model != self.model_name:
            logger.warning(
                f"Index built with {meta_model!r} but config says "
                f"{self.model_name!r}. Re-index or fix your config.")
        logger.info(f"FAISS index loaded ← {save_dir / 'dense.faiss'} "
                    f"({self.index.ntotal} vectors, dim={self.dim})")

    def rebuild_from_embeddings(self, embeddings_path: str) -> None:
        import faiss
        emb = np.load(embeddings_path)
        n, dim = emb.shape
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(emb)
        logger.info(f"FAISS rebuilt from {embeddings_path}: {self.index.ntotal} vectors")

    def search(self, query: str, top_k: int = 100) -> List[Tuple[int, float]]:
        if self.index is None:
            raise RuntimeError("Dense index not loaded")
        q_emb = self._embed([query]).reshape(1, -1)
        scores, indices = self.index.search(q_emb, top_k)
        if indices is None or len(indices) == 0:
            return []
        out = []
        for idx, sc in zip(indices[0].tolist(), scores[0].tolist()):
            if idx >= 0:
                out.append((idx, float(sc)))
        return out


# ============================================================================
# Hybrid indexer
# ============================================================================

class HybridIndexer:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.index_dir = Path(config["paths"]["index_dir"])
        sparse_cfg = config.get("retrieval", {}).get("sparse", {})
        self.bm25 = BM25Index(
            k1=sparse_cfg.get("k1", 1.5),
            b=sparse_cfg.get("b", 0.75),
        )
        self.dense = DenseIndex(config)
        self.doc_index: DocumentIndex = None  # type: ignore

    def build(self, documents: List[Document]) -> Dict[str, Any]:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.doc_index = DocumentIndex(documents)
        self.doc_index.save(str(self.index_dir / "documents.json"))

        self.bm25.build(documents)
        self.bm25.save(str(self.index_dir / "bm25"))

        self.dense.build(documents, self.index_dir)
        self.dense.save(self.index_dir)

        return {
            "n_documents": len(documents),
            "n_unique_files": len({d.doc_name for d in documents}),
            "index_dir": str(self.index_dir),
        }

    def load(self) -> None:
        self.doc_index = DocumentIndex.load(str(self.index_dir / "documents.json"))
        self.bm25.load(str(self.index_dir / "bm25"))
        self.dense.load(self.index_dir)
        logger.info("All indexes loaded")