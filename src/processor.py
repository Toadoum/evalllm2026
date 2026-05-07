"""
EvalLLM 2026 RAG Challenge — Document Processor (Mac-only build)

Parses PDFs into one Document per *physical* page (cover = page 1), as required
by the challenge's evaluation granularity. Uses PyMuPDF for speed and accuracy
on French defense PDFs (which often have multi-column layouts and embedded
images that pdfplumber stumbles on).

Caches per-PDF parse results keyed by file MD5, so re-indexing only re-reads
PDFs that actually changed.

Author: Sakayo Toadoum Sari (CRIL-PlotWeaver)
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils import Document, clean_text, file_md5

logger = logging.getLogger("evalllm.processor")


class DocumentProcessor:
    """PDF → list of Document (one per page)."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.cache_dir = Path(config["paths"].get("cache_dir", "data/cache")) / "pdf_parse"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_page_chars = int(
            config.get("processing", {}).get("min_page_chars", 30)
        )

    # ------------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------------

    def process_corpus(self, corpus_dir: str) -> List[Document]:
        """Parse every PDF in `corpus_dir` (recursive). Returns all Documents."""
        corpus = Path(corpus_dir)
        if not corpus.is_dir():
            raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

        pdfs = sorted(corpus.rglob("*.pdf"))
        if not pdfs:
            raise FileNotFoundError(f"No PDFs found under {corpus_dir}")

        logger.info(f"Processing {len(pdfs)} PDFs from {corpus_dir}")
        all_docs: List[Document] = []
        for i, pdf in enumerate(pdfs, 1):
            try:
                docs = self._process_one(pdf)
                all_docs.extend(docs)
                if i % 25 == 0 or i == len(pdfs):
                    logger.info(f"  [{i}/{len(pdfs)}] processed: total pages so far = {len(all_docs)}")
            except Exception as e:
                logger.error(f"Failed to parse {pdf.name}: {e}")
        logger.info(f"Done: {len(all_docs)} pages from {len(pdfs)} PDFs")
        return all_docs

    # ------------------------------------------------------------------------
    # Per-PDF processing with cache
    # ------------------------------------------------------------------------

    def _process_one(self, pdf_path: Path) -> List[Document]:
        cached = self._load_cache(pdf_path)
        if cached is not None:
            return cached

        pages = self._parse_pdf(pdf_path)
        docs: List[Document] = []
        for physical_page, text in pages:
            text = clean_text(text)
            if len(text) < self.min_page_chars:
                # Skip near-empty pages (covers, blank pages, image-only) so they
                # don't pollute the index with noise that shifts rankings.
                continue
            docs.append(Document(
                doc_id=f"{pdf_path.name}::page_{physical_page}",
                doc_name=pdf_path.name,
                page=physical_page,
                content=text,
                metadata={"source_path": str(pdf_path)},
            ))
        self._save_cache(pdf_path, docs)
        return docs

    def _parse_pdf(self, pdf_path: Path) -> List:
        """Return list of (physical_page_1_indexed, text) tuples."""
        import fitz  # PyMuPDF
        out = []
        doc = fitz.open(str(pdf_path))
        try:
            for i, page in enumerate(doc, start=1):  # i is the physical page (cover = 1)
                text = page.get_text("text") or ""
                out.append((i, text))
        finally:
            doc.close()
        return out

    # ------------------------------------------------------------------------
    # Cache (keyed by file md5 to be safe across re-runs)
    # ------------------------------------------------------------------------

    def _cache_path(self, pdf_path: Path) -> Path:
        h = file_md5(str(pdf_path))[:16]
        return self.cache_dir / f"{pdf_path.stem}__{h}.pkl"

    def _load_cache(self, pdf_path: Path) -> Optional[List[Document]]:
        cp = self._cache_path(pdf_path)
        if not cp.exists():
            return None
        try:
            with open(cp, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            logger.warning(f"Cache read failed for {pdf_path.name}: {e}")
            return None

    def _save_cache(self, pdf_path: Path, docs: List[Document]) -> None:
        cp = self._cache_path(pdf_path)
        try:
            with open(cp, "wb") as f:
                pickle.dump(docs, f)
        except Exception as e:
            logger.warning(f"Cache write failed for {pdf_path.name}: {e}")


# ============================================================================
# DocumentIndex — the in-memory store, with (doc_name, page) lookup
# ============================================================================

class DocumentIndex:
    """List of Documents with handy accessors and JSON persistence."""

    def __init__(self, documents: List[Document]):
        self.documents = list(documents)
        self._by_id: Dict[str, int] = {d.doc_id: i for i, d in enumerate(self.documents)}
        self._by_name_page: Dict[tuple, int] = {
            (d.doc_name, d.page): i for i, d in enumerate(self.documents)
        }

    def __len__(self) -> int:
        return len(self.documents)

    def __getitem__(self, idx: int) -> Document:
        return self.documents[idx]

    def get_by_id(self, doc_id: str) -> Optional[Document]:
        i = self._by_id.get(doc_id)
        return self.documents[i] if i is not None else None

    def get_by_name_page(self, doc_name: str, page: int) -> Optional[Document]:
        i = self._by_name_page.get((doc_name, page))
        return self.documents[i] if i is not None else None

    # JSON persistence (the on-disk source of truth for the indexer)
    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump([d.to_dict() for d in self.documents], f, ensure_ascii=False)
        logger.info(f"DocumentIndex saved: {len(self)} documents → {path}")

    @classmethod
    def load(cls, path: str) -> "DocumentIndex":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        docs = [Document(**d) for d in raw]
        logger.info(f"DocumentIndex loaded: {len(docs)} documents from {path}")
        return cls(docs)
