"""
EvalLLM 2026 RAG Challenge — Utilities (Mac-only build)
Author: Sakayo Toadoum Sari (CRIL-PlotWeaver)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


logger = logging.getLogger("evalllm.utils")


# ============================================================================
# Device detection — Mac-first
# ============================================================================

def get_device() -> str:
    """
    Return the best available torch device for this Mac.
    Priority: MPS (Apple Silicon) > CPU. CUDA is reported if present but not
    expected on the target Mac M5.
    """
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return "mps"
    return "cpu"


def get_device_info() -> Dict[str, Any]:
    """Detailed device info for the submission `parameters` block."""
    import torch
    info = {
        "platform": platform.system(),
        "platform_release": platform.release(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": get_device(),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available():
        info["gpu_name"] = "Apple Silicon GPU (MPS)"
    else:
        info["gpu_name"] = None
    return info


# ============================================================================
# Configuration
# ============================================================================

def load_config(path: str = "configs/config.yaml") -> Dict[str, Any]:
    """Load YAML config and stamp the detected device into it."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_detected_device"] = get_device()
    return cfg


# ============================================================================
# Logging
# ============================================================================

def setup_logging(log_dir: str = "logs", name: str = "evalllm",
                  level: int = logging.INFO) -> logging.Logger:
    """File + console logger. Avoids the duplicate-handler issue from v3."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(log_dir) / f"{name}_{timestamp}.log"

    root = logging.getLogger("evalllm")
    root.setLevel(level)
    # Reset to avoid duplicate handlers when called repeatedly
    for h in list(root.handlers):
        root.removeHandler(h)

    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    root.addHandler(ch)

    # Squash noisy third-party loggers
    for noisy in ("transformers", "huggingface_hub", "sentence_transformers",
                  "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return root


# ============================================================================
# Data classes
# ============================================================================

@dataclass
class Document:
    """One indexed unit = one PDF page."""
    doc_id: str
    doc_name: str
    page: int          # physical page number (cover = page 1)
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def unique_id(self) -> str:
        return f"{self.doc_name}::page_{self.page}"


@dataclass
class RetrievedDocument:
    """A Document with retrieval metadata."""
    document: Document
    score: float
    rank: int
    retriever: str = "hybrid"  # "sparse" | "dense" | "hybrid"

    def to_submission_format(self) -> Dict[str, Any]:
        """The {rank, doc_name, page} entry the challenge expects in `retrieved`."""
        return {
            "rank": self.rank,
            "doc_name": self.document.doc_name,
            "page": self.document.page,
        }


@dataclass
class QueryResult:
    """One query's full result: retrieved pages + generated answer."""
    qid: str
    question: str
    retrieved: List[RetrievedDocument]
    answer: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_submission_format(self) -> Dict[str, Any]:
        return {
            "qid": self.qid,
            "question": self.question,
            "retrieved": [r.to_submission_format() for r in self.retrieved],
            "answer": self.answer,
            "metadata": self.metadata,
        }


# ============================================================================
# IO helpers
# ============================================================================

def load_queries(path: str) -> List[Dict[str, Any]]:
    """Load a queries JSON file. Tolerates both top-level list and {results: [...]}."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    return data.get("results", [])


def save_submission(results: List[QueryResult], output_path: str,
                    run_id: str, parameters: Dict[str, Any]) -> None:
    """Write a Task 1 / retrieval-only submission file."""
    submission = {
        "run_id": run_id,
        "parameters": parameters,
        "results": [r.to_submission_format() for r in results],
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(submission, f, ensure_ascii=False, indent=2)


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# Text helpers
# ============================================================================

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def clean_text(text: str) -> str:
    """Mild cleanup of PDF-extracted text. Conservative — does not destroy content."""
    text = _CONTROL_CHARS.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)        # collapse runs of horizontal whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)     # collapse paragraph breaks
    return text.strip()


# ============================================================================
# Carbon tracking — cheap timer + peak GPU memory if CUDA
# ============================================================================

class CarbonTracker:
    """Tracks duration of named tasks. Reports go in submission `parameters`."""

    def __init__(self) -> None:
        self.records: List[Dict[str, Any]] = []
        self._start: Optional[datetime] = None
        self._task: Optional[str] = None

    def start(self, task_name: str) -> None:
        self._start = datetime.now()
        self._task = task_name
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    def stop(self) -> Dict[str, Any]:
        if self._start is None:
            return {}
        duration = (datetime.now() - self._start).total_seconds()
        record: Dict[str, Any] = {"task": self._task, "duration_seconds": duration}
        try:
            import torch
            if torch.cuda.is_available():
                record["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
        except Exception:
            pass
        self.records.append(record)
        self._start = None
        self._task = None
        return record

    def summary(self) -> Dict[str, Any]:
        total = sum(r["duration_seconds"] for r in self.records)
        return {
            "total_duration_seconds": round(total, 2),
            "total_duration_hours": round(total / 3600, 4),
            "tasks": self.records,
            "green_algorithms_url": "http://calculator.green-algorithms.org/",
        }


# ============================================================================
# Retrieval metrics (for local validation, not submission)
# ============================================================================

def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for d in retrieved[:k] if d in set(relevant))
    return hits / k


def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    rel = set(relevant)
    if not rel:
        return 0.0
    hits = sum(1 for d in retrieved[:k] if d in rel)
    return hits / len(rel)


def mrr(retrieved: List[str], relevant: List[str]) -> float:
    rel = set(relevant)
    for i, d in enumerate(retrieved):
        if d in rel:
            return 1.0 / (i + 1)
    return 0.0
