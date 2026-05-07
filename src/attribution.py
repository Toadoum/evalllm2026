"""
EvalLLM 2026 RAG Challenge — Task 2: NLI-based Source Attribution (v4.3)

For each sentence in the generated answer, decide whether it is entailed by
any of the retrieved chunks. Attribute it accordingly:

    [doc.pdf]   — sentence entailed by the chunk from doc.pdf
    [0]         — sentence not entailed by any retrieved chunk
                  (hallucination, transition, general knowledge)
    (no marker) — heading / horizontal rule / very short fragment with no claim

v4.3 fixes:
    1. Strip any existing inline [...] markers from each sentence BEFORE
       annotating, so we don't produce double-markers like "...text.[a.pdf].[b.pdf]"
    2. Stricter default thresholds (0.70 / 0.50) — the old 0.55 / 0.35 attributed
       everything because mDeBERTa-XNLI compresses entailment probs on French
       technical text.
    3. "No-doc-found" sentence detection — sentences that explicitly say "aucun
       document ne traite", "il n'y a pas de document", etc. are forced to [0]
       regardless of NLI output, because NLI happily picks an unrelated chunk
       for them.

Why NLI and not similarity?
    Embedding similarity confuses topical relatedness with logical entailment.
    Two sentences can be cosine-close while one's claim is unsupported by the
    other. NLI is the precise tool: P(entailment | premise=chunk, hypothesis=
    sentence). Default model is mDeBERTa-v3-base XNLI (multilingual, 280M
    params, runs in ~1.2 GB on MPS).

Author: Sakayo Toadoum Sari (CRIL-PlotWeaver)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from utils import RetrievedDocument, get_device

logger = logging.getLogger("evalllm.attribution")


# ============================================================================
# Sentence segmentation (French-aware, keeps headings as structural)
# ============================================================================

_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")
_LIST_RE = re.compile(r"^\s*[-*•\u2022]\s+\S")
_HRULE_RE = re.compile(r"^\s*[-=*_]{3,}\s*$")
_SENT_SPLIT_RE = re.compile(
    r"(?<=[.!?…])\s+(?=[A-ZÀ-ÖØ-Þ«\"\(])",
    flags=re.UNICODE,
)

# Match any [something] marker — used to strip Mistral's inline citations
# before handing sentences to NLI. Covers [foo.pdf], [Source: X | page 12],
# [0], [MQ-9 Reaper], etc.
_EXISTING_MARKER_RE = re.compile(r"\[[^\[\]]*\]")

# Patterns that indicate a sentence is explicitly saying "no source". When any
# of these match, we force [0] regardless of NLI — NLI tends to pick *some*
# chunk and attribute these anyway, which is wrong.
_NO_SOURCE_PATTERNS = [
    r"\bil n['']y a pas de document\b",
    r"\baucun document\b",
    r"\bpas de document fourni\b",
    r"\bne traite (?:pas |explicitement )?de\b",
    r"\bn['']est (?:pas )?(?:mentionn|abord|trait)",
    r"\bles documents fournis ne\b",
    r"\bl['']information (?:demand[ée]e )?n['']est pas\b",
]
_NO_SOURCE_RE = re.compile("|".join(_NO_SOURCE_PATTERNS), flags=re.IGNORECASE)


def _strip_markers(text: str) -> str:
    """Remove any existing [bracketed] markers from the sentence."""
    cleaned = _EXISTING_MARKER_RE.sub("", text)
    # Collapse resulting double spaces and tidy punctuation spacing
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Fix " ." → "." and " ," → ","
    cleaned = re.sub(r"\s+([.,;:!?)])", r"\1", cleaned)
    return cleaned


def _split_into_units(text: str) -> List[str]:
    """Split into structural lines + sentences within paragraph lines."""
    units: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue
        if _HEADING_RE.match(line) or _HRULE_RE.match(line) or _LIST_RE.match(line):
            units.append(line)
            continue
        for s in _SENT_SPLIT_RE.split(line):
            s = s.strip()
            if s:
                units.append(s)
    return units


def _is_structural(unit: str) -> bool:
    """Headings, rules, and very short fragments are structural (no claim)."""
    if _HEADING_RE.match(unit) or _HRULE_RE.match(unit):
        return True
    words = re.findall(r"\b\w+\b", unit, flags=re.UNICODE)
    return len(words) < 4


def _is_explicit_no_source(unit: str) -> bool:
    """Detect sentences that explicitly say 'no document available'."""
    return bool(_NO_SOURCE_RE.search(unit))


# ============================================================================
# Data classes
# ============================================================================

@dataclass
class AttributedPassage:
    text: str
    source: Optional[str] = None
    page: Optional[int] = None
    confidence: float = 0.0
    is_structural: bool = False
    is_ungrounded: bool = False  # The "[0]" bucket
    nli_scores: Optional[Dict[str, float]] = None


@dataclass
class AttributedResponse:
    original_response: str
    passages: List[AttributedPassage]
    annotated_response: str
    metadata: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# NLI attributor
# ============================================================================

class NLIAttributor:
    """Multilingual NLI for sentence-level grounding decisions."""

    DEFAULT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

    def __init__(self, config: Dict[str, Any]):
        t2 = config.get("task2", {})
        self.model_name: str = t2.get("nli_model", self.DEFAULT_MODEL)
        # Raised defaults from (0.55, 0.35) — those were producing 95% attribution.
        # Empirically on French technical text the model's entailment probs are
        # compressed; anything below 0.70 rarely means actual entailment.
        self.entail_threshold: float = float(t2.get("nli_entail_threshold", 0.70))
        self.weak_threshold: float = float(t2.get("nli_weak_threshold", 0.50))
        self.max_premise_chars: int = int(t2.get("nli_max_premise_chars", 1500))
        self.batch_size: int = int(t2.get("nli_batch_size", 8))

        self.device = get_device()
        self.tokenizer = None
        self.model = None
        self._entail_idx: Optional[int] = None

    # ------------------------------------------------------------------------
    # Lazy load
    # ------------------------------------------------------------------------

    def _load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        logger.info(f"Loading NLI model: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        dtype = torch.float16 if self.device == "mps" else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, torch_dtype=dtype
        )
        self.model.to(self.device)
        self.model.eval()

        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        for idx, name in id2label.items():
            if "entail" in name:
                self._entail_idx = idx
                break
        if self._entail_idx is None:
            self._entail_idx = 0
        logger.info(f"NLI model ready. Entailment class id = {self._entail_idx} "
                    f"(labels: {id2label})")
        logger.info(f"Thresholds: entail >= {self.entail_threshold}, "
                    f"weak >= {self.weak_threshold} (below → [0])")

    # ------------------------------------------------------------------------
    # NLI scoring
    # ------------------------------------------------------------------------

    def _score(self, premises: List[str], hypothesis: str) -> List[Dict[str, float]]:
        if not premises:
            return []
        import torch

        premises = [p[: self.max_premise_chars] for p in premises]
        out: List[Dict[str, float]] = []
        for start in range(0, len(premises), self.batch_size):
            batch_p = premises[start:start + self.batch_size]
            enc = self.tokenizer(
                batch_p,
                [hypothesis] * len(batch_p),
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
            id2label = self.model.config.id2label
            for row in probs:
                out.append({
                    str(id2label[i]).lower(): float(row[i])
                    for i in range(len(row))
                })
        return out

    # ------------------------------------------------------------------------
    # Per-sentence attribution
    # ------------------------------------------------------------------------

    def _attribute_sentence(
        self,
        sentence_with_markers: str,
        documents: List[RetrievedDocument],
    ) -> AttributedPassage:
        # Structural lines (headings, rules, very short fragments) — no claim
        if _is_structural(sentence_with_markers):
            return AttributedPassage(text=sentence_with_markers, is_structural=True)

        # Strip any inline [...] markers before NLI scoring — avoids (a) noise
        # in the entailment judgement and (b) double-markers in the output
        clean_sentence = _strip_markers(sentence_with_markers)

        # Force [0] when the sentence explicitly says "no document" — NLI would
        # otherwise pick some unrelated chunk
        if _is_explicit_no_source(clean_sentence):
            return AttributedPassage(
                text=clean_sentence,
                is_ungrounded=True,
                confidence=1.0,
                nli_scores={"forced_no_source": 1.0},
            )

        scored = self._score([d.document.content for d in documents], clean_sentence)
        if not scored:
            return AttributedPassage(text=clean_sentence, is_ungrounded=True)

        entail_key = next(
            (k for k in scored[0].keys() if "entail" in k),
            "entailment",
        )

        best_idx, best_p = -1, -1.0
        for i, s in enumerate(scored):
            p = s.get(entail_key, 0.0)
            if p > best_p:
                best_p = p
                best_idx = i

        if best_idx < 0 or best_p < self.weak_threshold:
            return AttributedPassage(
                text=clean_sentence,
                is_ungrounded=True,
                confidence=max(0.0, best_p),
                nli_scores=scored[best_idx] if best_idx >= 0 else None,
            )

        best_doc = documents[best_idx]
        return AttributedPassage(
            text=clean_sentence,
            source=best_doc.document.doc_name,
            page=best_doc.document.page,
            confidence=best_p,
            nli_scores=scored[best_idx],
        )

    # ------------------------------------------------------------------------
    # Annotated-response builder
    # ------------------------------------------------------------------------

    @staticmethod
    def _build_annotated(passages: List[AttributedPassage]) -> str:
        out: List[str] = []
        for p in passages:
            if p.is_structural:
                out.append(p.text)
            elif p.source:
                out.append(f"{p.text}[{p.source}]")
            else:
                out.append(f"{p.text}[0]")
        return "\n\n".join(out)

    # ------------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------------

    def attribute(
        self,
        response: str,
        documents: List[RetrievedDocument],
    ) -> AttributedResponse:
        if not response.strip():
            return AttributedResponse(
                original_response=response,
                passages=[],
                annotated_response="",
                metadata={"empty_response": True},
            )

        # No retrieved docs -> every claim is [0]
        if not documents:
            units = _split_into_units(response)
            passages = []
            for u in units:
                if _is_structural(u):
                    passages.append(AttributedPassage(text=u, is_structural=True))
                else:
                    passages.append(AttributedPassage(
                        text=_strip_markers(u), is_ungrounded=True,
                    ))
            return AttributedResponse(
                original_response=response,
                passages=passages,
                annotated_response=self._build_annotated(passages),
                metadata={"no_documents": True},
            )

        self._load()
        units = _split_into_units(response)
        passages = [self._attribute_sentence(u, documents) for u in units]

        # Mean confidence across attributed passages — useful for paper analysis
        confidences = [p.confidence for p in passages if p.source and p.confidence > 0]
        mean_conf = sum(confidences) / len(confidences) if confidences else 0.0

        return AttributedResponse(
            original_response=response,
            passages=passages,
            annotated_response=self._build_annotated(passages),
            metadata={
                "method": "nli",
                "model": self.model_name,
                "n_units": len(units),
                "n_structural": sum(1 for p in passages if p.is_structural),
                "n_attributed": sum(1 for p in passages if p.source),
                "n_ungrounded": sum(1 for p in passages if p.is_ungrounded),
                "entail_threshold": self.entail_threshold,
                "weak_threshold": self.weak_threshold,
                "mean_attributed_confidence": round(mean_conf, 3),
            },
        )
