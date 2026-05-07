"""
EvalLLM 2026 RAG Challenge — Generator (Mac-only build)

Mistral-7B-Instruct-v0.3 on Apple Silicon MPS in float16. No quantization
(bitsandbytes is unavailable on macOS), but fp16 + Mistral-7B fits comfortably
in 16 GB of unified memory and runs at ~20-30 tokens/sec on M2/M3/M4/M5.

Cite-as-you-go prompting:
    The system prompt asks the model to insert `[doc.pdf]` markers after each
    factual sentence. These markers are not the final Task 2 answer — Task 2 is
    handled by the NLI verifier in attribution.py — but they give the verifier
    a strong head start: it just has to validate / correct existing markers
    rather than place them from scratch.

Author: Sakayo Toadoum Sari (CRIL-PlotWeaver)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from utils import RetrievedDocument, get_device

logger = logging.getLogger("evalllm.generator")


# ============================================================================
# Prompt templates
# ============================================================================

DEFAULT_SYSTEM_PROMPT = (
    "Vous êtes un expert en défense et systèmes de drones. Répondez à la question "
    "en vous appuyant UNIQUEMENT sur les documents fournis. Soyez précis, factuel, "
    "et structuré.\n\n"
    "À la fin de chaque phrase factuelle, insérez le marqueur du document source "
    "entre crochets, par exemple : [nom_du_document.pdf]. Si une phrase n'est "
    "appuyée par aucun document fourni (transition, en-tête, connaissance "
    "générale), n'ajoutez aucun marqueur, ou utilisez [0]. Si l'information "
    "demandée n'est pas dans les documents, dites-le clairement."
)

DEFAULT_TEMPLATE = (
    "### Documents de référence (utilisez ces noms exacts pour les marqueurs):\n"
    "{context}\n\n"
    "### Question:\n{query}\n\n"
    "### Réponse (avec marqueurs [doc.pdf] après chaque phrase factuelle):\n"
)


class AnswerGenerator:
    """Loads Mistral-7B-Instruct on MPS and generates answers from retrieved docs."""

    def __init__(self, config: Dict[str, Any]):
        gen = config.get("generation", {})
        self.model_name: str = gen.get("model", "mistralai/Mistral-7B-Instruct-v0.3")

        inf = gen.get("inference", {})
        self.max_new_tokens: int = int(inf.get("max_new_tokens", 768))
        self.temperature: float = float(inf.get("temperature", 0.3))
        self.top_p: float = float(inf.get("top_p", 0.9))
        self.do_sample: bool = bool(inf.get("do_sample", True))
        self.repetition_penalty: float = float(inf.get("repetition_penalty", 1.1))

        prompt = gen.get("prompt", {})
        self.system_prompt: str = prompt.get("system", DEFAULT_SYSTEM_PROMPT)
        self.template: str = prompt.get("template", DEFAULT_TEMPLATE)
        self.context_max_chars: int = int(gen.get("context_max_chars", 12000))

        self.device = get_device()
        self.model = None
        self.tokenizer = None

    # ------------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------------

    def _load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        logger.info(f"Loading {self.model_name} on {self.device} (fp16)...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=False
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Mac M-series: fp16 on MPS. No bitsandbytes (not available on Darwin).
        dtype = torch.float16 if self.device == "mps" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        self.model.to(self.device)
        self.model.eval()
        logger.info("Generator ready.")

    # ------------------------------------------------------------------------
    # Context formatting
    # ------------------------------------------------------------------------

    def _format_context(self, docs: List[RetrievedDocument]) -> str:
        """Render retrieved docs into the prompt context, capped at context_max_chars."""
        chunks: List[str] = []
        total_chars = 0
        for d in docs:
            header = f"[Source: {d.document.doc_name} | page {d.document.page}]"
            body = d.document.content.strip()
            block = f"{header}\n{body}\n"
            if total_chars + len(block) > self.context_max_chars and chunks:
                break
            chunks.append(block)
            total_chars += len(block)
        return "\n---\n".join(chunks)

    # ------------------------------------------------------------------------
    # Prompt build (Mistral instruct format)
    # ------------------------------------------------------------------------

    def _build_prompt(self, query: str, context: str) -> str:
        user = self.template.format(context=context, query=query)
        # Mistral-Instruct chat format: [INST] system + user [/INST]
        return f"<s>[INST] {self.system_prompt}\n\n{user} [/INST]"

    # ------------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------------

    def generate(self, query: str, docs: List[RetrievedDocument]) -> str:
        self._load()
        import torch

        context = self._format_context(docs)
        prompt = self._build_prompt(query, context)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=8192,
        ).to(self.device)

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature if self.do_sample else 1.0,
                top_p=self.top_p,
                do_sample=self.do_sample,
                repetition_penalty=self.repetition_penalty,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Slice off the prompt; decode only the new tokens
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return text.strip()
