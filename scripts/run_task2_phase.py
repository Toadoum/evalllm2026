#!/usr/bin/env python3
"""
EvalLLM 2026 — Task 2 driver (v3: short-fragment continuity).

v3 changes over v2:
    - Added --propagate-short flag (default ON) to handle short sentence
      fragments produced by aggressive sentence segmentation. The organizers
      use spaCy fr_core_news_sm which often splits "Sahel :" / "Altius 600M :"
      / list-item headers as separate sentences. NLI correctly marks these
      as [0] (they're not claims), but if the gold annotation attributes them
      to the same source as the surrounding text, we'd lose ~14% of points.

      With --propagate-short: any sentence with fewer than 4 words OR fewer
      than 20 chars gets the source of the most recent NON-short, attributed
      sentence in the same answer. If no prior attributed sentence exists,
      remains [0].

    - Added --no-propagate-short flag for ablation/comparison.

v2 features kept:
    - Filename aliases for organizer/index name mismatches
    - Source name reverse-mapping in output
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils import (
    Document, RetrievedDocument,
    get_device_info, load_config, setup_logging,
)
from indexer import HybridIndexer
from attribution import (
    NLIAttributor,
    _is_structural,
    _is_explicit_no_source,
    _strip_markers,
)


logger = logging.getLogger("evalllm.task2")


FILENAME_ALIASES: Dict[str, str] = {
    "r20-7111.pdf": "2021_rapport_senat_r20-7111.pdf",
}


def _is_short_fragment(text: str) -> bool:
    """A 'short fragment' is too short to be a claim — segmentation artifact.
    Examples: 'Voici', 'Sahel :', 'Altius 600M :', 'Décollage'."""
    clean = text.strip().rstrip(':').rstrip(',').strip()
    n_words = len(re.findall(r'\b\w+\b', clean, flags=re.UNICODE))
    return n_words < 4 or len(clean) < 20


def _normalize_doc_lookup(
    doc_name: str,
    page: int,
    indexer: HybridIndexer,
    use_aliases: bool = True,
) -> Optional[Document]:
    doc = indexer.doc_index.get_by_name_page(doc_name, page)
    if doc is not None:
        return doc
    if use_aliases and doc_name in FILENAME_ALIASES:
        alias = FILENAME_ALIASES[doc_name]
        doc = indexer.doc_index.get_by_name_page(alias, page)
        if doc is not None:
            return doc
    return None


def attribute_sentence(
    attributor: NLIAttributor,
    sentence_text: str,
    documents: List[RetrievedDocument],
) -> Dict[str, Any]:
    if _is_structural(sentence_text):
        return {"source": "0", "page": None, "confidence": 0.0,
                "is_structural": True}

    clean = _strip_markers(sentence_text)

    if _is_explicit_no_source(clean):
        return {"source": "0", "page": None, "confidence": 1.0,
                "forced_no_source": True}

    if not documents:
        return {"source": "0", "page": None, "confidence": 0.0,
                "no_documents": True}

    scored = attributor._score(
        [d.document.content for d in documents], clean
    )
    if not scored:
        return {"source": "0", "page": None, "confidence": 0.0}

    entail_key = next(
        (k for k in scored[0].keys() if "entail" in k), "entailment"
    )
    best_idx, best_p = -1, -1.0
    for i, s in enumerate(scored):
        p = s.get(entail_key, 0.0)
        if p > best_p:
            best_p = p
            best_idx = i

    if best_idx < 0 or best_p < attributor.weak_threshold:
        return {"source": "0", "page": None, "confidence": float(best_p)}

    best_doc = documents[best_idx]
    return {
        "source": best_doc.document.doc_name,
        "page": best_doc.document.page,
        "confidence": float(best_p),
    }


def process_input_file(
    input_path: Path,
    output_path: Path,
    indexer: HybridIndexer,
    attributor: NLIAttributor,
    run_name: str,
    use_aliases: bool = True,
    propagate_short: bool = True,
) -> Dict[str, Any]:
    data = json.load(open(input_path, encoding="utf-8"))
    org_run_id = data.get("run_id", "unknown")
    n_qas = len(data.get("results", []))
    logger.info(f"Loaded {input_path.name}: org_run_id={org_run_id}, "
                f"n_qas={n_qas}")

    out_results: List[Dict[str, Any]] = []
    n_sent_total = 0
    n_attributed = 0
    n_zero = 0
    n_aliased = 0
    n_missing = 0
    n_short_propagated = 0

    for qa_i, qa in enumerate(data["results"], start=1):
        qid = qa["qid"]
        question = qa.get("question", "")

        rdocs: List[RetrievedDocument] = []
        for entry in qa.get("retrieved", []):
            requested_name = entry["doc_name"]
            requested_page = entry["page"]
            doc = _normalize_doc_lookup(requested_name, requested_page,
                                        indexer, use_aliases)
            if doc is None:
                n_missing += 1
                continue
            if doc.doc_name != requested_name:
                n_aliased += 1
            rdocs.append(RetrievedDocument(
                document=doc,
                score=0.0,
                rank=int(entry.get("rank", 0)),
            ))

        # First pass: NLI-attribute every sentence
        scored_sentences: List[Tuple[str, str, str]] = []  # (sid, text, source)
        for s in qa.get("answer_sentences", []):
            sid = s["sid"]
            text = s["text"]
            attr = attribute_sentence(attributor, text, rdocs)
            source = attr["source"]
            # Convert to ORIGINAL organizer-provided filename
            if source != "0":
                for orig, alias in FILENAME_ALIASES.items():
                    if source == alias:
                        source = orig
                        break
            scored_sentences.append((sid, text, source))

        # Second pass: propagate source from previous attributed sentence
        # to short fragments (segmentation artifacts)
        if propagate_short:
            last_real_source: Optional[str] = None
            for i, (sid, text, source) in enumerate(scored_sentences):
                if _is_short_fragment(text):
                    if source == "0" and last_real_source is not None:
                        scored_sentences[i] = (sid, text, last_real_source)
                        n_short_propagated += 1
                else:
                    if source != "0":
                        last_real_source = source

        # Build output
        out_sentences = []
        for sid, text, source in scored_sentences:
            out_sentences.append({
                "sid": sid,
                "text": text,
                "source": source,
            })
            n_sent_total += 1
            if source == "0":
                n_zero += 1
            else:
                n_attributed += 1

        out_qa = {
            "qid": qid,
            "question": question,
            "retrieved": qa.get("retrieved", []),
            "answer_sentences": out_sentences,
        }
        if "metadata" in qa:
            out_qa["metadata"] = qa["metadata"]

        out_results.append(out_qa)

        if qa_i % 5 == 0 or qa_i == n_qas:
            logger.info(f"  [{qa_i}/{n_qas}] processed; "
                        f"running totals: {n_attributed} attributed, "
                        f"{n_zero} [0]")

    submission = {
        "run_id": run_name,
        "task2_for_run": org_run_id,
        "parameters": {
            "method": "nli",
            "nli_model": attributor.model_name,
            "nli_entail_threshold": attributor.entail_threshold,
            "nli_weak_threshold": attributor.weak_threshold,
            "max_premise_chars": attributor.max_premise_chars,
            "use_filename_aliases": use_aliases,
            "propagate_short_fragments": propagate_short,
            "device": get_device_info(),
        },
        "results": out_results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(submission, f, ensure_ascii=False, indent=2)
    logger.info(f"  Wrote {output_path.name}: "
                f"{n_attributed}/{n_sent_total} attributed "
                f"({100*n_attributed/n_sent_total:.0f}%), "
                f"{n_zero} [0]; alias-fixes: {n_aliased}, "
                f"short-propagated: {n_short_propagated}")
    return {
        "input": str(input_path),
        "output": str(output_path),
        "n_qas": n_qas,
        "n_sentences": n_sent_total,
        "n_attributed": n_attributed,
        "n_zero": n_zero,
        "n_aliased": n_aliased,
        "n_missing": n_missing,
        "n_short_propagated": n_short_propagated,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--input-dir", default="data/task2_inputs")
    p.add_argument("--output-dir", default="data/outputs/task2")
    p.add_argument("--team-name", default="CRIL")
    p.add_argument("--run-suffix", default="run1")
    p.add_argument("--only", default=None)
    p.add_argument("--no-aliases", action="store_true")
    p.add_argument("--no-propagate-short", action="store_true",
                   help="Disable short-fragment continuity (ablation)")
    args = p.parse_args()

    setup_logging()

    config = load_config(args.config)

    logger.info("Loading indexes...")
    indexer = HybridIndexer(config)
    indexer.load()

    attributor = NLIAttributor(config)
    attributor._load()

    use_aliases = not args.no_aliases
    propagate_short = not args.no_propagate_short

    if use_aliases:
        logger.info(f"Filename aliases enabled: {len(FILENAME_ALIASES)} mappings")
        for k, v in FILENAME_ALIASES.items():
            logger.info(f"  {k} → {v}")
    if propagate_short:
        logger.info("Short-fragment continuity ENABLED (sentences <4 words "
                    "inherit source from previous attributed sentence)")

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        logger.error(f"Input dir not found: {input_dir}")
        return 1
    input_files = sorted(input_dir.glob("*/output.json"))
    if args.only:
        input_files = [p for p in input_files if p.parent.name == args.only]
    if not input_files:
        logger.error(f"No input files found under {input_dir}")
        return 1
    logger.info(f"Found {len(input_files)} input files to process")

    output_dir = Path(args.output_dir)
    summaries = []
    for input_path in input_files:
        org_run = input_path.parent.name
        out_name = f"{args.team_name}_tache2_{args.run_suffix}_{org_run}.json"
        output_path = output_dir / out_name
        if output_path.exists() and not args.only:
            logger.info(f"SKIP (already done): {output_path.name}")
            continue
        try:
            summary = process_input_file(
                input_path, output_path, indexer, attributor,
                run_name=f"{args.team_name}_tache2_{args.run_suffix}",
                use_aliases=use_aliases,
                propagate_short=propagate_short,
            )
            summaries.append(summary)
        except Exception as e:
            logger.exception(f"Failed on {input_path}: {e}")

    logger.info("\n" + "="*60)
    logger.info("Task 2 complete.")
    total_sents = sum(s["n_sentences"] for s in summaries)
    total_attr = sum(s["n_attributed"] for s in summaries)
    total_zero = sum(s["n_zero"] for s in summaries)
    total_aliased = sum(s["n_aliased"] for s in summaries)
    total_short_prop = sum(s["n_short_propagated"] for s in summaries)
    logger.info(f"  files processed       : {len(summaries)}")
    logger.info(f"  total sentences       : {total_sents}")
    logger.info(f"  attributed            : {total_attr} "
                f"({100*total_attr/max(1,total_sents):.0f}%)")
    logger.info(f"  ungrounded [0]        : {total_zero} "
                f"({100*total_zero/max(1,total_sents):.0f}%)")
    logger.info(f"  alias-fixed lookups   : {total_aliased}")
    logger.info(f"  short fragments propagated: {total_short_prop}")
    return 0


if __name__ == "__main__":
    sys.exit(main())