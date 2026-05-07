#!/usr/bin/env python3
"""
EvalLLM 2026 — Long-run Task 1 driver (v2: OOM-resilient).

Improvements vs v1:
    - Aggressive MPS memory cleanup between queries
    - On OOM, retry the same query up to 2 times after deeper cleanup
    - Periodic full restart of the model every N queries to defragment MPS
    - All other behaviors unchanged: streaming JSONL, resume on restart, etc.

Why this matters: macOS MPS gradually fragments unified memory across long
inference runs. After ~30-50 queries, even a 7B model can fail to allocate
because there's no contiguous block large enough. This script periodically
reloads the model to reset MPS state — costs ~60 sec per reset but prevents
5-15% of queries from OOM-failing.

Usage:
    python scripts/run_task1_long.py \
        --queries data/20260430_task1_test_query.json \
        --output  data/outputs/CRIL_tache1_run1.json \
        --restart-every 50
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Set

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils import (
    get_device_info,
    load_config,
    load_queries,
    setup_logging,
)
from indexer import HybridIndexer
from retriever import RetrievalPipeline
from generator import AnswerGenerator


logger = logging.getLogger("evalllm.long_runner")


_INTERRUPTED = False


def _on_sigint(signum, frame):
    global _INTERRUPTED
    _INTERRUPTED = True
    logger.warning("SIGINT received — will exit after current query completes.")


# ----------------------------------------------------------------------------
# Streaming JSONL helpers
# ----------------------------------------------------------------------------

def _completed_qids(jsonl_path: Path) -> Set[str]:
    """qids successfully completed (errors excluded so they get retried)."""
    done: Set[str] = set()
    if not jsonl_path.exists():
        return done
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                qid = obj.get("qid")
                meta = obj.get("metadata", {}) or {}
                if qid and not meta.get("error"):
                    done.add(qid)
            except json.JSONDecodeError:
                continue
    return done


def _append_jsonl(jsonl_path: Path, record: Dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


# ----------------------------------------------------------------------------
# Memory hygiene
# ----------------------------------------------------------------------------

def _aggressive_cleanup():
    """Free as much MPS / Python memory as possible between queries."""
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
            torch.mps.synchronize()
    except Exception as e:
        logger.debug(f"MPS cleanup minor error: {e}")
    gc.collect()


def _full_model_reset(generator: AnswerGenerator, config: Dict[str, Any]) -> AnswerGenerator:
    """Drop the model entirely and reload to reset MPS fragmentation."""
    logger.info("=== Full model reset to defragment MPS memory ===")
    try:
        generator.model = None
        generator.tokenizer = None
    except Exception:
        pass

    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
            torch.mps.synchronize()
    except Exception:
        pass
    gc.collect()
    time.sleep(2)

    new_gen = AnswerGenerator(config)
    new_gen._load()
    logger.info("=== Reset complete; model reloaded ===")
    return new_gen


# ----------------------------------------------------------------------------
# Per-query processing with OOM retry
# ----------------------------------------------------------------------------

def _process_one_query(
    q: Dict[str, Any],
    retrieval: RetrievalPipeline,
    generator: AnswerGenerator,
    max_retrieved: int,
    retrieval_only: bool,
    max_oom_retries: int = 2,
) -> Dict[str, Any]:
    qid = q["qid"]
    question = q["question"]
    in_meta = q.get("metadata", {}) or {}

    last_error = None
    for attempt in range(max_oom_retries + 1):
        try:
            t0 = datetime.now()
            retrieved = retrieval.retrieve(question, top_k=max_retrieved)
            t_retr = (datetime.now() - t0).total_seconds()

            answer = ""
            t_gen = 0.0
            if not retrieval_only:
                t0 = datetime.now()
                answer = generator.generate(question, retrieved)
                t_gen = (datetime.now() - t0).total_seconds()

            record = {
                "qid": qid,
                "question": question,
                "metadata": dict(in_meta),
                "retrieved": [
                    {"rank": r.rank, "doc_name": r.document.doc_name,
                     "page": r.document.page} for r in retrieved
                ],
                "answer": answer,
            }
            record["metadata"]["retrieval_seconds"] = round(t_retr, 2)
            record["metadata"]["generation_seconds"] = round(t_gen, 2)
            record["metadata"]["timestamp"] = datetime.now().isoformat()
            if attempt > 0:
                record["metadata"]["oom_retries"] = attempt
            return record

        except RuntimeError as e:
            err_str = str(e)
            last_error = err_str
            is_oom = ("out of memory" in err_str.lower()
                      or "MPS allocated" in err_str)
            if not is_oom:
                logger.exception(f"Non-OOM error on {qid}: {e}")
                break
            if attempt < max_oom_retries:
                logger.warning(
                    f"OOM on {qid} (attempt {attempt + 1}/{max_oom_retries + 1}). "
                    f"Cleanup + retry..."
                )
                _aggressive_cleanup()
                time.sleep(3)
                _aggressive_cleanup()
            else:
                logger.error(f"OOM on {qid} after {max_oom_retries + 1} attempts.")
        except Exception as e:
            last_error = str(e)
            logger.exception(f"Failed on {qid}: {e}")
            break

    return {
        "qid": qid,
        "question": question,
        "metadata": {**in_meta, "error": last_error or "unknown",
                     "timestamp": datetime.now().isoformat()},
        "retrieved": [],
        "answer": "",
    }


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def _format_progress_line(i: int, total_pending: int, qid: str,
                          record: Dict[str, Any], elapsed_s: float,
                          avg_gen_s: float, n_failed: int, n_oom: int) -> str:
    m = record["metadata"]
    if m.get("error"):
        body = "ERROR"
    else:
        ret_s = m.get("retrieval_seconds", 0)
        gen_s = m.get("generation_seconds", 0)
        body = f"ret={ret_s}s gen={gen_s}s ({len(record['answer'])} chars)"
    eta_s = (total_pending - i) * avg_gen_s if avg_gen_s else 0
    return (f"[{i}/{total_pending}] {qid}: {body} | "
            f"elapsed={elapsed_s/60:.1f}min, avg_gen={avg_gen_s:.0f}s, "
            f"eta={eta_s/60:.0f}min, errors={n_failed}, oom={n_oom}")


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--queries", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--restart-every", type=int, default=50,
                   help="Reload Mistral every N queries to defragment MPS "
                        "(default: 50; set 0 to disable)")
    args = p.parse_args()

    setup_logging()
    signal.signal(signal.SIGINT, _on_sigint)

    info = get_device_info()
    logger.info(f"Device: {info['device']} ({info.get('gpu_name')})")

    config = load_config(args.config)

    logger.info("Loading indexes...")
    indexer = HybridIndexer(config)
    indexer.load()
    retrieval = RetrievalPipeline(config)
    retrieval.load_indexes(indexer.bm25, indexer.dense, indexer.doc_index)

    if not args.retrieval_only:
        logger.info("Loading generator (Mistral-7B)...")
        generator = AnswerGenerator(config)
        generator._load()
        logger.info("Generator ready.")
    else:
        generator = None

    queries = load_queries(args.queries)
    if args.limit:
        queries = queries[:args.limit]
    logger.info(f"Will process {len(queries)} queries")

    jsonl = Path(args.output).with_suffix(".jsonl")
    done = _completed_qids(jsonl)
    if done:
        logger.info(f"Resume: {len(done)} successful queries already in {jsonl}")

    pending = [q for q in queries if q["qid"] not in done]
    logger.info(f"Pending: {len(pending)} queries (errors will be retried)")
    if args.restart_every > 0:
        logger.info(f"Will fully reload Mistral every {args.restart_every} successful queries")

    max_retrieved = int(config.get("submission", {}).get("max_retrieved", 10))

    t_overall_start = datetime.now()
    total_retrieval_s = 0.0
    total_generation_s = 0.0
    n_oom = 0
    n_failed = 0
    queries_since_reset = 0

    for i, q in enumerate(pending, start=1):
        if _INTERRUPTED:
            logger.warning(f"Interrupted before processing {q['qid']}; exiting cleanly.")
            break

        if (args.restart_every > 0
                and queries_since_reset >= args.restart_every
                and generator is not None):
            try:
                generator = _full_model_reset(generator, config)
                queries_since_reset = 0
            except Exception as e:
                logger.exception(f"Model reset failed: {e}; continuing with current model.")

        record = _process_one_query(
            q, retrieval, generator, max_retrieved, args.retrieval_only,
        )
        _append_jsonl(jsonl, record)

        m = record["metadata"]
        if m.get("error"):
            n_failed += 1
            if "out of memory" in str(m.get("error", "")).lower():
                n_oom += 1
        else:
            total_retrieval_s += float(m.get("retrieval_seconds", 0))
            total_generation_s += float(m.get("generation_seconds", 0))
            queries_since_reset += 1

        _aggressive_cleanup()

        elapsed = (datetime.now() - t_overall_start).total_seconds()
        ok = i - n_failed
        avg = total_generation_s / max(1, ok) if ok else 0
        logger.info(_format_progress_line(
            i, len(pending), q["qid"], record, elapsed, avg, n_failed, n_oom,
        ))

    total_elapsed = (datetime.now() - t_overall_start).total_seconds()
    logger.info("\n" + "=" * 60)
    logger.info("Run complete (or interrupted).")
    logger.info(f"  total elapsed     : {total_elapsed/60:.1f} min")
    logger.info(f"  total retrieval   : {total_retrieval_s/60:.1f} min")
    logger.info(f"  total generation  : {total_generation_s/60:.1f} min")
    logger.info(f"  queries failed    : {n_failed}")
    logger.info(f"  OOM-related fails : {n_oom}")
    logger.info(f"  results in        : {jsonl}")
    logger.info("\nFinalize with:")
    logger.info(f"  python src/pipeline.py finalize --jsonl {jsonl} "
                f"--output {args.output} --queries {args.queries}")
    return 0


if __name__ == "__main__":
    sys.exit(main())