#!/usr/bin/env python3
"""
EvalLLM 2026 RAG Challenge — Pipeline CLI (Mac-only build, v4.2)

Subcommands:
    info       — show device + config snapshot
    index      — parse PDFs and build BM25 + dense indexes
    rebuild    — rebuild FAISS from saved embeddings (no re-encode)
    retrieve   — retrieval-only (no generation; fast smoke test)
    run        — full Task 1: retrieve + generate (streams to JSONL)
    run_one    — process ONE query and append to JSONL (for shell-loop runs)
    finalize   — merge Task 1 JSONL into the final submission JSON
    task2      — Task 2 source attribution on a Task 1 output file
    query      — interactive single-query test

All subcommands take `--config` (default: configs/config.yaml).

v4.2 changes (crash-safe run path):
    - `run` now appends each completed query to {output_path}.jsonl as it finishes
    - On restart, already-completed qids are skipped
    - `finalize` converts the JSONL into the submission JSON format
    - `run_one` lets a shell loop call Python once per query so memory is fully
      released between queries (defends against OOM drift on long runs)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from tqdm import tqdm

from utils import (
    CarbonTracker,
    QueryResult,
    get_device_info,
    load_config,
    load_queries,
    save_submission,
    setup_logging,
)
from processor import DocumentProcessor
from indexer import HybridIndexer
from retriever import RetrievalPipeline
from generator import AnswerGenerator
from attribution import NLIAttributor


logger = logging.getLogger("evalllm.pipeline")


# ============================================================================
# Streaming JSONL helpers
# ============================================================================

def _jsonl_path(output_path: str) -> Path:
    """Sibling .jsonl file where partial results are appended."""
    return Path(output_path).with_suffix(".jsonl")


def _completed_qids(jsonl_path: Path) -> Set[str]:
    """Return set of qids already present in the JSONL (for resume)."""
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
                if qid:
                    done.add(qid)
            except json.JSONDecodeError:
                continue
    return done


def _append_jsonl(jsonl_path: Path, record: Dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_jsonl(jsonl_path: Path) -> List[Dict[str, Any]]:
    if not jsonl_path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning(f"Skipping malformed JSONL line: {line[:80]}")
    return out


# ============================================================================
# The pipeline class
# ============================================================================

class EvalLLMPipeline:
    """Holds shared state across CLI invocations."""

    def __init__(self, config_path: str = "configs/config.yaml") -> None:
        self.config_path = config_path
        self.config: Dict[str, Any] = load_config(config_path)

        self.index_dir = Path(self.config["paths"]["index_dir"])
        self.outputs_dir = Path(self.config["paths"].get("outputs_dir", "data/outputs"))
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        self.indexer: Optional[HybridIndexer] = None
        self.retrieval: Optional[RetrievalPipeline] = None
        self.generator: Optional[AnswerGenerator] = None
        self.attributor: Optional[NLIAttributor] = None

        self.carbon = CarbonTracker()

        info = get_device_info()
        logger.info(f"Device: {info['device']} ({info.get('gpu_name')})")

    # ------------------------------------------------------------------------
    # INDEX
    # ------------------------------------------------------------------------

    def index_corpus(self, corpus_dir: str, force: bool = False) -> Dict[str, Any]:
        if not force and (self.index_dir / "documents.json").exists():
            logger.info(f"Index already exists at {self.index_dir}. Use --force to rebuild.")
            return {"status": "skipped", "reason": "index_exists"}

        self.carbon.start("indexing")
        proc = DocumentProcessor(self.config)
        documents = proc.process_corpus(corpus_dir)
        if not documents:
            return {"status": "error", "reason": "no_documents"}

        self.indexer = HybridIndexer(self.config)
        stats = self.indexer.build(documents)
        carbon_stats = self.carbon.stop()
        stats["carbon"] = carbon_stats
        return stats

    def rebuild_faiss(self) -> Dict[str, Any]:
        emb = self.index_dir / "embeddings.npy"
        if not emb.exists():
            raise FileNotFoundError(f"No saved embeddings at {emb} — run `index` first.")
        self.indexer = HybridIndexer(self.config)
        self.indexer.dense.rebuild_from_embeddings(str(emb))
        self.indexer.dense.save(self.index_dir)
        return {"status": "ok", "vectors": self.indexer.dense.index.ntotal}

    # ------------------------------------------------------------------------
    # LOAD (lazy)
    # ------------------------------------------------------------------------

    def _load_retrieval(self) -> None:
        if self.retrieval is not None:
            return
        self.indexer = HybridIndexer(self.config)
        self.indexer.load()
        self.retrieval = RetrievalPipeline(self.config)
        self.retrieval.load_indexes(
            self.indexer.bm25, self.indexer.dense, self.indexer.doc_index
        )

    def _load_generator(self) -> None:
        if self.generator is None:
            self.generator = AnswerGenerator(self.config)

    def _load_attributor(self) -> None:
        if self.attributor is None:
            self.attributor = NLIAttributor(self.config)

    # ------------------------------------------------------------------------
    # RUN (Task 1: retrieve + generate, streaming to JSONL)
    # ------------------------------------------------------------------------

    def run_queries(
        self,
        queries_path: str,
        output_path: Optional[str] = None,
        retrieval_only: bool = False,
        resume: bool = True,
    ) -> List[QueryResult]:
        """Process all queries. Streams completed results to {output_path}.jsonl."""
        self._load_retrieval()
        if not retrieval_only:
            self._load_generator()

        queries = load_queries(queries_path)
        logger.info(f"Processing {len(queries)} queries (retrieval_only={retrieval_only})")

        max_retrieved = int(self.config.get("submission", {}).get("max_retrieved", 10))

        if output_path is None:
            output_path = str(self.outputs_dir /
                              f"task1_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        jsonl = _jsonl_path(output_path)

        # Skip qids already in the JSONL (resume)
        done: Set[str] = _completed_qids(jsonl) if resume else set()
        if done:
            logger.info(f"Resume mode: {len(done)} queries already in {jsonl} will be skipped.")

        self.carbon.start("inference")
        results: List[QueryResult] = []
        for q in tqdm(queries, desc="Queries"):
            qid = q["qid"]
            if qid in done:
                logger.info(f"Skipping {qid} (already in JSONL)")
                continue
            self._process_one_query(q, jsonl, max_retrieved, retrieval_only, results)

        self.carbon.stop()
        logger.info(f"Done. Results streamed to {jsonl}. "
                    f"Run `finalize --jsonl {jsonl} --output {output_path}` to build submission.")
        return results

    def _process_one_query(
        self,
        q: Dict[str, Any],
        jsonl: Path,
        max_retrieved: int,
        retrieval_only: bool,
        results: List[QueryResult],
    ) -> None:
        qid = q["qid"]
        question = q["question"]
        try:
            t0 = datetime.now()
            retrieved = self.retrieval.retrieve(question, top_k=max_retrieved)
            t_retr = (datetime.now() - t0).total_seconds()

            answer = ""
            if not retrieval_only:
                t0 = datetime.now()
                answer = self.generator.generate(question, retrieved)
                t_gen = (datetime.now() - t0).total_seconds()
            else:
                t_gen = 0.0

            result = QueryResult(
                qid=qid,
                question=question,
                retrieved=retrieved,
                answer=answer,
                metadata={
                    "timestamp": datetime.now().isoformat(),
                    "retrieval_seconds": round(t_retr, 2),
                    "generation_seconds": round(t_gen, 2),
                },
            )
            results.append(result)
            _append_jsonl(jsonl, result.to_submission_format())
            logger.info(f"  {qid}: retrieved {len(retrieved)} docs "
                        f"({t_retr:.1f}s), generated {len(answer)} chars ({t_gen:.1f}s)")
        except Exception as e:
            logger.exception(f"Failed on {qid}: {e}")
            err_result = QueryResult(
                qid=qid, question=question, retrieved=[], answer="",
                metadata={"error": str(e), "timestamp": datetime.now().isoformat()},
            )
            results.append(err_result)
            _append_jsonl(jsonl, err_result.to_submission_format())

    # ------------------------------------------------------------------------
    # RUN ONE (for shell-loop runs: one qid per Python process)
    # ------------------------------------------------------------------------

    def run_one(
        self,
        queries_path: str,
        qid: str,
        output_path: str,
        retrieval_only: bool = False,
    ) -> None:
        """Process a single qid. Meant to be called in a shell loop so each
        query runs in a fresh Python process (memory fully reclaimed between)."""
        self._load_retrieval()
        if not retrieval_only:
            self._load_generator()

        queries = load_queries(queries_path)
        target = next((q for q in queries if q["qid"] == qid), None)
        if target is None:
            logger.error(f"qid {qid!r} not found in {queries_path}")
            sys.exit(2)

        jsonl = _jsonl_path(output_path)
        done = _completed_qids(jsonl)
        if qid in done:
            logger.info(f"{qid} already done in {jsonl}; skipping.")
            return

        max_retrieved = int(self.config.get("submission", {}).get("max_retrieved", 10))
        results: List[QueryResult] = []
        self._process_one_query(target, jsonl, max_retrieved, retrieval_only, results)

    # ------------------------------------------------------------------------
    # FINALIZE (JSONL -> submission JSON)
    # ------------------------------------------------------------------------

    def finalize(self, jsonl_path: str, output_path: str,
                 queries_path: Optional[str] = None) -> Dict[str, Any]:
        """Merge JSONL stream into a proper submission JSON."""
        jsonl = Path(jsonl_path)
        records = _read_jsonl(jsonl)
        if not records:
            raise FileNotFoundError(f"No records found in {jsonl}")

        # Dedupe by qid, keep last occurrence (re-runs override older attempts)
        by_qid: Dict[str, Dict[str, Any]] = {}
        for r in records:
            qid = r.get("qid")
            if qid:
                by_qid[qid] = r

        # Preserve original queries order if we have it
        if queries_path:
            queries = load_queries(queries_path)
            ordered = []
            for q in queries:
                rec = by_qid.get(q["qid"])
                if rec is not None:
                    ordered.append(rec)
                else:
                    # Placeholder for missing qid so eval sees every question
                    ordered.append({
                        "qid": q["qid"],
                        "question": q["question"],
                        "retrieved": [],
                        "answer": "",
                        "metadata": {"missing": True},
                    })
        else:
            ordered = list(by_qid.values())

        submission = {
            "run_id": self._run_id(),
            "parameters": self._run_parameters(),
            "results": ordered,
        }
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(submission, f, ensure_ascii=False, indent=2)
        logger.info(f"Finalized submission: {len(ordered)} queries → {output_path}")
        return {"status": "ok", "n_queries": len(ordered), "output": output_path}

    # ------------------------------------------------------------------------
    # TASK 2 (source attribution)
    # ------------------------------------------------------------------------

    def run_task2(
        self,
        task1_results_path: str,
        output_path: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        self._load_retrieval()
        self._load_attributor()

        with open(task1_results_path, "r", encoding="utf-8") as f:
            task1_data = json.load(f)
        task1_results = task1_data.get("results", [])
        logger.info(f"Task 2: attributing {len(task1_results)} responses")

        from utils import RetrievedDocument

        self.carbon.start("task2")
        out: List[Dict[str, Any]] = []
        for r in tqdm(task1_results, desc="Attributing"):
            qid = r["qid"]
            question = r.get("question", "")
            answer = r.get("answer", "")
            retrieved_meta = r.get("retrieved", [])

            try:
                docs: List[RetrievedDocument] = []
                for entry in retrieved_meta:
                    indexed = self.indexer.doc_index.get_by_name_page(
                        entry["doc_name"], entry["page"]
                    )
                    if indexed is None:
                        continue
                    docs.append(RetrievedDocument(
                        document=indexed,
                        score=float(entry.get("score", 0.0)) if isinstance(entry.get("score"), (int, float)) else 0.0,
                        rank=int(entry.get("rank", 0)),
                    ))

                attributed = self.attributor.attribute(answer, docs)
                out.append({
                    "qid": qid,
                    "question": question,
                    "original_answer": answer,
                    "annotated_answer": attributed.annotated_response,
                    "metadata": attributed.metadata,
                })
            except Exception as e:
                logger.exception(f"Task 2 failed on {qid}: {e}")
                out.append({
                    "qid": qid,
                    "question": question,
                    "original_answer": answer,
                    "annotated_answer": answer,
                    "metadata": {"error": str(e)},
                })

        carbon_stats = self.carbon.stop()
        if output_path:
            params = self._run_parameters()
            params["carbon"] = carbon_stats
            submission = {
                "run_id": self._run_id() + "_task2",
                "task": "task2_attribution",
                "parameters": params,
                "results": out,
            }
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(submission, f, ensure_ascii=False, indent=2)
            logger.info(f"Task 2 submission saved → {output_path}")
        return out

    # ------------------------------------------------------------------------
    # Run-id and parameters
    # ------------------------------------------------------------------------

    def _run_id(self) -> str:
        proj = self.config.get("project", {})
        template = proj.get("run_id", "CRIL-PlotWeaver_{retriever}_{model}")
        method = self.config.get("retrieval", {}).get("fusion", {}).get("method", "score")
        retriever = f"hybrid_{method}"
        model = self.config.get("generation", {}).get("model", "unknown")
        model = model.split("/")[-1].replace("-", "_")
        return template.format(retriever=retriever, model=model)

    def _run_parameters(self) -> Dict[str, Any]:
        cfg = self.config
        rer = cfg.get("reranking", {})
        return {
            "retriever": {
                "sparse": cfg.get("retrieval", {}).get("sparse", {}).get("engine", "bm25s"),
                "dense": cfg.get("retrieval", {}).get("dense", {}).get("model"),
                "fusion": cfg.get("retrieval", {}).get("fusion", {}).get("method", "score"),
                "weights": cfg.get("retrieval", {}).get("fusion", {}).get("weights"),
            },
            "reranking": {
                "enabled": rer.get("enabled", False),
                "model": rer.get("stage1", {}).get("model") if rer.get("enabled") else None,
            },
            "generation": {
                "model": cfg.get("generation", {}).get("model"),
                "max_new_tokens": cfg.get("generation", {}).get("inference", {}).get("max_new_tokens"),
                "temperature": cfg.get("generation", {}).get("inference", {}).get("temperature"),
            },
            "task2": {
                "method": "nli",
                "nli_model": cfg.get("task2", {}).get("nli_model"),
                "nli_entail_threshold": cfg.get("task2", {}).get("nli_entail_threshold"),
                "nli_weak_threshold": cfg.get("task2", {}).get("nli_weak_threshold"),
            },
            "submission": {
                "max_retrieved": cfg.get("submission", {}).get("max_retrieved", 10),
            },
            "device": get_device_info(),
        }


# ============================================================================
# CLI
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="EvalLLM 2026 RAG Challenge — Mac pipeline (v4.2)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", default="configs/config.yaml")

    sub = p.add_subparsers(dest="command", help="Subcommand")

    sub.add_parser("info", help="Show system info")

    p_idx = sub.add_parser("index", help="Build BM25 + dense indexes")
    p_idx.add_argument("--corpus-dir", default="data/corpus")
    p_idx.add_argument("--force", action="store_true")

    sub.add_parser("rebuild", help="Rebuild FAISS from saved embeddings.npy")

    p_ret = sub.add_parser("retrieve", help="Retrieval-only smoke test")
    p_ret.add_argument("--queries", required=True)
    p_ret.add_argument("--output")

    p_run = sub.add_parser("run", help="Task 1: retrieve + generate (streams to JSONL)")
    p_run.add_argument("--queries", required=True)
    p_run.add_argument("--output", help="Final submission path (JSONL sibling is auto-named)")
    p_run.add_argument("--retrieval-only", action="store_true")
    p_run.add_argument("--no-resume", action="store_true",
                       help="Ignore existing JSONL and start from scratch")

    p_one = sub.add_parser("run_one", help="Process ONE qid (for shell-loop runs)")
    p_one.add_argument("--queries", required=True)
    p_one.add_argument("--qid", required=True)
    p_one.add_argument("--output", required=True,
                       help="Final submission path (JSONL sibling is auto-named)")
    p_one.add_argument("--retrieval-only", action="store_true")

    p_fin = sub.add_parser("finalize", help="Merge Task 1 JSONL into submission JSON")
    p_fin.add_argument("--jsonl", required=True, help="Path to the Task 1 .jsonl file")
    p_fin.add_argument("--output", required=True, help="Path for final submission JSON")
    p_fin.add_argument("--queries", help="Optional: original queries file to preserve order")

    p_t2 = sub.add_parser("task2", help="Run Task 2 source attribution")
    p_t2.add_argument("--input", required=True)
    p_t2.add_argument("--output")

    p_q = sub.add_parser("query", help="Test a single query interactively")
    p_q.add_argument("--question", required=True)
    p_q.add_argument("--top-k", type=int, default=10)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 1

    setup_logging()

    if args.command == "info":
        info = get_device_info()
        print("\n=== System info ===")
        for k, v in info.items():
            print(f"  {k}: {v}")
        return 0

    pipe = EvalLLMPipeline(args.config)

    if args.command == "index":
        stats = pipe.index_corpus(args.corpus_dir, force=args.force)
        print(json.dumps(stats, indent=2, default=str))
        return 0

    if args.command == "rebuild":
        stats = pipe.rebuild_faiss()
        print(json.dumps(stats, indent=2))
        return 0

    if args.command == "retrieve":
        out = args.output or f"data/outputs/retrieval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        pipe.run_queries(args.queries, output_path=None, retrieval_only=True)
        # retrieve uses the non-streaming save_submission path — build the file here
        from utils import save_submission
        queries = load_queries(args.queries)
        max_ret = int(pipe.config.get("submission", {}).get("max_retrieved", 10))
        pipe._load_retrieval()
        results = []
        for q in tqdm(queries, desc="Retrieval"):
            retrieved = pipe.retrieval.retrieve(q["question"], top_k=max_ret)
            results.append(QueryResult(qid=q["qid"], question=q["question"],
                                       retrieved=retrieved, answer=""))
        save_submission(results, out, pipe._run_id(), pipe._run_parameters())
        print(f"\n✅ Retrieval done → {out}")
        return 0

    if args.command == "run":
        out = args.output or f"data/outputs/task1_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        pipe.run_queries(args.queries, output_path=out,
                         retrieval_only=args.retrieval_only,
                         resume=not args.no_resume)
        print(f"\n✅ Run complete. Now finalize:")
        print(f"   python src/pipeline.py finalize --jsonl {_jsonl_path(out)} "
              f"--output {out} --queries {args.queries}")
        return 0

    if args.command == "run_one":
        pipe.run_one(args.queries, args.qid, args.output,
                     retrieval_only=args.retrieval_only)
        print(f"\n✅ {args.qid} done. Appended to {_jsonl_path(args.output)}")
        return 0

    if args.command == "finalize":
        stats = pipe.finalize(args.jsonl, args.output, queries_path=args.queries)
        print(json.dumps(stats, indent=2))
        return 0

    if args.command == "task2":
        out = args.output or f"data/outputs/task2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        pipe.run_task2(args.input, output_path=out)
        print(f"\n✅ Task 2 done → {out}")
        return 0

    if args.command == "query":
        pipe._load_retrieval()
        pipe._load_generator()
        retrieved = pipe.retrieval.retrieve(args.question, top_k=args.top_k)
        answer = pipe.generator.generate(args.question, retrieved)
        print("\n=== Retrieved ===")
        for r in retrieved:
            print(f"  [{r.rank:2}] {r.document.doc_name[:55]} p{r.document.page}  score={r.score:.4f}")
        print("\n=== Answer ===")
        print(answer)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
