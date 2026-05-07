# Changelog

All notable changes to this submission's pipeline will be documented in this file.

## [1.0.0] — 2026-05-07 — Test-phase submission

This is the version of the code that produced our EvalLLM 2026 test-phase submission.

### Added
- Full Task 1 RAG pipeline (BM25 + BGE-M3 hybrid retrieval, Mistral-7B generation).
- Task 2 sentence-level attribution with mDeBERTa-XNLI.
- OOM-resilient Task 1 driver (`scripts/run_task1_long.py`) with streaming JSONL and resume.
- Task 2 phase driver (`scripts/run_task2_phase.py`) with filename aliases and short-fragment continuity.
- Carbon footprint reporting (`scripts/carbon_report.py`).
- Comprehensive `README.md` and `docs/REPRODUCIBILITY.md`.

### Test-phase results
- Task 1: 595 / 595 queries answered (100 %).
- Task 2: two runs submitted (strict NLI; NLI + short-fragment continuity).
- Total energy: 696 Wh (0.696 kWh).
- Total CO₂eq: 35.69 g (France grid, Green Algorithms v3.0).
- Hardware: single Apple MacBook Pro M5, 32 GB unified memory.

### Known issues
- 1 query (Q311) initially failed with MPS OOM due to large retrieved-context size, but was successfully retried.
- ~14 % of organizer-provided Task 2 input sentences were spaCy segmentation artefacts (1-3 word fragments). Handled via the `--propagate-short` flag in run2.

---

## [0.4.5] — Pre-test-phase

Internal development versions tracked separately. Notable milestones:

### v4.5 (2026-05-06)
- Forced BGE-M3 to CPU on macOS to avoid MPS unified-memory contention with Mistral.
- Added `dense.device` config override.

### v4.4 (2026-05-05)
- Switched fusion method from RRF to score-based with min-max normalization (0.7/0.3 weights).
- Calibrated NLI thresholds (0.70 / 0.50).
- Added French-regex no-source detection.

### v4.0 (2026-04-19)
- Disabled English cross-encoder reranker (was hurting French recall).
- Replaced standard RRF with weighted RRF (initial fix; later replaced by score-based fusion).
- Removed ~4 000 lines of unused code (dispatcher, self-correction, fast_inference, legacy attributor).

### v3.0 (2026-04-15)
- Initial NLI-based Task 2 attribution.
- Multi-stage reranking architecture.

### v2.0 (2026-04-10)
- First end-to-end working pipeline.

### v1.0 (2026-04-01)
- Initial scaffold and corpus indexing.
