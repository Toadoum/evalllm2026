# Paper outline — EvalLLM 2026 workshop submission

**Working title:** *Frugal, Open-Source RAG for French Defense-Domain QA on a Single Laptop*
**Target venue:** EvalLLM 2026 workshop, Toulouse, June 29 2026
**Submission deadline:** June 12 2026
**Length:** likely 8–10 pages + references (check official call for papers)

---

## Pitch (one paragraph for the abstract)

We describe a fully open-source RAG pipeline submitted to EvalLLM 2026 by team CRIL.
The system runs end-to-end on a single Apple Silicon MacBook Pro (M5, 32 GB) without any cluster, API, or fine-tuning, processes the 595-query test set in 16.6 hours, and emits **35.69 g CO₂eq** (Green Algorithms v3.0, France grid).
We document three empirical findings that shaped the pipeline: (i) a widely-used English cross-encoder reranker (`MiniLM-L-12-v2`) actively *hurt* recall on French defense text, (ii) reciprocal rank fusion under-weights pages found by only one retriever — a critical failure mode for queries about rare proper nouns, fixed by score-based fusion with min-max normalization, and (iii) ~14 % of organizer-provided sentences in Task 2 are spaCy segmentation artefacts that NLI-based attribution correctly marks `[0]`, motivating a continuity-aware second submission.
All code, configurations, prompts, and submission outputs are released under Apache 2.0.

---

## Section structure

### 1. Introduction (~1 page)

- The challenge: 595 French RAG queries over ~10k pages of defense-domain PDFs.
- Two sub-tasks: open-ended generation (Task 1) and sentence-level source attribution (Task 2).
- Open-source bonus, frugality bonus.
- Our approach: deliberate, defensible single-machine design.
- Contributions:
  - A reproducible RAG pipeline that runs in under 17 hours on a 32 GB laptop.
  - Three empirical findings (cross-encoder failure, RRF degeneracy, segmentation artefacts).
  - Carbon-footprint methodology aligned with Green Algorithms v3.0.

### 2. Related work (~0.5–1 page)

- Multilingual RAG for French (CamemBERT, BGE-M3, Mistral-7B family).
- BM25 + dense hybrid retrieval (RRF, score fusion, learned-to-rank).
- NLI-based attribution (TRUE, FActScore, related work cited by EvalLLM 2026 organizers).
- Frugal NLP: low-resource benchmarks, edge inference.

### 3. Pipeline architecture (~1.5 pages)

- Section diagram (reuse the ASCII art from `README.md`).
- Per-component description: processor → indexer → retriever → generator → attribution.
- Configuration (single YAML, frozen at submission time).
- Software stack and licensing (table).
- Hardware (one paragraph).

### 4. Empirical findings (~2 pages — the heart of the paper)

This is where the value of our submission lives. Each subsection is a real failure mode we hit and the fix that shipped.

- **§4.1 Cross-encoder rerankers can hurt French recall** (data: 5 format-reference queries, recall@10 dropped from 50 % to 0 % with `MiniLM-L-12-v2`).
- **§4.2 RRF degeneracy on rare-noun queries** (data: Q2 TEKEVER example with concrete RRF arithmetic).
- **§4.3 Sentence-segmentation artefacts in the Task 2 inputs** (data: 14 % of sentences are <4 words; 41 % strict-NLI vs 58 % NLI+continuity attribution rates).
- **§4.4 macOS unified-memory fragmentation in long-running RAG** (data: OOM after Q282 / Q311 / Q39, recovery via streaming JSONL + per-query OOM retry).

### 5. Carbon footprint and frugality (~1 page)

- Methodology (Green Algorithms v3.0, France grid).
- Numbers table (reuse from `REPRODUCIBILITY.md` §4.5).
- Comparison: per-query cost in Wh and gCO₂eq vs known baselines (a Google search ≈ 0.2 g; a single GPT-4 call ≈ 4–10 g; our per-query cost ≈ 0.06 g).
- Threats to validity (TDP estimation, Green Algorithms power model, debugging time excluded).

### 6. Results and discussion (~1.5 pages)

- Task 1 self-statistics (100 % completion, citation-format breakdown across 593 answers).
- Task 2 self-statistics (per-organizer-team attribution rates; run1 vs run2).
- Discussion of hyperparameters: why 0.7/0.3 fusion weights, why 0.70/0.50 NLI thresholds.
- What we don't know: blind test scores until the evaluation phase. Speculative position: mid-pack on raw quality, lifted by frugality and reproducibility credentials.

### 7. Limitations and future work (~0.5 page)

Pull from `REPRODUCIBILITY.md` §6:
- Single-domain hyperparameter tuning.
- No fine-tuning explored.
- Mistral-7B vs French-specialized alternatives (Lucie-7B-Instruct, Qwen2.5-7B-Instruct, Mixtral-8x7B). Frame as "deliberate trade-off given the 3-day test phase risk profile, leave systematic comparison to future work."
- MPS-specific operational cost.

### 8. Conclusion (~0.25 page)

- One-machine, open-source RAG is competitive, especially when the evaluation rewards frugality.
- The empirical findings (cross-encoder failure on French, RRF degeneracy, segmentation artefacts) generalize beyond this challenge.
- Link to repository.

### Appendix (optional, depends on length budget)

- A. Full prompt templates (cite-as-you-go, NLI-format).
- B. Hyperparameter sweeps that did NOT make it into the final config (e.g., we tried `entail ∈ {0.55, 0.60, 0.65, 0.70}` and `weak ∈ {0.35, 0.40, 0.45, 0.50}`).
- C. Complete Green Algorithms calculator inputs and outputs.

---

## Numbers to include (lifted from `REPRODUCIBILITY.md`)

| Where in paper | Number |
|---|---|
| Abstract / §1 | 595 / 595 (100 %) Task 1 completion |
| §3 / §5 | Total wall-clock 16.6 h, indexing 701 s, inference 16 h 18 m |
| §5 carbon table | Total 696 Wh, 35.69 gCO₂eq, 0.059 gCO₂eq/query, 1.16 Wh/query |
| §4.1 | Recall@10 0 % (with rerank) vs 50 % (BM25-only), 5 format-reference queries |
| §4.2 | Q2 TEKEVER: BM25 rank 6, dense miss, RRF score 0.0152 vs 0.0222 |
| §4.3 | 14 % short fragments, run1 41 % vs run2 58 % attribution rate |
| §4.4 | OOM rate before fixes ≈ 5–15 %, after fixes 0 (with retries) |

---

## TODO before June 12

- [ ] Finalize repository on GitHub (this needs to be public before submission)
- [ ] Pin `requirements.txt` versions exactly to test-phase versions
- [ ] Write the paper draft (above outline)
- [ ] Get internal feedback from supervisors
- [ ] Submit at https://evalllm2026.sciencesconf.org/user/submit
- [ ] Prepare the workshop-day talk for June 29
