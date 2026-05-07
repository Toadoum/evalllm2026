# Reproducibility — CRIL submission to EvalLLM 2026

This document is a complete record of the configuration, runtime measurements, and empirical decisions behind our test-phase submission. It is intended to make every number in the paper independently verifiable from this repository plus the (private) challenge data.

---

## 1. Hardware and environment

### 1.1 Machine

| Spec | Value |
|---|---|
| Model | Apple MacBook Pro |
| SoC | Apple M5, 10-core CPU + 10-core GPU |
| Memory | 32 GB unified |
| OS | macOS 15.x |
| Power | AC throughout the run; battery used only for transit |

### 1.2 Software

| Component | Version |
|---|---|
| Python | 3.11 |
| PyTorch | 2.4+ with MPS backend |
| `sentence-transformers` | 3.x (post-`max_length`-removal API) |
| `transformers` | latest stable as of May 2026 |
| `bm25s` | 0.2+ with `Stemmer` for French |
| `faiss-cpu` | 1.x (no GPU build needed; FAISS IndexFlatIP is exact and fast on CPU at this scale) |
| `pymupdf` | 1.24+ |

Pinned dependencies are in `requirements.txt`. Re-pinning to the exact versions used in the test phase is recorded in `requirements-locked.txt` (run `pip freeze > requirements-locked.txt` to regenerate).

### 1.3 Environment variables

These are set permanently in `~/.zshrc` for the duration of the test phase:

```bash
export HF_HUB_OFFLINE=1            # forbid network calls to huggingface.co after the first download
export TRANSFORMERS_OFFLINE=1
export PYTORCH_ENABLE_MPS_FALLBACK=1   # CPU fallback for MPS-incompatible ops
```

`HF_HUB_OFFLINE=1` is the single most important variable for the long Task 1 run. Without it, `transformers` makes a network call during model load that, when blocked or slow, manifests as a Python process in uninterruptible-sleep state and gets confused for an MPS hang.

---

## 2. Models

| Role | Model | Size | License | Source |
|---|---|---|---|---|
| Sparse retrieval | `bm25s` (French stemmer) | n/a | MIT | [bm25s](https://github.com/xhluca/bm25s) |
| Dense embeddings | `BAAI/bge-m3` | 568 M | MIT | HuggingFace |
| Generator | `mistralai/Mistral-7B-Instruct-v0.3` | 7 B | Apache 2.0 | HuggingFace |
| Entailment (Task 2) | `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` | 278 M | MIT | HuggingFace |

All four models are open-weights. The full pipeline runs without any commercial API. **No fine-tuning was performed.** All models are used zero-shot.

Disk footprint after first load: ~22 GB across HuggingFace cache.

---

## 3. Hyperparameters (the test-phase configuration)

These match `configs/config.yaml` exactly.

### 3.1 Document processing

```yaml
processing:
  pdf_parser: pymupdf
  chunking:
    strategy: page              # one chunk = one physical page (mandated by eval format)
  metadata:
    extract_titles: true
    extract_dates:  true
    extract_entities: true
  min_page_chars: 30            # drop near-empty cover/blank/image-only pages
```

After this filter the corpus contained **10 366 pages** across **373 PDFs** (the un-filtered count is slightly higher).

### 3.2 Retrieval

```yaml
retrieval:
  sparse:
    engine: bm25s
    k1: 1.5
    b:  0.75
    top_k: 100
  dense:
    model: BAAI/bge-m3
    device: cpu                 # see §6 for the rationale on macOS
    batch_size: 32
    max_length: 512
    normalize:  true
    top_k: 100
  fusion:
    method: score               # min-max normalized score-based; see §5.2
    weights: { sparse: 0.7, dense: 0.3 }
    top_k: 10
reranking:
  enabled: false                # cross-encoder hurt French recall; see §5.1
```

### 3.3 Generation (Task 1)

```yaml
generation:
  model: mistralai/Mistral-7B-Instruct-v0.3
  device: mps
  dtype:  fp16
  inference:
    max_new_tokens: 768
    temperature:    0.3
    top_p:          0.9
    do_sample:      true
    repetition_penalty: 1.1
  context_max_chars: 10000      # truncate retrieved chunk text fed into prompt
```

The prompt template (cite-as-you-go, French) is in `src/generator.py`. It instructs Mistral to append `[doc.pdf]` markers after each factual sentence and `[0]` for sentences not supported by retrieved documents.

### 3.4 Task 2 (NLI attribution)

```yaml
task2:
  method: nli
  nli_model: MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
  nli_entail_threshold: 0.70    # ≥ this entailment prob → attribute
  nli_weak_threshold:   0.50    # in [0.50, 0.70) → still attribute (low-confidence)
                                  # below 0.50 → mark [0]
  nli_max_premise_chars: 1500
  nli_batch_size: 16
```

Threshold calibration was done on the 5 format-reference queries (the only labeled data we had pre-test-phase). The 0.70 / 0.50 split is conservative — a more permissive 0.55 / 0.35 was tried but produced too many false-positive attributions on paraphrased claims.

---

## 4. Procedure to reproduce the submission

The exact procedure below produced `CRIL_submission.zip`.

### 4.1 Build the index (once, ~12 min)

```bash
python src/pipeline.py index --corpus-dir data/corpus
```

Indexing wall-clock: **701 s (11 min 41 s)** including PDF parse + BM25 build + BGE-M3 embedding + FAISS index construction. The PDF parse cache is saved at `data/cache/pdf_parse/<filename>__<md5>.pkl` so subsequent re-indexes only re-run the embedding step.

### 4.2 Run Task 1 (16 h 18 min)

```bash
nohup python scripts/run_task1_long.py \
    --queries data/20260430_task1_test_query.json \
    --output  data/outputs/CRIL_tache1_run1.json \
    --restart-every 0 \
    > logs/task1_run1.log 2>&1 &
echo $! > logs/task1_run1.pid
caffeinate -dimsu -w $(cat logs/task1_run1.pid) &
```

The `--restart-every 0` flag disables periodic auto-reload of Mistral. We initially tried `--restart-every 50` to defragment MPS memory, but found it could wedge for 60+ minutes when MPS unified memory was already fragmented. Disabling it and relying on the OOM-retry logic + manual restarts (when needed) is more reliable on a 32 GB Mac.

#### Recovery from failures

The runner appends one JSONL record per query the moment it completes. On a kill or crash, simply re-launch the same command — the runner reads the JSONL, builds a set of completed `qid`s (excluding any with `metadata.error`), and resumes with only the pending and previously-failed queries.

During the actual test phase, we restarted Task 1 **3 times** for unrelated reasons (memory pressure from background apps, lid-close sleep cycle, network env var lost on shell restart). All restarts cleanly resumed.

#### Final Task 1 statistics

| | |
|---|---|
| Queries answered | 595 / 595 (100 %) |
| Errors after retries | 0 |
| Median answer length | 843 chars |
| Mean answer length | 928 chars |
| Median per-query gen time | 67 s |
| Mean per-query gen time | 97 s |
| Sum of gen times | 16.17 h |
| Sum of retrieval times | 8.25 min |
| Q39, Q282, Q311 | All retried successfully after initial OOM |

### 4.3 Finalize Task 1 submission JSON

```bash
python src/pipeline.py finalize \
    --jsonl   data/outputs/CRIL_tache1_run1.jsonl \
    --output  data/outputs/CRIL_tache1_run1.json \
    --queries data/20260430_task1_test_query.json

python -c "
import json
p = 'data/outputs/CRIL_tache1_run1.json'
d = json.load(open(p))
d['run_id'] = 'CRIL_tache1_run1'
json.dump(d, open(p, 'w'), ensure_ascii=False, indent=2)
"
```

This produces the canonical Task 1 submission file with `run_id = "CRIL_tache1_run1"`, all 595 results, and `metadata.uid` preserved for every query (organizer requirement).

### 4.4 Run Task 2 — both runs (~6 min total)

```bash
# run1: strict NLI
python scripts/run_task2_phase.py \
    --input-dir  data/task2_inputs \
    --output-dir data/outputs/task2 \
    --team-name  CRIL \
    --run-suffix run1 \
    --no-propagate-short

# run2: NLI + short-fragment continuity
python scripts/run_task2_phase.py \
    --input-dir  data/task2_inputs \
    --output-dir data/outputs/task2 \
    --team-name  CRIL \
    --run-suffix run2
```

Final Task 2 statistics:

| Run | Strategy | Attributed | `[0]` | Notes |
|---|---|---|---|---|
| run1 | NLI strict, threshold 0.70/0.50 | 1 687 / 4 081 (41 %) | 2 394 (59 %) | Conservative; high precision expected |
| run2 | run1 + short fragments inherit prev source | 2 360 / 4 081 (58 %) | 1 721 (42 %) | 673 fragments propagated; 50 alias-fixed |

The `r20-7111.pdf` ↔ `2021_rapport_senat_r20-7111.pdf` filename alias (in `FILENAME_ALIASES` in `scripts/run_task2_phase.py`) recovered 50 chunk lookups across all 10 input files. Without this alias, those sentences would be artificially forced to `[0]`.

### 4.5 Generate carbon report

```bash
python scripts/carbon_report.py \
    --task1 data/outputs/CRIL_tache1_run1.json \
    --task2 data/outputs/task2/CRIL_tache2_run1_3a5cdb3d.json \
    --indexing-seconds 701 \
    > data/outputs/carbon_final.txt
```

Then plug the printed `Runtime hours` into [calculator.green-algorithms.org](http://calculator.green-algorithms.org/) (twice — once for indexing, once for inference). Form fields for both runs:

| Field | Value |
|---|---|
| Type of cores | CPU, 1 core |
| Model | Other → custom TDP |
| TDP per core | 30 W |
| Memory available | 32 GB |
| Platform used | Personal computer |
| Country | France |
| PUE | 1.0 (default for personal computer) |

Only the **runtime** field changes between the two calculations:
- Indexing: 0 h 11 min 41 s
- Inference (Task 1 + Task 2): 16 h 24 min

The Green Algorithms calculator computes a higher effective power draw than `30 W × runtime` because it adds memory overhead (returning **41.92 W** for our config).

#### Final carbon numbers

| Phase | Runtime | Energy | gCO₂eq |
|---|---|---|---|
| Indexing | 11.7 min | 8.16 Wh | 0.42 |
| Inference (T1+T2) | 16 h 24 min | 687.90 Wh | 35.28 |
| **Total** | **16 h 35 min** | **696.06 Wh** | **35.69** |
| Per Task 1 query | 99 s | 1.16 Wh | 0.059 |

Comparison: a single Google search emits ~0.2 gCO₂eq. The full submission (595 RAG queries with a 7B LLM, plus indexing, plus 4 081 NLI attributions) emits about as much CO₂ as 180 Google searches, or 150 m driven in a passenger car.

### 4.6 Package and submit

```bash
cd data/outputs
zip -r CRIL_submission.zip \
    CRIL_tache1_run1.json \
    task2/ \
    carbon_task1.txt \
    carbon_final.txt
```

Final zip size: 766 KB. Contents:
- `CRIL_tache1_run1.json` — Task 1, 595 results
- `task2/CRIL_tache2_run1_*.json` × 10 — strict NLI
- `task2/CRIL_tache2_run2_*.json` × 10 — NLI + propagation
- `carbon_task1.txt`, `carbon_final.txt` — carbon reports

---

## 5. Empirical findings (the real ablations behind our defaults)

These are the experiments that drove the design choices in `config.yaml`. Each bullet is a real failure mode we observed on the format-reference query set, with the fix that we shipped.

### 5.1 Cross-encoder rerank hurt French recall

We tested `cross-encoder/ms-marco-MiniLM-L-12-v2` (the standard MS-MARCO English reranker) on the 5 format-reference queries.

| Configuration | Recall@10 |
|---|---|
| BM25 only | 50 % (4 / 8 gold pages) |
| BGE-M3 only | 25 % (2 / 8) |
| BM25 + BGE-M3 + RRF | 37.5 % (3 / 8) |
| BM25 + BGE-M3 + RRF + cross-encoder rerank | **0 % (0 / 8)** |

The English reranker actively degraded results. Concrete example: the Q4 OSINT query had its gold page at BM25 rank 1; after rerank it dropped past rank 13 with confidence near zero. Symptom: the model assigns near-uniform low scores to all candidates, allowing tiebreak noise to dominate.

We tested `antoinelouis/crossencoder-camembert-large-mmarcoFR` (a French-aware reranker) too, but it also degraded recall on this corpus, presumably because mmarcoFR was trained on news/web text rather than the rare proper-noun-heavy defense vocabulary. We disabled rerank entirely (`reranking.enabled: false`).

### 5.2 Score-based fusion beats RRF on rare-noun queries

Standard reciprocal rank fusion `1/(k + rank)` mathematically favors pages found by *both* retrievers. For multi-aspect queries where each aspect appears strongly in only *one* retriever, this is the wrong inductive bias.

Concrete example: the Q2 TEKEVER query had its gold page at BM25 rank 6; BGE-M3 missed it from its top-100 entirely. Standard RRF gave it `1/(60+6) ≈ 0.0152`. Pages found at rank 30 by *both* retrievers got `2 × 1/90 ≈ 0.0222` — and won.

Switching to score-based fusion with min-max per-query normalization fixed this:

```python
score(d) = w_sparse · norm(bm25_score(d)) + w_dense · norm(cosine(query, embed(d)))
```

with `w_sparse=0.7`, `w_dense=0.3`. Strong lexical hits survive even when the dense retriever whiffs. The 0.7 / 0.3 split was chosen because the corpus is full of rare proper nouns (TEKEVER, Beehive, Switchblade, Altius, MQ-9) where lexical match is the right signal.

### 5.3 Spurious BGE-M3 normalization mismatch

Early test runs got near-zero dense recall. Root cause: an old `dense_meta.json` from a partial run claimed `normalize=False` while our config asked for `normalize=True`. The mismatch was silent — embeddings were dot-producted against unit vectors with the wrong scale. Fix: defensive load with explicit warning if metadata mismatches config.

### 5.4 macOS unified memory cannot hold both Mistral and BGE-M3 on MPS

Mistral-7B fp16 occupies ~14 GB on MPS. BGE-M3 occupies ~2 GB. With Python + indexes + macOS background processes, the working set is ~20 GB. On a 32 GB Mac the OS reports ~25–30 GB available — but contiguity and fragmentation matter more than the headline number. Across a 16-hour run, MPS gradually fragments, and **8–10 hours in, even a 1.3 GB attention buffer can fail to allocate** because there's no contiguous block.

Fixes applied:
1. **`device: cpu` for BGE-M3**, costing ~150 ms per query but eliminating MPS contention.
2. **Aggressive `gc.collect()` + `torch.mps.empty_cache()` + `torch.mps.synchronize()` between every query.**
3. **Per-query OOM retry** in `run_task1_long.py` (catch the `out of memory` RuntimeError, sleep 3 s, retry up to 2 times).
4. **`HF_HUB_OFFLINE=1`** to prevent network calls during model load (these can hang the process for 10+ minutes).

We also tried a "periodic full reload" strategy (reload Mistral every 50 queries to defragment MPS). On a clean Mac it works; on a memory-pressured Mac the reload itself wedges, so we shipped with `--restart-every 0` and rely on the simpler OOM-retry path.

### 5.5 Sentence-segmentation artifacts skew Task 2

The organizer-provided Task 2 inputs use spaCy `fr_core_news_sm` for sentence segmentation. This produces ~14 % of sentences that are not real claims:

```
"Voici"
"Sahel :"
"Indo-Pacifique :"
"Altius 600M :"
"Décollage"
```

NLI correctly marks these `[0]` (a 1-word fragment cannot be entailed by any document). But if the gold annotation attributes them to the surrounding paragraph's source, our Task 2 score takes a 14 % hit.

We submitted **two runs** to hedge this:
- **run1**: strict NLI. Defensible if gold uses NLI-style attribution.
- **run2**: NLI + short-fragment continuity (sentences <4 words inherit the previous attributed source). Defensible if gold uses paragraph-style continuity.

Per-file attribution rate analysis:

| Input file | run1 | run2 |
|---|---|---|
| 3a5cdb3d | 178/383 (46 %) | 247/383 (64 %) |
| 4f5bce37 | 224/692 (32 %) | (similar +20 pp) |
| 51ab33a6 | 102/237 (43 %) | (similar +20 pp) |
| 7e371f61 | 222/646 (34 %) | |
| 9b5c2d45 | 172/336 (51 %) | |
| a7dc5a69 | 166/331 (50 %) | |
| cd2c6375 | 101/290 (35 %) | |
| d8876437 | 165/333 (50 %) | |
| ed35401c | 196/475 (41 %) | |
| fca9936d | 161/358 (45 %) | |
| **TOTAL** | **1 687 / 4 081 (41 %)** | **2 360 / 4 081 (58 %)** |

The per-file variation reflects per-team-generator quality. Some teams' RAG generators were well-grounded (50 %+ attribution), others hallucinated heavily (32–35 %).

### 5.6 Filename normalization fixes 9.6 % of chunk lookups

Across the 10 organizer-provided Task 2 inputs, **520 chunk references** were made. Of these, **50 (9.6 %)** referenced `r20-7111.pdf`, but our index has the same document at `2021_rapport_senat_r20-7111.pdf`. Without normalization, those 50 references would silently fail and force the corresponding sentences to `[0]`.

Fix: a `FILENAME_ALIASES` dict in `scripts/run_task2_phase.py`, with reverse-mapping in the output (so we emit the organizer's filename, not ours).

---

## 6. Known limitations

1. **Single-corpus generalization unproven.** Hyperparameters (fusion weights 0.7/0.3, NLI thresholds 0.70/0.50) were tuned on this specific French defense-domain corpus. Different domains may need different ratios.

2. **No fine-tuning.** All models are zero-shot. A small amount of domain-specific fine-tuning of Mistral-7B (e.g., LoRA on similar military aerospace corpora) would likely improve grounded-answer quality, at the cost of frugality.

3. **Mistral-7B citation format inconsistency.** Across the 593 generated answers, 75.7 % used clean `[doc.pdf]` markers, 14.8 % used `[doc.pdf | page N]` (slightly verbose), 9.4 % had no inline citations. Task 2 is robust to this (NLI runs independently of inline markers), but a Task 1 LLM-as-judge that parses citations strictly would penalize us.

4. **MPS-specific operational cost.** The careful resource management documented in §5.4 is macOS-specific. On CUDA the same pipeline would run faster (fp16 7B at ~50 tok/s vs ~10 on MPS) and need less defensive coding.

5. **No retrieval evaluation against full gold.** We only had 5 format-reference queries with gold annotations; the 595 official test queries are blind until results are released. Our retrieval recall@10 on those 5 was 50 % (BM25-only) or 37.5 % (hybrid). Whether this generalizes to the 595 is unknown until the evaluation phase.

6. **Task 2 segmentation strategy.** We submitted both strict (run1) and continuity (run2) but cannot pre-evaluate which the gold prefers. If the gold uses pure NLI conventions, run1 wins; if it uses paragraph continuity, run2 wins.

---

## 7. Threats to validity

* **Carbon measurement**: the Green Algorithms calculator estimates power draw (41.92 W) from CPU/GPU TDP plus memory overhead. Actual MacBook Pro M5 power draw under sustained MPS load is likely between 25–55 W. Using 41.92 W is consistent with the Green Algorithms methodology but is not a direct measurement (we did not have an external watt-meter).
* **Indexing time** (701 s) excludes the one-time download of the BGE-M3 model from HuggingFace (~5 min on a fast link). Carbon for that download is also excluded.
* **Restart overhead excluded**: the reported energy is the sum of successful per-query generation times. Time spent in failed/wedged runs, model reloads, and debugging is not in the carbon number — by design (we report the cost of *producing the answers*, not the cost of our debugging journey).

---

## 8. Code and data availability

| Artifact | Location |
|---|---|
| Source code | This GitHub repository (Apache 2.0) |
| Task 1 submission | `results/task1/CRIL_tache1_run1.json` |
| Task 2 submission | `results/task2/run1/`, `results/task2/run2/` |
| Carbon reports | `results/carbon_*.txt`, `results/green_algorithms/*.csv` |
| Configs (frozen) | `configs/config.yaml` |
| Logs (run-level) | `results/logs/` (sanitized — query content removed) |
| **Challenge corpus** | **NOT in this repository.** Distributed privately by the EvalLLM 2026 organizers to registered participants. See [evalllm2026.sciencesconf.org](https://evalllm2026.sciencesconf.org/). |
| **Test queries** | **NOT in this repository.** Same provenance. |

All four ML models used (BGE-M3, Mistral-7B-Instruct-v0.3, mDeBERTa-XNLI, plus the bm25s tokenizer) are downloaded automatically from HuggingFace Hub on first run and cached locally.

---

## 9. Contact

Sakayo Toadoum Sari — `sakayo.toadoumsari@univ-artois.fr`
CRIL-CNRS (UMR 8188), Université d'Artois, France.
