# EvalLLM 2026 RAG Challenge — CRIL submission

**Team:** CRIL · CRIL-CNRS (UMR 8188), Université d'Artois
**Author:** Sakayo Toadoum Sari ([sakayo.toadoumsari@univ-artois.fr](mailto:sakayo.toadoumsari@univ-artois.fr))
**Tasks:** Task 1 (RAG) + Task 2 (sentence-level source attribution)
**Hardware:** single Apple Silicon MacBook Pro (M5, 24 GB unified memory)
**License:** Apache 2.0

A frugal, fully open-source pipeline for the [EvalLLM 2026](https://evalllm2026.sciencesconf.org/) shared task on retrieval-augmented generation over a French defense-domain corpus (~10 000 PDF pages, drones / military aerospace).

The pipeline runs end-to-end on a single laptop without any cluster, commercial API, or fine-tuning. **It ranked above the challenge mean on all six Task 1 metrics**, within 0.097 point of the best system in the field on Recall@10, for a total carbon footprint of 33.14 g CO₂eq.

---

## Official challenge results

### Task 1 — RAG (above mean on 6 of 6 metrics)

| Metric | CRIL | Field mean | Field median | Field best | Gap to best |
|---|---|---|---|---|---|
| LLMaaJ        | **0.645** | 0.591 | 0.594 | 0.842 | −0.196 |
| MRR@10        | **0.560** | 0.458 | 0.500 | 0.736 | −0.176 |
| **Recall@10** | **0.618** | 0.463 | 0.508 | 0.715 | **−0.097** |
| Top-1         | **0.447** | 0.379 | 0.393 | 0.641 | −0.194 |
| nDCG@10       | **0.528** | 0.407 | 0.444 | 0.657 | −0.129 |
| **QBERT**     | **0.728** | 0.697 | 0.703 | 0.769 | **−0.041** |

### Task 2 — sentence-level source attribution

| Run | P1 | R1 | F1_attr |
|---|---|---|---|
| CRIL run 1 (NLI strict) | 0.287 | 0.284 | **0.286** |
| CRIL run 2 (NLI + continuity) | 0.222 | 0.353 | 0.273 |
| Field mean | 0.487 | 0.727 | 0.568 |
| Field median | 0.501 | 0.789 | 0.597 |

The Task 2 gap is concentrated on recall (−0.505 point to median). A post-hoc threshold sweep ([§6 of the paper](docs/REPRODUCIBILITY.md)) reveals a **mechanical 67.6 % attribution ceiling** at any τ ∈ [0.10, 0.70] — suggesting strict NLI entailment is fundamentally limited compared to similarity-based attribution for paraphrased RAG outputs. This is documented openly as one of the paper's findings.

### Operational metrics

| | |
|---|---|
| Task 1 queries answered | **595 / 595 (100 %)** |
| Task 1 inference time | 16 h 18 min on M5 MPS |
| Indexing time | 11 min 41 s |
| Total energy | **646.2 Wh** |
| Total CO₂eq | **33.14 g** (France grid, 51.28 gCO₂/kWh) |
| Per-query CO₂eq | **0.055 g** |
| Models | All Apache-2.0 / MIT, 100 % open-weights |
| Hardware | One MacBook Pro M5 (24 GB), no cluster, no API |

Carbon numbers measured with [Green Algorithms v3.0](http://calculator.green-algorithms.org/) (Lannelongue et al., 2021).

---

## Pipeline overview

```
  PDF corpus (~10 000 pages)
        │
        ▼
  ┌──────────────┐
  │ processor.py │   one Document per physical page (cover = page 1)
  └──────────────┘   PDF parse cache keyed by file MD5
        │
        ▼
  ┌──────────────┐
  │  indexer.py  │   • BM25 (bm25s + French stemmer)
  └──────────────┘   • Dense (BGE-M3 @ CPU on macOS), FAISS IndexFlatIP
        │
        ▼
  ┌──────────────┐
  │ retriever.py │   Score-based fusion: 0.7 · norm(BM25) + 0.3 · cos(BGE-M3)
  └──────────────┘   No cross-encoder rerank (English MiniLM hurt French recall)
        │
        ▼
  ┌──────────────┐
  │ generator.py │   Mistral-7B-Instruct-v0.3 (fp16, MPS)
  └──────────────┘   Cite-as-you-go prompting in French
        │
        ▼  Task 1 submission JSON
        │
        ▼   ── Task 2 ──
  ┌────────────────┐
  │ attribution.py │   mDeBERTa-XNLI multilingual NLI
  └────────────────┘   Per-sentence entailment vs retrieved chunks
                       Thresholds 0.70 / 0.50 (entail / weak)
```

### Key design decisions, with the empirical evidence behind them

The full justifications and ablations live in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md), but the headline findings (also detailed in the paper) are:

1. **No cross-encoder reranker.** The widely-recommended `cross-encoder/ms-marco-MiniLM-L-12-v2` is an English MS-MARCO model and produced near-random rankings on French defense text. On the format-reference query set it pushed gold pages from rank 1 down to rank 13. Removing it instantly recovered them.

2. **Score-based fusion beats RRF here.** Reciprocal Rank Fusion mathematically punishes pages found by only one retriever — exactly the failure mode for queries about rare proper nouns (TEKEVER, Beehive, Switchblade, Altius, MQ-9). Score-based fusion `0.7 · BM25 + 0.3 · BGE-M3` (with min-max normalization per query) preserves strong lexical hits.

3. **NLI strict has a mechanical ceiling.** Post-hoc threshold sweep across [0.10, 0.70] shows attribution rate plateaus at 67.6 % — well below the field's median recall of 78.9 %. mDeBERTa-XNLI's strict entailment criterion does not handle paraphrased RAG outputs well. **Similarity-based attribution (cosine of embeddings) is the natural next step.**

4. **BGE-M3 on CPU, not MPS.** macOS unified memory (24 GB) cannot reliably hold both Mistral-7B (~14 GB MPS) and BGE-M3 (~2 GB MPS) for a 16-hour run. Putting BGE-M3 on CPU costs ~150 ms per query but eliminates a class of MPS deadlocks.

5. **Streaming JSONL with resume.** Task 1 writes one line per query immediately. Any crash, OOM, or kill is recoverable: re-run the same command and the runner skips already-completed queries. We hit 3 transient MPS OOMs across 595 queries — all recovered without manual intervention.

6. **Two Task 2 runs submitted.** `run1` is strict NLI; `run2` adds short-fragment continuity (sentences <4 words inherit the previous attributed source). Driven by the empirical observation that 14 % of the organizer-provided sentences were spaCy segmentation artefacts ("Voici", "Sahel :", "Altius 600M :"). The official results show `run1` is the better of the two on F1.

---

## Repository layout

```
evalllm2026-cril/
├── README.md                        ← this file
├── LICENSE                          ← Apache 2.0
├── requirements.txt
├── configs/
│   └── config.yaml                  ← single canonical config
├── src/                             ← ~1 900 lines, all in use
│   ├── __init__.py
│   ├── utils.py                     ← Document, RetrievedDocument, IO, devices
│   ├── processor.py                 ← PDF → page-level Documents, MD5 cache
│   ├── indexer.py                   ← BM25 + BGE-M3 + FAISS
│   ├── retriever.py                 ← score-based fusion, optional cross-encoder
│   ├── generator.py                 ← Mistral-7B on MPS, fp16
│   ├── attribution.py               ← mDeBERTa-XNLI Task 2
│   └── pipeline.py                  ← unified CLI entrypoint
├── scripts/
│   ├── run_task1_long.py            ← OOM-resilient driver for the 595-query run
│   ├── run_task2_phase.py           ← 10-input-file Task 2 driver (filename aliases + short-fragment continuity)
│   ├── threshold_sweep.py           ← post-hoc NLI threshold sweep (reproduces §6.3)
│   ├── carbon_report.py             ← rolls up timings → green-algorithms.org inputs
│   └── check_retrieval.py           ← gold-page hit rate against format-reference queries
├── docs/
│   └── REPRODUCIBILITY.md           ← step-by-step reproduction guide + ablations
├── paper/
│   ├── cril_evalllm2026.pdf         ← submitted paper (note de participation)
│   └── cril_evalllm2026.tex         ← LaTeX source
├── poster/
│   └── poster_cril.pdf              ← A0 poster presented at the workshop
├── results/                         ← actual test-phase outputs (small JSON files)
│   ├── task1/
│   │   └── CRIL_tache1_run1.json    ← 595 answered queries
│   ├── task2/
│   │   ├── run1/                    ← 10 strict-NLI files
│   │   └── run2/                    ← 10 NLI + short-fragment files
│   ├── carbon_task1.txt
│   ├── carbon_final.txt
│   └── green_algorithms/
│       ├── indexing.csv
│       └── inference.csv
└── data/                            ← (gitignored — see "Data" below)
    ├── corpus/                      ← drop the challenge PDFs here
    ├── index/                       ← built by `pipeline.py index`
    ├── outputs/                     ← run outputs
    └── cache/                       ← PDF parse cache (pickled, MD5-keyed)
```

---

## Data

> **The challenge corpus and queries are NOT redistributed in this repository.**
> The EvalLLM 2026 organizers distribute them privately to registered participants. The repository contains only our code and our submission outputs (which depend on but do not embed corpus content).

To reproduce:
1. Register for EvalLLM 2026 and obtain the corpus URL from the organizers (Vincent Claveau et al.).
2. Download the corpus to `data/corpus/` (~373 PDFs, ~10 000 pages).
3. Place the test-query JSON at `data/20260430_task1_test_query.json`.
4. Place organizer-provided Task 2 inputs under `data/task2_inputs/<run_id>/output.json`.

If you have legitimate access to the data and want a smaller example to validate the install, the format-reference file (5 sample queries with gold annotations, distributed by the organizers) is sufficient for a smoke test.

---

## Quick start

### 1. Install

```bash
git clone https://github.com/sakayoToadoum/evalllm2026-cril.git
cd evalllm2026-cril
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.11 recommended. Apple Silicon (M1+), CUDA, and CPU all supported.

### 2. Verify hardware

```bash
python src/pipeline.py info
```

Expected on Apple Silicon:
```
device: mps
gpu_name: Apple Silicon GPU (MPS)
```

### 3. Place the corpus, then index

```bash
mkdir -p data/corpus
# copy challenge PDFs into data/corpus/

python src/pipeline.py index --corpus-dir data/corpus
```

Expect 30–60 minutes on M-series for ~10k pages. PDF parses are MD5-cached, so re-indexing after a tweak is fast (<5 min if the corpus didn't change).

### 4. Smoke-test retrieval (fast, no LLM)

```bash
python src/pipeline.py retrieve \
    --queries data/queries_format_reference.json \
    --output  data/outputs/retrieval_smoke.json

python scripts/check_retrieval.py \
    --queries data/queries_format_reference.json \
    --output  data/outputs/retrieval_smoke.json
```

### 5. Task 1 — full pipeline

For 5–10 queries, foreground:
```bash
python src/pipeline.py run \
    --queries data/queries_format_reference.json \
    --output  data/outputs/task1_dev.json
```

For the official 595-query test set (~16 h on M5), use the OOM-resilient driver:
```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_ENABLE_MPS_FALLBACK=1

nohup python scripts/run_task1_long.py \
    --queries data/20260430_task1_test_query.json \
    --output  data/outputs/CRIL_tache1_run1.json \
    --restart-every 0 \
    > logs/task1_run1.log 2>&1 &
echo $! > logs/task1_run1.pid
caffeinate -dimsu -w $(cat logs/task1_run1.pid) &

# Then finalize the submission JSON:
python src/pipeline.py finalize \
    --jsonl   data/outputs/CRIL_tache1_run1.jsonl \
    --output  data/outputs/CRIL_tache1_run1.json \
    --queries data/20260430_task1_test_query.json
```

The streaming JSONL means you can `kill` the process at any point and re-launch — completed queries are preserved.

### 6. Task 2 — sentence-level source attribution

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

Each run takes ~3 minutes for 10 input files / 4 081 sentences.

### 7. Post-hoc threshold sweep (reproduces §6.3 of the paper)

```bash
python scripts/threshold_sweep.py
```

Sweeps τ ∈ {0.10, 0.20, …, 0.70} and prints attribution rates. Takes ~21 minutes.

### 8. Carbon footprint

```bash
python scripts/carbon_report.py \
    --task1 data/outputs/CRIL_tache1_run1.json \
    --task2 data/outputs/task2/CRIL_tache2_run1_3a5cdb3d.json \
    --indexing-seconds 701 \
    > data/outputs/carbon_final.txt
```

The script prints the input fields needed for [calculator.green-algorithms.org](http://calculator.green-algorithms.org/). Run two calculations there (one for indexing, one for inference) and add the gCO₂eq numbers.

---

## Tuning

The two knobs that matter:

### Retrieval (`configs/config.yaml`)

```yaml
retrieval:
  fusion:
    method: "score"
    weights:
      sparse: 0.7   # raise toward 0.8 if BM25 is more reliable on your queries
      dense:  0.3   # lower toward 0.2 if dense is hurting more than helping
  dense:
    device: "cpu"   # MPS for Apple Silicon — but set "cpu" alongside Mistral on MPS
```

### Task 2 thresholds

```yaml
task2:
  nli_entail_threshold: 0.70   # ≥ this → attribute
  nli_weak_threshold:   0.50   # in [0.50, 0.70) → still attribute (low-confidence)
                                # below 0.50 → mark [0]
```

**Lesson learned from the official results:** these thresholds were calibrated on only 5 format-reference queries and turned out too conservative — official Task 2 recall was 0.284 versus a field median of 0.789. Sweep these on a larger annotated set (a few dozen queries) before each new corpus.

---

## Why this works on a single laptop

Pipeline frugality is not a marketing line — it is a deliberate constraint:

* **One device.** No cluster, no API. The whole pipeline runs on Apple Silicon (M5, 24 GB) MPS with fallback to CPU for ops MPS doesn't support.
* **Small open-weights models.** Mistral-7B-Instruct-v0.3 (Apache 2.0) for generation, BGE-M3 (MIT) for embeddings, mDeBERTa-XNLI (MIT) for entailment. No 70 B+ models, no GPT-4, no commercial API.
* **No fine-tuning.** All models are used zero-shot or with prompt engineering only.
* **Streaming and resumable.** Nothing in this pipeline requires the run to complete in a single shot. We restarted Task 1 several times during the actual test phase without losing any completed queries.

These choices are why the full submission ran on a 24 GB laptop in under 17 hours and emitted ~33 g of CO₂eq, while still landing above the challenge mean on every Task 1 metric. They also have downsides — see the ablations and discussion in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## Citing this work

If you use this code, please cite our EvalLLM 2026 workshop paper:

```bibtex
@inproceedings{toadoumsari2026evalllm,
  title  = {{RAG frugal et entièrement libre pour le domaine défense en français :
            une soumission au challenge EvalLLM 2026 sur un seul ordinateur portable}},
  author = {Sakayo Toadoum Sari},
  booktitle = {Actes de l'atelier EvalLLM 2026 (CORIA-TALN-RJC 2026)},
  year   = {2026},
  url    = {https://evalllm2026.sciencesconf.org/}
}
```

For the carbon-footprint methodology, please also cite Lannelongue et al.:
> Loïc Lannelongue, Jason Grealey, Michael Inouye, *Green Algorithms: Quantifying the Carbon Footprint of Computation*, **Advanced Science**, 8(12), 2021.

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).

This repository is published in the spirit of the EvalLLM 2026 open-source bonus: every component is reusable for other languages and domains. Pull requests and issues welcome.

---

## Acknowledgments

* CRIL-CNRS (UMR 8188), Université d'Artois — supervisors Lakhdar Saïs, Saïd Jabbour, Fabien Delorme.
* The EvalLLM 2026 organizers (Vincent Claveau et al.) for designing a challenge that genuinely rewards reproducibility and frugality, and for releasing anonymized field-level results that made the analysis in §6 of the paper possible.
* The open-weights ML community: Mistral AI, BAAI, Moritz Laurer, the bm25s and FAISS teams.