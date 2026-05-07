# Files YOU need to copy from your working repository

This document lists the source files that need to be copied from your working
directory (`/Users/sari/research/evalllm2026_test/`) into this GitHub release
package.

I cannot include your final source files in this release package because I don't
have your latest local code in my working context — but they're already correct
on your Mac. Just copy them over.

## Step 1 — Copy source code

```bash
# In your working directory:
cd ~/research/evalllm2026_test

# Source code (~1900 lines, all in use)
cp -r src/                    /path/to/github_release/
cp configs/config.yaml        /path/to/github_release/configs/

# Scripts
cp scripts/run_task1_long.py  /path/to/github_release/scripts/
cp scripts/run_task2_phase.py /path/to/github_release/scripts/
cp scripts/carbon_report.py   /path/to/github_release/scripts/
# (and any other script you've been using, e.g. check_retrieval.py)
```

## Step 2 — Copy your test-phase results

```bash
mkdir -p /path/to/github_release/results/{task1,task2/run1,task2/run2,green_algorithms}

# Task 1 final submission JSON
cp data/outputs/CRIL_tache1_run1.json \
   /path/to/github_release/results/task1/

# Task 2 — split into run1 and run2 directories for clarity
cp data/outputs/task2/CRIL_tache2_run1_*.json \
   /path/to/github_release/results/task2/run1/
cp data/outputs/task2/CRIL_tache2_run2_*.json \
   /path/to/github_release/results/task2/run2/

# Carbon reports
cp data/outputs/carbon_task1.txt \
   /path/to/github_release/results/
cp data/outputs/carbon_final.txt \
   /path/to/github_release/results/

# Green Algorithms CSVs (rename for clarity)
cp ~/Downloads/GreenAlgorithms_results__*indexing*.csv \
   /path/to/github_release/results/green_algorithms/indexing.csv
cp ~/Downloads/GreenAlgorithms_results__*Inference*.csv \
   /path/to/github_release/results/green_algorithms/inference.csv
```

## Step 3 — Sanitize before committing

The Task 1 `metadata` field of each query record may contain organizer-provided
`uid` values. These are fine to include — they are required by the eval format.

But check a few things before committing:

1. **No corpus content.** Verify `data/corpus/` is in `.gitignore` (it is).
2. **No raw queries.** Verify `data/queries.json` is in `.gitignore` (it is).
3. **No HuggingFace cache.** Verify `*.safetensors`, `*.bin`, etc. are in
   `.gitignore` (they are).
4. **No personal credentials.** Search for any hardcoded paths, API keys, or
   personal info: `grep -ri "api_key\|/Users/sari\|password\|secret" src/ scripts/`

## Step 4 — Initialize git

```bash
cd /path/to/github_release
git init
git add .gitignore LICENSE README.md CITATION.cff CHANGELOG.md
git add requirements.txt
git add configs/ src/ scripts/ docs/
git add results/

git status                    # eyeball what's staged
git diff --cached --stat      # eyeball file sizes

git commit -m "Initial public release: EvalLLM 2026 test-phase submission"
```

Total repo size after commit should be **~3-5 MB** (mostly the JSON output files
in `results/`, no models, no corpus).

## Step 5 — Push to GitHub

```bash
# Create a new public repository on github.com (web UI):
#   Name:     evalllm2026-cril
#   Visibility: Public
#   License:  Apache 2.0 (already in repo, no need to re-add)
#   No README, no .gitignore (we have those)

git remote add origin git@github.com:<your-username>/evalllm2026-cril.git
git branch -M main
git push -u origin main
```

## Step 6 — Update the README and paper with the GitHub URL

Once pushed, update two things:

1. In `README.md`:
   - The "Citing this work" section's `url` field
   - The "Acknowledgments" section if you want to credit specific people

2. In `CITATION.cff`:
   - The `repository-code` field with your real GitHub URL

3. In `docs/REPRODUCIBILITY.md`:
   - Section 8 (Code and data availability) — add the actual repo URL

## Step 7 — Add a release tag (optional but recommended)

```bash
git tag -a v1.0.0 -m "EvalLLM 2026 test-phase submission"
git push origin v1.0.0
```

This pins the exact code state submitted to the challenge, separately from any
post-submission improvements.

## Final checklist

Before the workshop on June 29:

- [ ] Repository public on GitHub
- [ ] README links work
- [ ] LICENSE file present (Apache 2.0)
- [ ] All source files copied and committed
- [ ] Results directory contains the 23 files matching `CRIL_submission.zip`
- [ ] CITATION.cff has correct repo URL
- [ ] No personal data, API keys, or corpus content in any committed file
- [ ] `git log` shows clean commit history
- [ ] (Optional) GitHub release tagged as v1.0.0
