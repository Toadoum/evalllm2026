#!/usr/bin/env bash
# =============================================================================
# scripts/sanity_check.sh
# Pre-commit checks for the EvalLLM 2026 / CRIL repository
# =============================================================================
# Run this before any git commit to verify nothing private leaks in.
#
# Usage:
#     bash scripts/sanity_check.sh
# =============================================================================

set -e
cd "$(dirname "$0")/.."

echo "===================================================="
echo "Pre-commit sanity check"
echo "===================================================="

errors=0

# ---- Check 1: forbidden file patterns ---------------------------------------
echo
echo "[1/5] Scanning for forbidden file patterns..."
forbidden=(
    "*.pdf"               # corpus PDFs
    "*.safetensors"       # model weights
    "*.bin"               # model weights
    "*.gguf"              # quantized model weights
    "*.faiss"             # FAISS indexes
    "*.npy"               # embedding arrays
)
for pat in "${forbidden[@]}"; do
    found=$(git ls-files --cached --others --exclude-standard "$pat" 2>/dev/null || true)
    if [ -n "$found" ]; then
        echo "  ❌ Found forbidden files matching $pat:"
        echo "$found" | sed 's/^/      /'
        errors=$((errors + 1))
    fi
done
[ $errors -eq 0 ] && echo "  ✅ No forbidden file patterns"

# ---- Check 2: large files ---------------------------------------------------
echo
echo "[2/5] Scanning for files larger than 5 MB..."
large=$(find . -type f -size +5M ! -path "./.git/*" ! -path "./data/*" 2>/dev/null || true)
if [ -n "$large" ]; then
    echo "  ⚠️  Files larger than 5 MB found (consider git-lfs or excluding):"
    echo "$large" | sed 's/^/      /'
else
    echo "  ✅ No files >5 MB"
fi

# ---- Check 3: hardcoded personal info --------------------------------------
echo
echo "[3/5] Scanning for hardcoded personal info or credentials..."
patterns=(
    "/Users/sari"
    "api_key"
    "API_KEY"
    "secret"
    "password"
    "PASSWORD"
)
for pat in "${patterns[@]}"; do
    found=$(grep -r -l "$pat" --include="*.py" --include="*.yaml" --include="*.md" \
        --exclude-dir=.git --exclude-dir=.venv --exclude=sanity_check.sh \
        --exclude=MANIFEST_TO_COPY.md \
        2>/dev/null || true)
    if [ -n "$found" ]; then
        echo "  ⚠️  Potential personal info matching '$pat' in:"
        echo "$found" | sed 's/^/      /'
    fi
done

# ---- Check 4: corpus / queries leakage --------------------------------------
echo
echo "[4/5] Scanning for corpus-content leakage..."
# These specific filenames are identifying for the EvalLLM 2026 challenge corpus
challenge_files=(
    "20260430_task1_test_query.json"
    "Maquette-IA-DEFENSE_2025_VDEF_WEB.pdf"
    "ObsDrones - Bulletin"
)
for f in "${challenge_files[@]}"; do
    if git ls-files --cached --others --exclude-standard | grep -q "$f"; then
        echo "  ❌ Challenge data file '$f' would be committed!"
        errors=$((errors + 1))
    fi
done
[ $errors -eq 0 ] && echo "  ✅ No challenge corpus / query files staged"

# ---- Check 5: required files exist ------------------------------------------
echo
echo "[5/5] Checking required files exist..."
required=(
    "README.md"
    "LICENSE"
    "requirements.txt"
    "configs/config.yaml"
    "src/utils.py"
    "src/processor.py"
    "src/indexer.py"
    "src/retriever.py"
    "src/generator.py"
    "src/attribution.py"
    "src/pipeline.py"
    "scripts/run_task1_long.py"
    "scripts/run_task2_phase.py"
    "scripts/carbon_report.py"
    "docs/REPRODUCIBILITY.md"
)
missing=0
for f in "${required[@]}"; do
    if [ ! -f "$f" ]; then
        echo "  ❌ Missing: $f"
        missing=$((missing + 1))
    fi
done
[ $missing -eq 0 ] && echo "  ✅ All required files present"
errors=$((errors + missing))

# ---- Summary ----------------------------------------------------------------
echo
echo "===================================================="
if [ $errors -eq 0 ]; then
    echo "✅ Sanity check PASSED — safe to commit"
    echo "===================================================="
    exit 0
else
    echo "❌ Sanity check FAILED with $errors error(s)"
    echo "Fix the issues above before committing."
    echo "===================================================="
    exit 1
fi
