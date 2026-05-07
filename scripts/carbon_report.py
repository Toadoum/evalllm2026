#!/usr/bin/env python3
"""
EvalLLM 2026 — Carbon Footprint Report

Aggregates per-query runtimes from Task 1 / Task 2 output files and prints
the numbers you need to paste into http://calculator.green-algorithms.org/.

Usage:
    python scripts/carbon_report.py \
        --task1 data/outputs/task1_v43.json \
        --task2 data/outputs/task2_v44.json

Optional: include an "indexing" time (measured from the indexing log) with
    --indexing-seconds 701

All durations are wall-clock seconds from the pipeline's CarbonTracker.
Hardware defaults below target the Apple M5 MacBook Pro. Override if you ran
on different hardware.
"""

import argparse
import json
import sys
from pathlib import Path


# ----------------------------------------------------------------------------
# Hardware profile — adjust if not on an M5 MacBook Pro
# ----------------------------------------------------------------------------
# green-algorithms.org needs: CPU/GPU model, memory, platform type (personal
# computer), and location for grid carbon intensity.
HW_DEFAULTS = {
    "platform_type": "personalComputer",     # key in green-algorithms
    "cpu_model": "Apple M5",
    "cpu_cores": 10,                          # M5 = 10-core CPU typically
    "gpu_model": "Apple M5 GPU",
    "gpu_count": 1,
    # Apple silicon has no separately published TDP; green-algorithms doesn't
    # have M5 yet, so we use "Other" and enter custom TDP. Conservative
    # estimate for M5 MacBook Pro under heavy load: ~30 W SoC (CPU + GPU
    # together; unified architecture).
    "custom_tdp_w": 30,
    "memory_gb": 32,                          # 16 / 32 / 48 / 64 — adjust
    # Location: France grid carbon intensity is ~55 gCO2/kWh (among the lowest
    # in Europe thanks to nuclear). Use the actual country where the Mac ran.
    "location": "France",
    "pue": 1.0,                               # personal computer; no datacenter PUE
}


def sum_query_time(task1_path: Path) -> dict:
    """Extract per-query retrieval + generation times from Task 1 output."""
    d = json.load(open(task1_path))
    retrieval_total = 0.0
    generation_total = 0.0
    per_query = []
    for r in d.get("results", []):
        m = r.get("metadata", {})
        rt = float(m.get("retrieval_seconds", 0.0))
        gt = float(m.get("generation_seconds", 0.0))
        retrieval_total += rt
        generation_total += gt
        per_query.append({"qid": r["qid"], "retrieval_s": rt, "generation_s": gt})
    return {
        "n_queries": len(per_query),
        "retrieval_total_s": retrieval_total,
        "generation_total_s": generation_total,
        "task1_total_s": retrieval_total + generation_total,
        "per_query": per_query,
    }


def task2_time(task2_path: Path) -> float:
    d = json.load(open(task2_path))
    return float(d["parameters"].get("carbon", {}).get("duration_seconds", 0.0))


def kwh(duration_s: float, tdp_w: float, pue: float = 1.0) -> float:
    """Simple energy estimate: watt-hours = duration_hours × TDP × PUE."""
    return (duration_s / 3600.0) * (tdp_w / 1000.0) * pue


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task1", required=True, help="Path to Task 1 submission JSON")
    p.add_argument("--task2", help="Path to Task 2 submission JSON (optional)")
    p.add_argument("--indexing-seconds", type=float, default=0.0,
                   help="Indexing wall-clock time (look at your indexing stdout)")
    p.add_argument("--tdp-w", type=float, default=HW_DEFAULTS["custom_tdp_w"],
                   help="Hardware TDP in watts (default: 30W for M5)")
    p.add_argument("--memory-gb", type=float, default=HW_DEFAULTS["memory_gb"],
                   help="System memory in GB")
    p.add_argument("--location", default=HW_DEFAULTS["location"],
                   help="Country where the Mac ran (for grid carbon intensity)")
    args = p.parse_args()

    task1 = sum_query_time(Path(args.task1))
    t2_s = task2_time(Path(args.task2)) if args.task2 else 0.0
    total_inference_s = task1["task1_total_s"] + t2_s
    total_s = args.indexing_seconds + total_inference_s

    print("=" * 72)
    print("EvalLLM 2026 — Carbon Footprint Report")
    print("=" * 72)

    print("\n[HARDWARE]")
    print(f"  Platform     : personal computer (Apple Silicon MacBook Pro)")
    print(f"  CPU          : {HW_DEFAULTS['cpu_model']} ({HW_DEFAULTS['cpu_cores']}-core)")
    print(f"  GPU          : {HW_DEFAULTS['gpu_model']}  ×{HW_DEFAULTS['gpu_count']}")
    print(f"  Memory       : {args.memory_gb} GB")
    print(f"  TDP (est.)   : {args.tdp_w} W (SoC, under load)")
    print(f"  Location     : {args.location}")
    print(f"  PUE          : {HW_DEFAULTS['pue']}")

    print("\n[DURATIONS — wall clock]")
    print(f"  Indexing                 : {args.indexing_seconds:>10.1f} s "
          f"({args.indexing_seconds/60:.2f} min)")
    print(f"  Task 1 retrieval (sum)   : {task1['retrieval_total_s']:>10.1f} s "
          f"({task1['retrieval_total_s']/60:.2f} min)")
    print(f"  Task 1 generation (sum)  : {task1['generation_total_s']:>10.1f} s "
          f"({task1['generation_total_s']/60:.2f} min)")
    print(f"  Task 2 attribution       : {t2_s:>10.1f} s "
          f"({t2_s/60:.2f} min)")
    print(f"  {'-'*60}")
    print(f"  TOTAL                    : {total_s:>10.1f} s "
          f"({total_s/3600:.4f} h)")

    print("\n[ENERGY — rough estimate at TDP × duration]")
    e_idx = kwh(args.indexing_seconds, args.tdp_w)
    e_inf = kwh(total_inference_s, args.tdp_w)
    e_tot = e_idx + e_inf
    print(f"  Indexing  : {e_idx*1000:>8.2f} Wh  ({e_idx:.5f} kWh)")
    print(f"  Inference : {e_inf*1000:>8.2f} Wh  ({e_inf:.5f} kWh)")
    print(f"  TOTAL     : {e_tot*1000:>8.2f} Wh  ({e_tot:.5f} kWh)")

    print("\n[FRUGALITY — per-query costs]")
    n = task1["n_queries"]
    if n:
        per_q = total_inference_s / n
        per_q_kwh = e_inf / n
        print(f"  Inference per query : {per_q:.1f} s  →  {per_q_kwh*1000:.2f} Wh")

    print("\n[HOW TO USE green-algorithms.org]")
    print("  1. Go to http://calculator.green-algorithms.org/")
    print("  2. Run two calculations (one for indexing, one for inference):")
    print(f"     - Runtime hours  : {args.indexing_seconds/3600:.4f} (indexing)  /  "
          f"{total_inference_s/3600:.4f} (inference)")
    print(f"     - CPU/GPU        : 'Other' → TDP = {args.tdp_w} W × 1")
    print(f"     - Memory         : {args.memory_gb} GB")
    print(f"     - Platform       : 'Personal computer' (PUE = 1.0)")
    print(f"     - Location       : {args.location}")
    print("  3. Add the two results for the final carbon number.")
    print("  4. Paste the resulting gCO2eq into your paper's reproducibility section.")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
