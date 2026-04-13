"""
Pass 1 vs Pass 2 Comparison
Reads Phase 05 combined analysis reports from both passes and computes improvement.
Saves improvement_report.json and improvement_chart.png to src/results/comparison/.

Usage:
    python -m src.compare_passes
    python src/compare_passes.py
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")

PASS1_REPORT = os.path.join(RESULTS_DIR, "pass_1", "phase_05_combined_analysis_report.json")
PASS2_REPORT = os.path.join(RESULTS_DIR, "pass_2", "phase_05_combined_analysis_report.json")
COMPARISON_DIR = os.path.join(RESULTS_DIR, "comparison")


def load_report(path: str) -> dict:
    if not os.path.exists(path):
        print(f"ERROR: Report not found: {path}")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_improvement(pass1: dict, pass2: dict) -> dict:
    """
    Compute before/after improvement across all tracked metrics.
    Phase 05 combined_analysis_report.json keys:
      overall_failure_rate, overall_quality_pass_rate,
      failure_mode_frequencies, quality_dimension_pass_rates
    """
    p1_fail = pass1.get("overall_failure_rate", 0.0)
    p2_fail = pass2.get("overall_failure_rate", 0.0)

    fail_reduction = p1_fail - p2_fail
    fail_reduction_pct = (fail_reduction / p1_fail * 100) if p1_fail > 0 else 0.0
    target_met = fail_reduction_pct >= 80.0

    p1_quality = pass1.get("overall_quality_pass_rate", 0.0)
    p2_quality = pass2.get("overall_quality_pass_rate", 0.0)
    quality_improvement = p2_quality - p1_quality

    # Per failure mode counts
    p1_modes = pass1.get("failure_mode_frequencies", {})
    p2_modes = pass2.get("failure_mode_frequencies", {})
    mode_changes = {}
    for mode in p1_modes:
        p1_count = p1_modes.get(mode, 0)
        p2_count = p2_modes.get(mode, 0)
        mode_changes[mode] = {
            "pass_1": p1_count,
            "pass_2": p2_count,
            "delta": p2_count - p1_count,
        }

    # Per quality dimension pass rates
    p1_dims = pass1.get("quality_dimension_pass_rates", {})
    p2_dims = pass2.get("quality_dimension_pass_rates", {})
    dim_changes = {}
    for dim in p1_dims:
        p1_rate = p1_dims.get(dim, 0.0)
        p2_rate = p2_dims.get(dim, 0.0)
        dim_changes[dim] = {
            "pass_1": round(p1_rate, 3),
            "pass_2": round(p2_rate, 3),
            "delta": round(p2_rate - p1_rate, 3),
        }

    return {
        "overall": {
            "failure_rate": {
                "pass_1": round(p1_fail, 3),
                "pass_2": round(p2_fail, 3),
                "absolute_reduction": round(fail_reduction, 3),
                "percent_reduction": round(fail_reduction_pct, 1),
            },
            "quality_pass_rate": {
                "pass_1": round(p1_quality, 3),
                "pass_2": round(p2_quality, 3),
                "delta": round(quality_improvement, 3),
            },
        },
        "failure_mode_frequencies": mode_changes,
        "quality_dimension_pass_rates": dim_changes,
        "success_criteria": {
            "requirement": ">=80% reduction in overall failure rate",
            "achieved_reduction_pct": round(fail_reduction_pct, 1),
            "target_met": target_met,
            "status": "✅ PASS" if target_met else "⚠️  NOT MET",
        },
        "samples": {
            "pass_1_total": pass1.get("total_samples", "unknown"),
            "pass_2_total": pass2.get("total_samples", "unknown"),
        },
    }


def create_improvement_chart(improvement: dict, output_path: str):
    """3-panel bar chart: overall metrics | failure mode counts | quality dimensions."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(
        "Pass 1 (Baseline) vs Pass 2 (Corrected Prompts) — Improvement After Phase 06",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    width = 0.35
    colors = {"pass1": "#e74c3c", "pass2": "#27ae60"}

    # --- Panel 1: Overall failure rate and quality pass rate ---
    ax1 = axes[0]
    labels = ["Failure Rate", "Quality Pass Rate"]
    p1_vals = [
        improvement["overall"]["failure_rate"]["pass_1"],
        improvement["overall"]["quality_pass_rate"]["pass_1"],
    ]
    p2_vals = [
        improvement["overall"]["failure_rate"]["pass_2"],
        improvement["overall"]["quality_pass_rate"]["pass_2"],
    ]
    x = np.arange(len(labels))
    b1 = ax1.bar(x - width / 2, p1_vals, width, label="Pass 1 (baseline)", color=colors["pass1"], edgecolor="black")
    b2 = ax1.bar(x + width / 2, p2_vals, width, label="Pass 2 (corrected)", color=colors["pass2"], edgecolor="black")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_title("Overall Metrics", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylim(0, 1.2)
    ax1.set_ylabel("Rate (0–1)")
    ax1.legend(fontsize=9)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")

    # --- Panel 2: Failure mode frequencies ---
    ax2 = axes[1]
    mode_data = improvement.get("failure_mode_frequencies", {})
    if mode_data:
        modes = list(mode_data.keys())
        p1_counts = [mode_data[m]["pass_1"] for m in modes]
        p2_counts = [mode_data[m]["pass_2"] for m in modes]
        x2 = np.arange(len(modes))
        ax2.bar(x2 - width / 2, p1_counts, width, label="Pass 1", color=colors["pass1"], edgecolor="black")
        ax2.bar(x2 + width / 2, p2_counts, width, label="Pass 2", color=colors["pass2"], edgecolor="black")
        ax2.set_title("Failure Mode Counts", fontweight="bold")
        ax2.set_xticks(x2)
        ax2.set_xticklabels(modes, rotation=45, ha="right", fontsize=8)
        ax2.set_ylabel("Count")
        ax2.legend(fontsize=9)
        ax2.grid(axis="y", alpha=0.3, linestyle="--")

    # --- Panel 3: Quality dimension pass rates ---
    ax3 = axes[2]
    dim_data = improvement.get("quality_dimension_pass_rates", {})
    if dim_data:
        dims = list(dim_data.keys())
        p1_rates = [dim_data[d]["pass_1"] for d in dims]
        p2_rates = [dim_data[d]["pass_2"] for d in dims]
        x3 = np.arange(len(dims))
        ax3.bar(x3 - width / 2, p1_rates, width, label="Pass 1", color=colors["pass1"], edgecolor="black")
        ax3.bar(x3 + width / 2, p2_rates, width, label="Pass 2", color=colors["pass2"], edgecolor="black")
        ax3.axhline(y=0.8, color="navy", linestyle="--", linewidth=1.5, alpha=0.7, label="80% target")
        ax3.set_title("Quality Dimension Pass Rates", fontweight="bold")
        ax3.set_xticks(x3)
        ax3.set_xticklabels(dims, rotation=45, ha="right", fontsize=8)
        ax3.set_ylim(0, 1.15)
        ax3.set_ylabel("Pass Rate (0–1)")
        ax3.legend(fontsize=9)
        ax3.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 Chart saved to: {output_path}")


def main():
    print("\n" + "=" * 70)
    print("  PASS 1 vs PASS 2 COMPARISON")
    print("=" * 70)

    pass1 = load_report(PASS1_REPORT)
    pass2 = load_report(PASS2_REPORT)
    improvement = compute_improvement(pass1, pass2)

    # Save report
    os.makedirs(COMPARISON_DIR, exist_ok=True)
    report_path = os.path.join(COMPARISON_DIR, "improvement_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(improvement, f, indent=2, ensure_ascii=False)
    print(f"💾 Improvement report saved to: {report_path}")

    # Create chart
    chart_path = os.path.join(COMPARISON_DIR, "improvement_chart.png")
    create_improvement_chart(improvement, chart_path)

    # Print summary
    fr = improvement["overall"]["failure_rate"]
    qr = improvement["overall"]["quality_pass_rate"]
    sc = improvement["success_criteria"]

    print(f"\n  Failure rate:    Pass 1 = {fr['pass_1']:.1%}  →  Pass 2 = {fr['pass_2']:.1%}  ({fr['percent_reduction']:+.1f}% reduction)")
    print(f"  Quality pass:    Pass 1 = {qr['pass_1']:.1%}  →  Pass 2 = {qr['pass_2']:.1%}  ({qr['delta']:+.3f})")
    print(f"\n  Success (>=80% failure reduction): {sc['status']}")
    print(f"  Achieved: {sc['achieved_reduction_pct']:.1f}% reduction")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
