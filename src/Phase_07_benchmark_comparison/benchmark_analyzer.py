"""Benchmark comparison and judge calibration analysis"""

import json
import os
from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.Phase_04_quality_evaluation.pydantic_classes import DIYRepairWithQualityScores
from src.Phase_04_quality_evaluation.quality_judge import QualityJudge


class BenchmarkAnalyzer:
    """
    Validates judge calibration and compares benchmark vs generated quality
    """

    QUALITY_DIMENSIONS = [
        "answer_coherence",
        "step_actionability",
        "tool_realism",
        "safety_specificity",
        "tip_usefulness",
        "problem_answer_alignment",
        "appropriate_scope",
        "category_accuracy",
    ]

    CALIBRATION_THRESHOLD = 0.95  # Judge must pass >=95% of benchmark

    def __init__(self):
        pass

    def run_judge_on_benchmark(
        self, benchmark_items: List[Any]
    ) -> Tuple[List[DIYRepairWithQualityScores], Dict[str, Any]]:
        """
        Run Phase 04 quality judge on benchmark items

        Returns:
            (evaluated_items, statistics)
        """
        print(
            f"\n🔍 Evaluating {len(benchmark_items)} benchmark items with quality judge..."
        )

        # Convert to dict format for QualityJudge
        input_data = [
            {
                **item.model_dump(),
                "failure_judgment": {
                    "trace_id": item.id,
                    "incomplete_answer": 0,
                    "safety_violations": 0,
                    "unrealistic_tools": 0,
                    "overcomplicated_solution": 0,
                    "missing_context": 0,
                    "poor_quality_tips": 0,
                    "overall_failure": False,
                    "reasoning": "Benchmark item (no failure evaluation)",
                    "metadata": item.metadata.model_dump(),
                },
            }
            for item in benchmark_items
        ]

        # Use Phase 04 quality judge (handles dict→Pydantic conversion internally)
        judge = QualityJudge(input_data)
        evaluated_items, stats = judge.evaluate_dataset()

        for item in evaluated_items:
            if not item.quality_judgment.quality_pass:
                print(f"\n❌ FAILED ITEM: {item.id}")
                print(f"   Scores: {item.quality_judgment.quality_scores.model_dump()}")
                print(f"   Reasoning: {item.quality_judgment.reasoning}")

        return evaluated_items, stats

    def check_calibration(self, benchmark_stats: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Check if judge passes calibration threshold on benchmark

        Returns:
            (passed: bool, message: str)
        """
        pass_rate = (
            benchmark_stats["quality_pass_count"] / benchmark_stats["evaluated"]
            if benchmark_stats["evaluated"] > 0
            else 0
        )

        passed = pass_rate >= self.CALIBRATION_THRESHOLD
        message = (
            f"✅ Judge CALIBRATED: {pass_rate:.1%} of benchmark items pass "
            f"(threshold: {self.CALIBRATION_THRESHOLD:.0%})"
            if passed
            else f"❌ Judge MISCALIBRATED: {pass_rate:.1%} of benchmark items pass "
            f"(threshold: {self.CALIBRATION_THRESHOLD:.0%})\n"
            f"   ⚠️  Judge criteria need adjustment before trusting generated data evaluation"
        )

        return passed, message

    def compare_quality_gap(
        self,
        benchmark_stats: Dict[str, Any],
        generated_stats: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Compare quality metrics between benchmark and generated dataset

        Returns:
            Dictionary with gap analysis per dimension
        """
        benchmark_dim_rates = benchmark_stats.get("dimension_pass_counts", {})
        generated_dim_rates = generated_stats.get("dimension_pass_counts", {})

        # Normalize to pass rates (0-1)
        benchmark_total = benchmark_stats.get("evaluated", 1)
        generated_total = generated_stats.get("evaluated", 1)

        gap_analysis = {
            "total_samples": {
                "benchmark": benchmark_total,
                "generated": generated_total,
            },
            "overall_pass_rates": {
                "benchmark": (
                    round(
                        benchmark_stats.get("quality_pass_count", 0) / benchmark_total,
                        3,
                    )
                    if benchmark_total > 0
                    else 0.0
                ),
                "generated": (
                    round(
                        generated_stats.get("quality_pass_count", 0) / generated_total,
                        3,
                    )
                    if generated_total > 0
                    else 0.0
                ),
            },
            "dimension_gap": {},
        }

        for dim in self.QUALITY_DIMENSIONS:
            benchmark_pass = benchmark_dim_rates.get(dim, 0)
            generated_pass = generated_dim_rates.get(dim, 0)

            benchmark_rate = (
                benchmark_pass / benchmark_total if benchmark_total > 0 else 0
            )
            generated_rate = (
                generated_pass / generated_total if generated_total > 0 else 0
            )

            gap = benchmark_rate - generated_rate  # Positive = benchmark better

            gap_analysis["dimension_gap"][dim] = {
                "benchmark_pass_rate": round(benchmark_rate, 3),
                "generated_pass_rate": round(generated_rate, 3),
                "gap": round(gap, 3),
            }

        return gap_analysis

    def create_gap_analysis_chart(self, gap_analysis: Dict[str, Any], output_file: str):
        """Create side-by-side comparison chart of benchmark vs generated quality"""
        dimensions = self.QUALITY_DIMENSIONS
        benchmark_rates = [
            gap_analysis["dimension_gap"][dim]["benchmark_pass_rate"]
            for dim in dimensions
        ]
        generated_rates = [
            gap_analysis["dimension_gap"][dim]["generated_pass_rate"]
            for dim in dimensions
        ]

        x = np.arange(len(dimensions))
        width = 0.35

        fig, ax = plt.subplots(figsize=(14, 7))

        bars1 = ax.bar(
            x - width / 2,
            benchmark_rates,
            width,
            label="Benchmark (Reference)",
            color="#27ae60",
            edgecolor="black",
            linewidth=1.2,
        )
        bars2 = ax.bar(
            x + width / 2,
            generated_rates,
            width,
            label="Generated Dataset",
            color="#e74c3c",
            edgecolor="black",
            linewidth=1.2,
        )

        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + 0.01,
                    f"{height:.0%}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )

        ax.set_title(
            "Quality Gap Analysis: Benchmark vs Generated Dataset\nAll 8 Quality Dimensions",
            fontsize=16,
            fontweight="bold",
            pad=20,
        )
        ax.set_xlabel("Quality Dimension", fontsize=12, fontweight="bold")
        ax.set_ylabel("Pass Rate", fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(dimensions, rotation=45, ha="right")
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=11, loc="upper right")
        ax.grid(axis="y", alpha=0.3, linestyle="--")

        plt.tight_layout()
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        plt.savefig(output_file, dpi=300, bbox_inches="tight")
        print(f"📊 Gap analysis chart saved to: {output_file}")
        plt.close()

    def generate_final_report(
        self,
        benchmark_stats: Dict[str, Any],
        generated_stats: Dict[str, Any],
        gap_analysis: Dict[str, Any],
        calibrated: bool,
        output_file: str,
    ) -> Dict[str, Any]:
        """Generate comprehensive final report"""
        report = {
            "judge_calibration": {
                "passed": calibrated,
                "threshold": f"{self.CALIBRATION_THRESHOLD:.0%}",
                "benchmark_pass_rate": (
                    round(
                        benchmark_stats.get("quality_pass_count", 0)
                        / benchmark_stats["evaluated"],
                        3,
                    )
                    if benchmark_stats.get("evaluated", 0) > 0
                    else 0.0
                ),
                "benchmark_samples_evaluated": benchmark_stats.get("evaluated", 0),
            },
            "quality_gap_analysis": gap_analysis,
            "summary": {
                "benchmark_overall_pass_rate": gap_analysis["overall_pass_rates"][
                    "benchmark"
                ],
                "generated_overall_pass_rate": gap_analysis["overall_pass_rates"][
                    "generated"
                ],
                "overall_gap": round(
                    gap_analysis["overall_pass_rates"]["benchmark"]
                    - gap_analysis["overall_pass_rates"]["generated"],
                    3,
                ),
            },
            "worst_dimensions": sorted(
                [
                    {
                        "dimension": dim,
                        "gap": gap_analysis["dimension_gap"][dim]["gap"],
                        "benchmark_rate": gap_analysis["dimension_gap"][dim][
                            "benchmark_pass_rate"
                        ],
                        "generated_rate": gap_analysis["dimension_gap"][dim][
                            "generated_pass_rate"
                        ],
                    }
                    for dim in self.QUALITY_DIMENSIONS
                ],
                key=lambda x: x["gap"],
                reverse=True,
            )[:3],
        }

        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"📋 Final report saved to: {output_file}")
        return report

    def compute_generated_stats(self, items: List[Any]) -> Dict[str, Any]:
        """
        Extract quality statistics from already-evaluated Phase 04 items
        (items that already have quality_judgment attached)
        """
        if not items:
            return {
                "total_samples": 0,
                "evaluated": 0,
                "quality_pass_count": 0,
                "dimension_pass_counts": {dim: 0 for dim in self.QUALITY_DIMENSIONS},
                "average_score": 0.0,
            }
        total = len(items)
        pass_count = 0
        dim_pass_counts = {dim: 0 for dim in self.QUALITY_DIMENSIONS}
        score_sum = 0.0

        quality_scores = [DIYRepairWithQualityScores(**s) for s in items]
        for item in quality_scores:
            if item.quality_judgment:
                qj = item.quality_judgment
                if qj.quality_pass:
                    pass_count += 1
                score_sum += qj.overall_score
                for dim in self.QUALITY_DIMENSIONS:
                    if getattr(qj.quality_scores, dim, 0) == 1:
                        dim_pass_counts[dim] += 1

        return {
            "total_samples": total,
            "evaluated": total,
            "quality_pass_count": pass_count,
            "dimension_pass_counts": dim_pass_counts,
            "average_score": score_sum / total if total > 0 else 0.0,
        }

    def create_calibration_diagnostic_charts(
        self,
        evaluated_items: List[DIYRepairWithQualityScores],
        output_dir: str,
    ):
        """
        Generate two calibration diagnostic charts:
        1. benchmark_calibration_impact.png  — which dimension to relax to reach 95%
        2. benchmark_failure_heatmap.png     — per-failed-item dimension breakdown
        """
        os.makedirs(output_dir, exist_ok=True)

        total = len(evaluated_items)
        baseline_pass_count = sum(
            1 for it in evaluated_items if it.quality_judgment.quality_pass
        )
        baseline_pass_rate = baseline_pass_count / total if total > 0 else 0.0

        # Build per-item score matrix  {item_id: {dim: 0|1}}
        item_scores = {}
        for it in evaluated_items:
            item_scores[it.id] = it.quality_judgment.quality_scores.model_dump()

        # ------------------------------------------------------------------ #
        # Chart 1: Rubric Relaxation Impact
        # ------------------------------------------------------------------ #
        impact_data = []
        for dim in self.QUALITY_DIMENSIONS:
            # Simulate forgiving this dimension for every item
            simulated_passes = sum(
                1
                for it in evaluated_items
                if all(
                    (item_scores[it.id][d] == 1 if d != dim else True)
                    for d in self.QUALITY_DIMENSIONS
                )
            )
            simulated_rate = simulated_passes / total if total > 0 else 0.0
            additional = simulated_passes - baseline_pass_count
            # Only include dimensions that actually have failures
            if additional > 0:
                impact_data.append(
                    {
                        "dim": dim,
                        "simulated_rate": simulated_rate,
                        "additional_passes": additional,
                        "simulated_passes": simulated_passes,
                    }
                )

        # Sort by impact descending
        impact_data.sort(key=lambda x: x["simulated_rate"], reverse=True)

        if impact_data:
            fig, ax = plt.subplots(figsize=(10, max(4, len(impact_data) * 1.1)))
            dims = [d["dim"] for d in impact_data]
            rates = [d["simulated_rate"] for d in impact_data]
            colors = ["#27ae60" if r >= self.CALIBRATION_THRESHOLD else "#e67e22" for r in rates]

            bars = ax.barh(dims, rates, color=colors, edgecolor="black", linewidth=1.1, height=0.55)

            # Annotate each bar
            for bar, d in zip(bars, impact_data):
                ax.text(
                    bar.get_width() + 0.005,
                    bar.get_y() + bar.get_height() / 2,
                    f"+{d['additional_passes']} items → {d['simulated_rate']:.0%}",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                )

            # 95% threshold line
            ax.axvline(x=self.CALIBRATION_THRESHOLD, color="crimson", linestyle="--",
                       linewidth=2, label=f"{self.CALIBRATION_THRESHOLD:.0%} target")
            # Current baseline line
            ax.axvline(x=baseline_pass_rate, color="navy", linestyle=":",
                       linewidth=1.5, label=f"Current: {baseline_pass_rate:.0%}")

            ax.set_xlim(0, 1.12)
            ax.set_xlabel("Simulated Overall Pass Rate", fontsize=12, fontweight="bold")
            ax.set_title(
                "Rubric Relaxation Impact\n"
                "Simulated overall pass rate if each dimension is individually forgiven",
                fontsize=13, fontweight="bold", pad=14,
            )
            ax.legend(fontsize=10, loc="lower right")
            ax.grid(axis="x", alpha=0.3, linestyle="--")
            ax.invert_yaxis()

            plt.tight_layout()
            chart1_path = os.path.join(output_dir, "benchmark_calibration_impact.png")
            plt.savefig(chart1_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"📊 Calibration impact chart saved to: {chart1_path}")
        else:
            print("ℹ️  No dimension failures found — calibration impact chart skipped.")

        # ------------------------------------------------------------------ #
        # Chart 2: Failed-Items Heatmap
        # ------------------------------------------------------------------ #
        failed_items = [it for it in evaluated_items if not it.quality_judgment.quality_pass]

        if failed_items:
            # Build matrix: rows=failed items, cols=8 dimensions
            matrix = np.array(
                [[item_scores[it.id][d] for d in self.QUALITY_DIMENSIONS] for it in failed_items],
                dtype=float,
            )
            item_ids = [it.id for it in failed_items]

            fig, ax = plt.subplots(figsize=(14, max(3, len(failed_items) * 0.8)))
            cmap = plt.cm.RdYlGn  # Red=fail, Green=pass
            im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")

            # Cell annotations
            for r in range(len(failed_items)):
                for c, dim in enumerate(self.QUALITY_DIMENSIONS):
                    val = int(matrix[r, c])
                    symbol = "✓" if val == 1 else "✗"
                    color = "black" if val == 1 else "white"
                    ax.text(c, r, symbol, ha="center", va="center",
                            fontsize=13, fontweight="bold", color=color)

            ax.set_xticks(range(len(self.QUALITY_DIMENSIONS)))
            ax.set_xticklabels(self.QUALITY_DIMENSIONS, rotation=40, ha="right", fontsize=10)
            ax.set_yticks(range(len(item_ids)))
            ax.set_yticklabels(item_ids, fontsize=10)

            ax.set_title(
                f"Benchmark Failure Breakdown — Failed Items Only\n"
                f"{len(failed_items)} of {total} items failed  |  "
                f"Current pass rate: {baseline_pass_rate:.0%}  |  Target: {self.CALIBRATION_THRESHOLD:.0%}",
                fontsize=12, fontweight="bold", pad=14,
            )

            # Find which single dimension fix covers the most failures
            best = max(impact_data, key=lambda x: x["simulated_rate"]) if impact_data else None
            if best and best["simulated_rate"] >= self.CALIBRATION_THRESHOLD:
                fig.text(
                    0.5, -0.04,
                    f"💡 Relaxing '{best['dim']}' alone → {best['simulated_rate']:.0%} pass rate ✅",
                    ha="center", fontsize=11, color="#27ae60", fontweight="bold",
                )

            plt.tight_layout()
            chart2_path = os.path.join(output_dir, "benchmark_failure_heatmap.png")
            plt.savefig(chart2_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"📊 Failure heatmap saved to: {chart2_path}")
        else:
            print("ℹ️  No failed items — heatmap skipped.")

    def print_final_summary(
        self,
        calibrated: bool,
        gap_analysis: Dict[str, Any],
        report: Dict[str, Any],
    ):
        """Print human-readable summary"""
        print("\n" + "=" * 80)
        print("🎯 PHASE 07: BENCHMARK COMPARISON & JUDGE CALIBRATION RESULTS")
        print("=" * 80)

        # Calibration result
        if calibrated:
            print("\n✅ Judge PASSED Calibration")
        else:
            print("\n❌ Judge FAILED Calibration")
            print("   ⚠️  Judge criteria need adjustment")

        # Overall quality gap
        print(f"\nOverall Quality Pass Rate Gap:")
        print(f"  Benchmark: {gap_analysis['overall_pass_rates']['benchmark']:.1%}")
        print(f"  Generated: {gap_analysis['overall_pass_rates']['generated']:.1%}")
        print(f"  Gap: {report['summary']['overall_gap']:.1%}")

        # Worst dimensions
        print("\n🔴 Dimensions with Largest Quality Gap (Benchmark better):")
        for item in report["worst_dimensions"]:
            print(
                f"  {item['dimension']}: {item['gap']:+.1%} "
                f"(Benchmark: {item['benchmark_rate']:.0%}, "
                f"Generated: {item['generated_rate']:.0%})"
            )

        print("\n" + "=" * 80)
