#!/bin/bash

# Complete 7-Phase Synthetic Data Pipeline Runner
# Usage: bash RUN_PIPELINE.sh [num_samples] [run_phases]
#   num_samples: Number of samples to generate (default: 50)
#   run_phases: Which phases to run (default: "all")
#              Options: "baseline" (1-4), "analysis" (5,7), "improve" (6),
#                       "all" (1-7), "benchmark" (7),
#                       "pass1" (phases 1-6, snapshot to src/results/pass_1/),
#                       "pass2" (phases 1-5 with corrected prompts, compare)

set -e

NUM_SAMPLES="${1:-50}"
RUN_PHASES="${2:-all}"

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Synthetic Data Pipeline Runner${NC}"
echo -e "${BLUE}========================================${NC}"
echo "Samples: $NUM_SAMPLES"
echo "Phases:  $RUN_PHASES"
echo ""

# Activate conda environment
echo -e "${YELLOW}Activating conda environment...${NC}"
source /home/kevin/anaconda3/etc/profile.d/conda.sh
conda activate ai_bootcamp_mini_project_01_py312

# ---------------------------------------------------------------------------
# Helper: snapshot analysis files into a results pass directory
# ---------------------------------------------------------------------------
snapshot_to_pass() {
    local PASS_DIR="$1"
    local INCLUDE_PHASE06="${2:-false}"

    echo -e "${YELLOW}Snapshotting analysis files → ${PASS_DIR}${NC}"
    mkdir -p "$PASS_DIR"

    if [ -f "src/data/phase_03/analysis/failure_statistics.json" ]; then
        cp "src/data/phase_03/analysis/failure_statistics.json" \
           "${PASS_DIR}/phase_03_failure_statistics.json"
        echo "  ✓ phase_03_failure_statistics.json"
    else
        echo -e "  ${RED}⚠️  phase_03 failure_statistics.json not found${NC}"
    fi

    if [ -f "src/data/phase_04/analysis/quality_statistics.json" ]; then
        cp "src/data/phase_04/analysis/quality_statistics.json" \
           "${PASS_DIR}/phase_04_quality_statistics.json"
        echo "  ✓ phase_04_quality_statistics.json"
    else
        echo -e "  ${RED}⚠️  phase_04 quality_statistics.json not found${NC}"
    fi

    if [ -f "src/data/phase_05/analysis/combined_analysis_report.json" ]; then
        cp "src/data/phase_05/analysis/combined_analysis_report.json" \
           "${PASS_DIR}/phase_05_combined_analysis_report.json"
        echo "  ✓ phase_05_combined_analysis_report.json"
    else
        echo -e "  ${RED}⚠️  phase_05 combined_analysis_report.json not found${NC}"
    fi

    if [ "$INCLUDE_PHASE06" = "true" ]; then
        if [ -f "src/data/phase_06/analysis/corrected_prompts.json" ]; then
            cp "src/data/phase_06/analysis/corrected_prompts.json" \
               "${PASS_DIR}/phase_06_corrected_prompts.json"
            echo "  ✓ phase_06_corrected_prompts.json"
        fi
        if [ -f "src/data/phase_06/analysis/prompt_correction_report.json" ]; then
            cp "src/data/phase_06/analysis/prompt_correction_report.json" \
               "${PASS_DIR}/phase_06_correction_report.json"
            echo "  ✓ phase_06_correction_report.json"
        fi
    fi

    echo -e "${GREEN}✅ Snapshot complete → ${PASS_DIR}${NC}\n"
}

# ---------------------------------------------------------------------------
# Phase 01: Generation
# ---------------------------------------------------------------------------
if [[ "$RUN_PHASES" == "all" || "$RUN_PHASES" == "baseline" || \
      "$RUN_PHASES" == "pass1" || "$RUN_PHASES" == "pass2" ]]; then
    echo -e "${GREEN}[Phase 01] Generating synthetic Q&A...${NC}"
    python -m src.Phase_01_generation.run --num-samples "$NUM_SAMPLES"
    echo -e "${GREEN}✅ Phase 01 Complete${NC}\n"
fi

# Phase 02: Structural Validation
if [[ "$RUN_PHASES" == "all" || "$RUN_PHASES" == "validation" || \
      "$RUN_PHASES" == "pass1" || "$RUN_PHASES" == "pass2" ]]; then
    echo -e "${GREEN}[Phase 02] Validating structure...${NC}"
    python -m src.Phase_02_structural_validation.run
    echo -e "${GREEN}✅ Phase 02 Complete${NC}\n"
fi

# Phase 03: Failure Labeling
if [[ "$RUN_PHASES" == "all" || "$RUN_PHASES" == "failure" || \
      "$RUN_PHASES" == "pass1" || "$RUN_PHASES" == "pass2" ]]; then
    echo -e "${GREEN}[Phase 03] Detecting failure modes...${NC}"
    python -m src.Phase_03_failure_labeling.run
    echo -e "${GREEN}✅ Phase 03 Complete${NC}\n"
fi

# Phase 04: Quality Evaluation
if [[ "$RUN_PHASES" == "all" || "$RUN_PHASES" == "quality" || \
      "$RUN_PHASES" == "pass1" || "$RUN_PHASES" == "pass2" ]]; then
    echo -e "${GREEN}[Phase 04] Evaluating quality dimensions...${NC}"
    python -m src.Phase_04_quality_evaluation.run
    echo -e "${GREEN}✅ Phase 04 Complete${NC}\n"
fi

# Phase 05: Failure & Quality Analysis
if [[ "$RUN_PHASES" == "all" || "$RUN_PHASES" == "analysis" || \
      "$RUN_PHASES" == "pass1" || "$RUN_PHASES" == "pass2" ]]; then
    echo -e "${GREEN}[Phase 05] Analyzing failure-quality correlations...${NC}"
    python -m src.Phase_05_failure_quality_analysis.run
    echo -e "${GREEN}✅ Phase 05 Complete${NC}\n"
fi

# Phase 06: Prompt Correction (pass1 only — pass2 uses existing corrected prompts)
if [[ "$RUN_PHASES" == "all" || "$RUN_PHASES" == "improve" || "$RUN_PHASES" == "pass1" ]]; then
    echo -e "${GREEN}[Phase 06] Correcting prompts based on failure analysis...${NC}"
    python -m src.Phase_06_prompt_correction.run
    echo -e "${GREEN}✅ Phase 06 Complete${NC}\n"
fi

# Phase 07: Benchmark Comparison
if [[ "$RUN_PHASES" == "all" || "$RUN_PHASES" == "benchmark" ]]; then
    echo -e "${GREEN}[Phase 07] Validating judge on benchmark dataset...${NC}"
    python -m src.Phase_07_benchmark_comparison.run
    echo -e "${GREEN}✅ Phase 07 Complete${NC}\n"
fi

# ---------------------------------------------------------------------------
# pass1: snapshot results after phases 01-06
# ---------------------------------------------------------------------------
if [[ "$RUN_PHASES" == "pass1" ]]; then
    snapshot_to_pass "src/results/pass_1" "true"
    echo -e "${BLUE}Pass 1 complete.${NC}"
    echo -e "${BLUE}Run: bash RUN_PIPELINE.sh $NUM_SAMPLES pass2${NC}\n"
fi

# ---------------------------------------------------------------------------
# pass2: snapshot results after phases 01-05, then compare
# ---------------------------------------------------------------------------
if [[ "$RUN_PHASES" == "pass2" ]]; then
    snapshot_to_pass "src/results/pass_2" "false"

    echo -e "${GREEN}[Compare] Running pass 1 vs pass 2 comparison...${NC}"
    python -m src.compare_passes || python src/compare_passes.py
    echo -e "${GREEN}✅ Comparison Complete${NC}\n"

    echo -e "${BLUE}Pass 2 complete. Results → src/results/${NC}"
    echo -e "${BLUE}Run: bash RUN_PIPELINE.sh $NUM_SAMPLES benchmark  (optional judge calibration)${NC}\n"
fi
