from typing import List, Optional
from pydantic import BaseModel, Field

from ..pydantic_classes import DIYRepairSyntheticItem


class FailureJudgment(BaseModel):
    """Binary failure mode detection (Phase 3)"""

    trace_id: str
    incomplete_answer: Optional[int] = 0
    safety_violations: Optional[int] = 0
    unrealistic_tools: Optional[int] = 0
    overcomplicated_solution: Optional[int] = 0
    missing_context: Optional[int] = 0
    poor_quality_tips: Optional[int] = 0
    overall_failure: Optional[bool] = False
    reasoning: str = ""


class DIYRepairWithFailureLabels(DIYRepairSyntheticItem):
    """Extends synthetic item with failure labels"""

    failure_judgment: FailureJudgment
