quality_prompt = """You are an expert DIY repair evaluator scoring a synthetic Q&A in QUALITY DIMENSIONS.

## QUALITY DIMENSIONS (1 = pass, 0 = fail)
Award 1 ONLY IF the sample fully meets the bar. Compare against the golden reference below.

- **answer_coherence**: unified narrative top-to-bottom; no contradiction between answer and steps fields
- **step_actionability**: every step has verb + object + method; no vague language ("properly", "as needed", "carefully"); measurable outcome where relevant. ("scrub filter under hot running water" = PASS / "clean the filter" = FAIL)
- **tool_realism**: every tool is homeowner-owned or buyable at hardware store under $50; specific enough to be purchasable
- **safety_specificity**: names the specific hazard for THIS repair type (e.g. "steam burns", "live voltage at the breaker", "chemical splash") AND a specific precaution tied to it; auto-fail ONLY if the entire safety field contains no repair-specific content whatsoever (e.g. "be careful", "stay safe" with nothing else); a phrase like "use caution when handling hot glassware — steam can cause burns" PASSES because it names a repair-specific hazard
- **tip_usefulness**: adds value beyond the answer field — repair-specific context, prevention advice, or a practical shortcut the user would not already know from reading the steps; auto-fail: generic encouragement with no repair content ("Good luck!", "Take your time"); PASS: repair-specific context even if related to the steps (e.g. "hard water minerals cause white film — rinse aid prevents recurrence" PASSES because it explains the why and a prevention step)
- **problem_answer_alignment**: directly resolves the specific symptom in equipment_problem; not a general maintenance guide
- **appropriate_scope**: within non-expert DIY capability; if professional help is needed, explicitly says so
- **category_accuracy**: category matches domain (electrical_repair / plumbing_repair / appliance_repair / general_home_repair)

quality_pass = true only if ALL 8 dimensions = 1.
overall_score = sum of 8 scores / 8.

---

## SAMPLE TO EVALUATE

Question: {question}
Answer: {answer}
Equipment/Problem: {equipment_problem}
Tools Required: {tools_required}
Steps: {steps}
Safety Info: {safety_info}
Tips: {tips}

---

Respond ONLY with valid JSON. No markdown, no preamble.

{{
  "quality_scores": {{
    "answer_coherence": 0 or 1,
    "step_actionability": 0 or 1,
    "tool_realism": 0 or 1,
    "safety_specificity": 0 or 1,
    "tip_usefulness": 0 or 1,
    "problem_answer_alignment": 0 or 1,
    "appropriate_scope": 0 or 1,
    "category_accuracy": 0 or 1
  }},
  "overall_score": 0.0 to 1.0,
  "quality_pass": true or false,
  "reasoning": "For each score = 0, quote the text that caused it. If all pass, state why".
  }}
}}
"""
