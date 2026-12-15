"""위험성 수준 (KOSHA 곱셈식 5x4) exactly as in the competition rules and the kit schema.

Inference-safe: standard library only. Shipped inside the submission ZIP.
A photo whose grade/score/product/band disagree with this table is scored 0, so every
risk_level written to submission.jsonl must be built by build_risk_level().
"""

LIKELIHOOD_GRADES = ("최하", "하", "중", "상", "최상")   # scores 1..5
SEVERITY_GRADES = ("소", "중", "대", "최대")             # scores 1..4
RISK_BANDS = ((3, "매우낮음"), (6, "낮음"), (8, "보통"), (12, "약간높음"), (15, "높음"), (20, "매우높음"))


def risk_grade(score):
    for top, grade in RISK_BANDS:
        if score <= top:
            return grade
    raise ValueError(f"risk score out of range: {score!r}")


def coerce_score(value, low, high, default):
    """Turn whatever the model produced into an int in [low, high]; fall back to default."""
    if isinstance(value, bool):
        return default
    if isinstance(value, str):
        value = value.strip()
        try:
            value = float(value)
        except ValueError:
            return default
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return default
        value = int(round(value))
    if not isinstance(value, int):
        return default
    return min(high, max(low, value))


def build_risk_level(likelihood, severity):
    """Return the risk_level object for integer scores likelihood 1..5 and severity 1..4."""
    if type(likelihood) is not int or not 1 <= likelihood <= 5:
        raise ValueError(f"likelihood must be an int 1..5, got {likelihood!r}")
    if type(severity) is not int or not 1 <= severity <= 4:
        raise ValueError(f"severity must be an int 1..4, got {severity!r}")
    score = likelihood * severity
    return {
        "likelihood": {"grade": LIKELIHOOD_GRADES[likelihood - 1], "score": likelihood},
        "severity": {"grade": SEVERITY_GRADES[severity - 1], "score": severity},
        "risk": {"grade": risk_grade(score), "score": score},
    }
