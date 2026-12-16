"""Snapshot only case IDs, primary category evidence and dimension labels."""
import json
from pathlib import Path

from risk_engine import RiskClassifier


def snapshot(cases):
    classifier = RiskClassifier()
    rows = {}
    for case in cases:
        result = classifier.classify(case["use_case"])
        case_id = case["id"]
        if case_id in rows:
            raise ValueError("duplicate case ID")
        rows[case_id] = {
            "primary": result.primary_risk,
            "matches": result.rationale["primary_risk_reason"]["keyword_matches"],
            "severity": result.severity,
            "likelihood": result.likelihood,
            "detectability": result.detectability,
        }
    return rows


if __name__ == "__main__":
    data = json.loads(Path("benchmark_ai_governance.json").read_text(encoding="utf-8"))
    print(json.dumps(snapshot(data), indent=2, sort_keys=True))
