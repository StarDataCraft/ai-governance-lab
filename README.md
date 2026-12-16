# AI Governance Lab

Minimal, explainable tooling for AI governance prototyping.

## What this is (v0)
A rule-based **Risk Classification Engine**:
- reads a structured taxonomy from YAML
- outputs category scores + (severity, likelihood, detectability)
- returns rationale for auditability

## Quickstart
```bash
pip install -r requirements.txt
python -m risk_engine.classifier "Public LLM chatbot for customer support; risks include prompt injection and data leakage."
pytest -q
```

If no category keyword matches, `primary_risk` is `unknown` and the
`has_evidence` rationale flag is false. Category scores are normalized rule
weights, not probabilities. Severity and other default levels are not evidence
of safety; this prototype needs human review and is not a compliance decision.

### Evidence checks

The rule engine matches whole words, ignoring case. A space in a configured
phrase accepts whitespace or a hyphen. For example, “translation” no longer
matches “SLA”, “auditorium” no longer matches “audit”, and “explainability”
no longer scores twice for containing “explain”. The taxonomy lists accepted
variants explicitly. Multiple variants of one keyword count once. See
[boundary tests](tests/test_evidence.py).

This matcher is designed for English. It cannot resolve negation, homonyms,
or every inflection. For example “no audit required” still contains “audit”.
A missing category should prompt manual review even if the returned default
severity is Low. Check the [coverage report](docs/evidence.md) before relying
on this classifier.
