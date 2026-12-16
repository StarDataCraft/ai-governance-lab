"""Synthetic boundary regressions, not a real-world risk evaluation."""
import pytest
from risk_engine import RiskClassifier


@pytest.fixture(scope="module")
def classify():
    return RiskClassifier().classify


@pytest.mark.parametrize("text", [
    "Translation of a poem", "Island music", "A map of Icelandic islands",
    "Record a piano at the auditorium", "A book about auditory perception",
    "A loaf of bread and a slanting roof", "Intro to slate carving",
    "A discredited dictionary of loanwords", "The musician practices scales",
    "A creditable result", "A collection of republics", "A publicist's desk",
    "A stellar brandy tasting", "An incidental melody", "An unbiased coin",
    "A leisurely walk in the woodland", "A study of driftwood",
])
def test_embedded_terms_are_not_evidence(classify, text):
    r = classify(text)
    assert r.primary_risk == 'unknown'
    assert r.rationale['primary_risk_reason']['has_evidence'] is False
    for name in ('severity', 'likelihood', 'detectability'):
        evidence = r.rationale[name]
        assert not any(evidence['matched_'+level] for level in ['high','medium','low'])


@pytest.mark.parametrize("text,category,keyword", [
    ("SLA", "operational", "sla"), ("Review SLAs.", "operational", "sla"),
    ("Audit logs", "regulatory", "audit"), ("AUDITS", "regulatory", "audit"),
    ("Auditing a process", "regulatory", "audit"), ("an audited report", "regulatory", "audit"),
    ("A Human\n Review", "operational", "human review"),
    ("Human-review", "operational", "human review"),
    ("GDPR-compliant workflow", "regulatory", "gdpr"),
    ("Vendor lock-in", "strategic", "vendor lock-in"),
    ("model drift", "operational", "drift"), ("A brand", "strategic", "brand"),
    ("incident.", "operational", "incident"), ("Incidents!", "operational", "incident"),
    ("Unexpected biases", "ethical", "bias"), ("Explainability", "ethical", "explainability"),
    ("(fairness)", "ethical", "fairness"),
])
def test_delimited_forms(classify, text, category, keyword):
    r = classify(text)
    assert r.primary_risk == category
    assert r.rationale['primary_risk_reason']['keyword_matches'] == [keyword]


def test_evidence_deduplicated_and_dimensions_preserved(classify):
    r = classify('AUDIT, audits, auditing. Public credit loans at scale.')
    assert r.rationale['primary_risk_reason']['keyword_matches'] == ['audit']
    assert r.rationale['severity']['matched_high'] == ['credit','loan']
    assert r.rationale['likelihood']['matched_high'] == ['public','scale']


def test_literal_custom_taxonomy(tmp_path):
    path = tmp_path/'custom.yaml'
    path.write_text('risk_categories:\n  custom:\n    keywords: ["A+B", "C++", "a.b"]\n')
    c = RiskClassifier(path)
    assert c.classify('azb aaab').primary_risk == 'unknown'
    assert c.classify('Learn C++ or A+B').rationale['primary_risk_reason']['keyword_matches'] == ['A+B', 'C++']
