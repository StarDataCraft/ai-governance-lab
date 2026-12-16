# Evidence audit

On the 36 hand-written boundary and variant cases in tests/test_evidence.py,
the previous PR revision (24e5d9b) failed 19 cases. Sixteen of those exposed
embedded words in category or dimension rules. With whole-word matching and
the explicit variant table, all 36 passed, as did the five existing tests.
These are targeted regressions rather than a random sample of applications.

On the separate 25 descriptions in benchmark_ai_governance.json the primary
category, three dimension levels and primary keyword list were unchanged in
all cases. Only case_03 and case_21 had direct category hits. The engine
abstained on 23/25 cases. Label coverage remains a major limitation. The
benchmark uses different labels, so we do not report classification accuracy.

To reproduce the comparison from the repository root with PyYAML and pytest,
run these commands in a clean checkout. The temporary folder contains a copy
of the earlier package with today's tests.

```bash
python -m pytest -q
baseline=$(mktemp -d)
git archive 24e5d9ba04188c762fafd46fba4e261cd4454b5b risk_engine benchmark_ai_governance.json | tar -x -C "$baseline"
cp -r tests "$baseline/"
cp scripts/evidence_snapshot.py "$baseline/"
(cd "$baseline" && python -m pytest -q)
(cd "$baseline" && python evidence_snapshot.py) > "$baseline/before.json"
python -m scripts.evidence_snapshot > "$baseline/after.json"
diff -u "$baseline/before.json" "$baseline/after.json"
```

The earlier checkout should fail the new regression tests. The final diff
should be empty for the 25 archived descriptions.
