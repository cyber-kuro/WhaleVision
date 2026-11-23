# 🐋 Phase 4 — Final Evaluation, QA & Release

## Goal

Turn the working experiment into a defensible, reproducible class project and ship a stable repository.

---

# Dev 1 — PM + Results + Release

- [ ] Build final comparison table.
- [ ] Create final confusion matrix.
- [ ] Create final precision/recall/F1 figure or table.
- [ ] Summarize anomaly-only vs combined results.
- [ ] Write limitations.
- [ ] Write error-analysis summary.
- [ ] Update README with final run instructions.
- [ ] Verify experiment log.
- [ ] Coordinate final `dev` test.
- [ ] Open `dev → main` release PR only after QA passes.

---

# Dev 2 — Statistical Method Finalization

- [ ] Verify anomaly detector can reproduce the chosen result.
- [ ] Add final parameter documentation.
- [ ] Add final candidate visualization.
- [ ] Document known failure cases.
- [ ] Confirm candidate schema documentation.
- [ ] Review final claims about the anomaly detector.

---

# Dev 3 — Data Finalization

- [ ] Finalize `data/README.md`.
- [ ] Finalize split manifest/documentation.
- [ ] Verify no private/huge data were committed.
- [ ] Verify reproducible data folder expectations.
- [ ] Add final dataset statistics.
- [ ] Review final claims about data and preprocessing.

---

# All-Member QA

From a fresh clone of `dev`:

- [ ] Create environment.
- [ ] Install requirements.
- [ ] Run `python -m pytest -v`.
- [ ] Run preprocessing smoke command.
- [ ] Run anomaly detection smoke command.
- [ ] Run model inference smoke command.
- [ ] Run one integrated inference example.
- [ ] Confirm output files are created.
- [ ] Confirm README instructions are accurate.
- [ ] Review at least one teammate PR.

---

# Final Deliverables

Minimum:
- [ ] source code;
- [ ] tests;
- [ ] dataset documentation;
- [ ] architecture documentation;
- [ ] baseline anomaly result;
- [ ] CNN result;
- [ ] transfer-learning result if time permits;
- [ ] combined pipeline result;
- [ ] precision/recall/F1;
- [ ] confusion matrix;
- [ ] training curves;
- [ ] example detections/crops;
- [ ] failure cases;
- [ ] final report/presentation material;
- [ ] stable `main` branch.

---

# Ship Rule

Only after all required QA passes:

```text
dev → main
```

Suggested release PR title:

```text
Final Release — WhaleVision End-to-End Pipeline
```
