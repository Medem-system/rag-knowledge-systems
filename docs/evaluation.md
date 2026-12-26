# Evaluation record

Thirty hand-labelled synthetic questions exercise a small English policy catalogue. Source IDs and expected routes were specified before the first run. The same questions informed the repair and were scored again. Treat the results as an engineering acceptance set. Generalization to unseen employee questions requires a fresh, owner-authored holdout.

## Retrieval before routing

For the 20 questions with one or more gold sources, the evaluator calls each ranker directly. For each question, precision@3 is hits/3, recall@3 is hits/number of gold sources, and reciprocal rank is the inverse position of the first hit in the top three, or zero. Reported values are unweighted question means. Fields, retries and conflict expansion are excluded from this particular comparison.

| Ranker | Precision@3 | Recall@3 | MRR@3 |
| --- | ---: | ---: | ---: |
| BM25 | 0.400 | 0.950 | 0.833 |
| MiniLM + FAISS | 0.400 | 0.975 | 0.975 |
| Hybrid + rerank | 0.400 | 0.975 | 0.975 |

Semantic and hybrid retrieval tied on this fixture. With mostly one relevant section per question, precision@3 measures how many of the three slots were relevant. It has a different denominator from citation accuracy.

## End-to-end behavior

| Score | Initial | Revised | Interpretation |
| --- | ---: | ---: | --- |
| Exact outcome | 25/30 | 28/30 | Both route and complete gold citation set match |
| Citation accuracy | 21/23 | 23/23 | Issued quote matches the source and its ID belongs to the gold set, including review replies |
| Verbatim faithfulness | 17/17 | 16/16 | Every answered response is assembled from exact active source passages |
| Answer relevance proxy | 15/17 | 16/16 | Answered responses with the expected status and exact gold source set |

**Q27 illustrates the difference.** Initially the repair-duration question received the loan duration. Its citation existed but was irrelevant. Q28 similarly applied the standard policy to a group absent from the source. The revised wording gate abstained in both cases. For Q12, passing the corresponding clause to the model for each requested field restored a two-source answer. Q07 and Q29 remained false abstentions on ordinary paraphrases. They are retained verbatim in the acceptance set.

**Cost and latency.** The recorded revised run used 1,308 prompt tokens and 144 generated tokens. These are local tokenizer counts. Responses that stop before inference contribute zero. Median and nearest-rank p95 latency are in the [run summary](../evaluation/run/summary.json). The timer surrounds a graph invocation, including the scope-specific index and review writes. It excludes loading weights, corpus ingestion and the separate retrieval benchmark. One sequential pass on an Apple M1 cannot establish a production SLA.

**Testing.** The independent automated suite includes a real local generation check, version updates, an injection fixture, tenant isolation, deliberately invalid model outputs and reopening persisted human review. Sixteen checks passed. Another defect surfaced during this suite: the model could decline a passage already selected by a human. The corrected path directly quotes the still-current, validated selection. The review test closes and reopens the database before asking again.

## Reproduce

From the repository root follow the [setup instructions](../README.md). Run `python evaluate.py --out evaluation/reproduction` and compare the semantic fields with [the saved run](../evaluation/run/traces.json). Timings vary. For the initial behavior, apply `patch -p0 < evaluation/baseline/reproduce.patch` in a disposable copy of the project and run the same evaluator. The patch restores the earlier workflow for diagnostic comparison. The acceptance questions and model revisions stay fixed.

[Initial traces](../evaluation/baseline/traces.json) · [Initial summary](../evaluation/baseline/summary.json) · [Gold labels](../evaluation/questions.json) · [Conformance tests](../tests/test_handbook.py)
