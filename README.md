<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/em-lockup.png">
  <img src="docs/em-lockup-light.png" alt="Elen Medem" width="270">
</picture>

# Intelligent Knowledge Systems
## RAG Architecture & AI Evaluation

**Elen Medem · Knowledge Architecture & LLM Evaluation**

I defined three requirements for this handbook assistant. An answer must cite a passage that addresses the question. Conflicting policies go to a human reviewer. When the evidence is insufficient, the assistant abstains.

An employee asks how long to keep inspection photographs. Two current handbook sections give different answers. This local assistant returns both passages and opens a review. For an ordinary question, it generates a cited answer from the current handbook for the selected branch.

[Explore the recorded queries](docs/evidence-desk.html) · [Read the architecture](docs/architecture.md) · [Inspect evaluation results](docs/evaluation.md) · [Presentation (PDF)](presentation/Intelligent-Knowledge-Systems.pdf) · [Editable slides](presentation/Intelligent-Knowledge-Systems.pptx)

![Recorded evidence desk showing a question, cited passages and the graph trace.](docs/evidence-desk.png)

The **evidence desk** is a downloadable, self-contained HTML reader for actual model outputs. Use the **Download raw file** button on GitHub and open the HTML file in a browser. To ask a new question, use the console below.

## A result worth inspecting

In the first run, the question “How long does equipment repair take?” received a genuine quote about an equipment **loan**. Checking quote fidelity alone missed the error. A narrower scope check addressed the unsupported qualifier. On the same 30 synthetic questions, exact outcomes improved from **25 to 28**. Two ordinary paraphrases still led to abstention. [Before and after](docs/evaluation.md)

## Run locally

Tested with Python 3.11.9 on Apple Silicon, macOS 15.5. MLX uses the local GPU. Allow about 400 MB for model files plus environment space. Initial setup downloads packages and pinned public model files. Subsequent queries and evaluation work offline. No API credentials are required.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python download_models.py
export HF_HUB_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
python cli.py index
python cli.py ask atlas "How long can I borrow equipment?"
python cli.py ask atlas "How long should inspection images be kept?"
python -m pytest -q
python evaluate.py --out evaluation/reproduction
```

The first answer quotes **fourteen calendar days** and identifies the section in atlas-loan-v2.md. The second returns a review ID. A local reviewer can select a source with `python cli.py resolve atlas REVIEW_ID 'atlas/photo@1#image_retention'` and repeat the same question. A changed conflict creates a different ticket.

## Engineering decisions

- **Indexing.** Parse Markdown, structured plain text and HTML into heading-level LangChain documents. A trusted catalogue supplies scope, revision and reviewed sections. Publish a complete SQLite snapshot in one transaction.
- **Retrieval.** Embed the scoped passages with MiniLM. Compare FAISS dense retrieval, BM25 and a hybrid ranker. A field-level retry and sibling-source check guard against overlooking a conflicting passage.
- **Generation.** LangGraph routes requests to retrieval, review or local Qwen generation. Token-constrained decoding produces a source sentence or abstention. The verifier checks the selected policy field before assembling a structured answer.
- **Evaluation.** Inspect the gold source IDs, per-question rankings, generated citations, graph path and model-token counts. [Questions](evaluation/questions.json) · [Raw traces](evaluation/run/traces.json) · [Test receipt](evaluation/test-run.txt)

## Evaluation design and project ownership

I specified the failure cases, required measurable outcomes and reserved the architecture and acceptance rules for joint review. Codex selected and integrated the local stack, wrote the synthetic corpus and tests, diagnosed the scope error and recorded the runs. The revised development run matched **28/30** expected outcomes. **23/23 emitted citations** matched their expected source and text. **16 automated checks** passed. Independent owner evaluation on unseen questions remains open. [Evaluation and limits](docs/evaluation.md) · [Owner review sheet](docs/owner-review.md)

[Model and dependency notices](docs/third-party.md)

© 2026 Elen Medem. Original portfolio materials. Third-party components retain their respective licences.
