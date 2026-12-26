# Architecture and operating boundaries

The example has two fictional collection branches, Atlas and Birch. Both issue equipment loans under different rules. Three separate decisions matter: which text was reviewed, which text a branch can retrieve, and whether that text answers the requested policy field.

## Publishing a snapshot

```mermaid
flowchart LR
 A[Markdown / HTML / text] --> B[Parse headings and paragraphs]
 C[Trusted catalogue] --> B
 B --> D[Version and digest check]
 D --> E[LangChain documents]
 E --> F[MiniLM mean pooling]
 F --> G[(Atomic SQLite snapshot)]
```

The catalogue keys revisions by branch and document family. Only the highest supplied revision is eligible. A heading is the chunk boundary. Its complete reviewed paragraph is one policy statement, capped at 700 characters. Source file, heading, revision, branch and stable citation ID travel with the text. An unpublished appendix is excluded. Changed text under an approved heading suspends the rebuild until the editor reviews the new text and updates its digest. Digests detect drift relative to the trusted catalogue. An actor who can rewrite the catalogue is inside the trust boundary.

Rebuilding computes all vectors before replacing the snapshot in one transaction. Invalid input leaves the last committed version usable. The tests cover repeated ingestion, explicit revision replacement and an unapproved edit. This design handles the supplied heading formats. Scanned PDFs, tables and arbitrary office layouts would require additional parsers and chunking evaluations.

## Serving one question

```mermaid
flowchart TD
 Q[Question and trusted branch] --> R{Recognized field and wording?}
 R -->|no| A[Clarify or abstain]
 R -->|yes| S[Load scoped snapshot]
 S --> H[FAISS and BM25]
 H --> K[Rerank top candidates]
 K --> C{Field retrieved?}
 C -->|no| T[One expanded query per missing field]
 C -->|yes| F[Check sibling sections]
 T --> F
 F -->|missing| A
 F -->|conflict| J[Persist review ticket]
 J -->|reviewer selects / query repeated| V[Revalidate source version]
 F -->|supported| L[Constrained Qwen decoding]
 L --> V
 V -->|supported| O[Structured response with citations]
 V -->|unsupported| A
```

**Vectors.** MiniLM encodes the heading and text. Attention-mask mean pooling gives one L2-normalized 384-dimensional vector. SQLite stores its float32 bytes with metadata. A per-request FAISS IndexFlatIP is built solely from current rows for the trusted scope. Exact inner product implements cosine ranking on normalized vectors. A small corpus makes rebuilding inexpensive and prevents stale index caches. For a larger corpus a persistent per-scope index with an atomic generation switch would be preferable.

**Retrieval.** The hybrid uses reciprocal rank fusion of dense and BM25 ranks, then reranks the six best candidates using dense similarity, fusion score and heading overlap. It sends at most three initial hits onward. If the requested field is missing, one expanded search combines its label and the original question. Once a field is found, the workflow inspects every current scoped sibling with that field before composing. Different sentence texts trigger a conservative conflict review, including semantically equivalent rewrites.

**Context and generation.** The route uses a finite field vocabulary and reviewed wording. This explicitly trades paraphrase coverage for predictable behavior. For each requested field the model receives up to two eligible passages and at most one distractor. A greedy local Qwen forward pass selects each token from legal source-sentence prefixes and the abstention phrase. Pydantic defines the reply structure. Issued citations use exact approved text and field identity. Multiple field answers are joined only when every required field is supported. Long-form synthesis and entailment judging are outside this design.

**Agent workflow.** LangGraph runs four state nodes with conditional termination. Retrieval retry is bounded inside its node. The model has no tool calls. The reviewer can resolve an eligible option from a scoped SQLite ticket. Repeating the question resumes the business process from the current evidence. This is application-level persistence, with no LangGraph checkpointer or autonomous planning loop.

## Trust, monitoring and scale

The CLI caller controls the branch and is assumed to be a trusted local operator. The SQL filter precedes BOTH dense and lexical ranking. The self-contained trace reader deliberately includes both fictional branches for portfolio inspection. A shared service would need authenticated principals, server-assigned scopes, reviewer authorization, access logging and retention policies before it could enforce real account separation.

The tests cover unreviewed content that asks for an unrelated reply, text altered inside an approved heading, a fabricated source answer and a genuine quote from the wrong field. No document text can invoke an external tool. The scope guard is a limited English parser. Negation, complex conditions, malicious trusted editors and all forms of prompt injection have not been comprehensively evaluated.

Each evaluation trace records the decision path, local input/output tokens, latency, retrieved source IDs and issued quotes. A deployed service would need retention controls and redacted instrumentation. Caching, a portable generator backend, OCR and a judge calibrated against human ratings are proposed improvements.

**Component references.** [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [Local Qwen weights](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit) · [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview). Model revisions are pinned in the downloader. Weights are fetched separately.
