"""Versioned ingestion and tenant-scoped retrieval for the synthetic handbook."""

import hashlib
import json
import re
import sqlite3
from pathlib import Path

import faiss
import numpy as np
import onnxruntime as ort
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def terms(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def sections(path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".html":
        soup = BeautifulSoup(text, "html.parser")
        article = soup.find("article")
        blocks = [
            (e.name, e.get_text(" ", strip=True)) for e in article.find_all(["h2", "p"])
        ]
    elif path.suffix in {".txt", ".md"}:
        blocks = [
            ("h2", line[3:].strip()) if line.startswith("## ") else ("p", line.strip())
            for line in text.splitlines()
            if line.strip()
        ]
    else:
        raise ValueError("Unsupported document format")
    result = {}
    heading = None
    for kind, value in blocks:
        if kind == "h2":
            if value in result:
                raise ValueError("Duplicate section")
            heading = value
            result[heading] = []
        elif heading:
            result[heading].append(value)
    return {key: " ".join(values) for key, values in result.items()}


def load_documents(corpus):
    catalog = json.loads((corpus / "catalog.json").read_text())
    current = {}
    seen = set()
    for item in catalog:
        key = item["scope"], item["doc"]
        revision = item["version"]
        if (key, revision) in seen or revision < 1:
            raise ValueError("Invalid version registry")
        seen.add((key, revision))
        if key not in current or revision > current[key]["version"]:
            current[key] = item
    docs = []
    for item in current.values():
        path = (corpus / item["file"]).resolve()
        if path.parent != corpus.resolve():
            raise ValueError("Document outside the corpus")
        parsed = sections(path)
        for heading, facet in item["sections"].items():
            text = parsed[heading]
            if (
                not text
                or len(text) > 700
                or digest(text) != item["approved_text"][heading]
            ):
                raise ValueError("Section needs editorial review")
            key = f"{item['scope']}/{item['doc']}@{item['version']}#{facet}"
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "key": key,
                        "scope": item["scope"],
                        "heading": heading,
                        "facet": facet,
                        "file": item["file"],
                        "version": item["version"],
                    },
                )
            )
    return docs


class Encoder:
    def __init__(self, models):
        self.tokenizer = Tokenizer.from_file(str(models / "encoder/tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 2
        settings.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(models / "encoder/onnx/model.onnx"),
            sess_options=settings,
            providers=["CPUExecutionProvider"],
        )

    def encode(self, texts):
        encoded = self.tokenizer.encode_batch(texts)
        arrays = {
            name: np.array([getattr(e, attr) for e in encoded], dtype=np.int64)
            for name, attr in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        }
        output = self.session.run(None, arrays)[0]
        mask = arrays["attention_mask"][:, :, None]
        pooled = (output * mask).sum(axis=1) / mask.sum(axis=1)
        vectors = np.ascontiguousarray(pooled, dtype=np.float32)
        faiss.normalize_L2(vectors)
        return vectors


def rebuild(db, corpus, encoder):
    docs = load_documents(corpus)
    if not docs:
        raise ValueError("No approved sections")
    vectors = encoder.encode(
        [d.metadata["heading"] + ". " + d.page_content for d in docs]
    )
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS chunks
            (scope TEXT, id TEXT PRIMARY KEY, payload TEXT NOT NULL, vector BLOB NOT NULL)""")
        db.execute("DELETE FROM chunks")
        db.executemany(
            "INSERT INTO chunks VALUES (?,?,?,?)",
            [
                (
                    d.metadata["scope"],
                    d.metadata["key"],
                    json.dumps({**d.metadata, "text": d.page_content}),
                    v.tobytes(),
                )
                for d, v in zip(docs, vectors)
            ],
        )
    return len(docs)


class ScopeIndex:
    def __init__(self, db, scope, encoder):
        rows = db.execute(
            "SELECT payload, vector FROM chunks WHERE scope=? ORDER BY id", (scope,)
        ).fetchall()
        self.encoder = encoder
        self.docs = [json.loads(row[0]) for row in rows]
        if not rows:
            return
        vectors = np.stack([np.frombuffer(row[1], dtype=np.float32) for row in rows])
        self.flat = faiss.IndexFlatIP(vectors.shape[1])
        self.flat.add(vectors)
        self.bm25 = BM25Okapi(
            [terms(d["heading"] + " " + d["text"]) for d in self.docs]
        )

    def search(self, question, mode="hybrid", k=3):
        if not self.docs:
            return []
        distances, indexes = self.flat.search(
            self.encoder.encode([question]), len(self.docs)
        )
        dense = indexes[0].tolist()
        scores = self.bm25.get_scores(terms(question))
        lexical = sorted(range(len(self.docs)), key=lambda i: (-scores[i], i))
        if mode == "semantic":
            ordered = dense
        elif mode == "lexical":
            ordered = lexical
        else:
            fused = {
                i: 1 / (12 + dense.index(i)) + 1 / (12 + lexical.index(i))
                for i in dense
            }
            similarities = dict(zip(dense, distances[0].tolist()))
            # Rerank the fused shortlist using exact heading overlap and dense similarity.
            shortlist = sorted(dense, key=lambda i: -fused[i])[:6]
            words = set(terms(question))

            def final_score(i):
                heading = set(terms(self.docs[i]["heading"]))
                return (
                    4 * fused[i]
                    + similarities[i]
                    + 0.15 * len(words & heading) / len(heading)
                )

            ordered = sorted(shortlist, key=lambda i: -final_score(i))
        return [self.docs[i] for i in ordered[:k]]
