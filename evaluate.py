"""Compare TF-IDF, dense and hybrid retrieval on your own PDF.

Usage:
    python evaluate.py --pdf sample.pdf --questions eval/questions.json --k 4

questions.json is a list like:
    [{"question": "What is the refund window?", "answer_contains": "30 days"}]

A retrieved chunk counts as relevant when it contains the answer_contains text
(case-insensitive). The script prints Hit@k and MRR@k for each method as a
Markdown table you can paste straight into the README.
"""

from __future__ import annotations

import argparse
import json

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from retrieval import METHODS, HybridIndex, fastembed_embedder


def load_chunks(pdf_path: str) -> list[str]:
    pages = PyPDFLoader(pdf_path).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return [c.page_content for c in splitter.split_documents(pages)]


def evaluate(index: HybridIndex, questions: list[dict], k: int) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    for method in METHODS:
        hits, reciprocal_ranks = 0, 0.0
        for item in questions:
            target = item["answer_contains"].lower()
            ranked = index.search(item["question"], k=k, method=method)
            for position, (idx, _score) in enumerate(ranked, start=1):
                if target in index.texts[idx].lower():
                    hits += 1
                    reciprocal_ranks += 1.0 / position
                    break
        n = len(questions)
        results[method] = {"hit": hits / n, "mrr": reciprocal_ranks / n}
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()

    with open(args.questions, encoding="utf-8") as f:
        questions = json.load(f)
    if not questions:
        raise SystemExit("questions file is empty")

    chunks = load_chunks(args.pdf)
    index = HybridIndex(chunks, embedder=fastembed_embedder())
    results = evaluate(index, questions, args.k)

    print(f"{len(chunks)} chunks, {len(questions)} questions, k={args.k}\n")
    print(f"| Method | Hit@{args.k} | MRR@{args.k} |")
    print("|---|---|---|")
    for method, r in results.items():
        print(f"| {method} | {r['hit']:.2f} | {r['mrr']:.2f} |")


if __name__ == "__main__":
    main()
