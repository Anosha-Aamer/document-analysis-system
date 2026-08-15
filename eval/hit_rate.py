import sys, os
sys.path.append(os.getcwd())
import json
from dotenv import load_dotenv
load_dotenv()

from sentence_transformers import SentenceTransformer
from app.database import SessionLocal
from app.models import Document, ExperimentChunk

TOP_K_VALUES = [3, 5]
STRATEGIES = ["fixed", "fixed_overlap", "semantic"]


def load_eval_queries():
    with open("data/pdf/arxiv/queries.json", "r", encoding="utf-8") as f:
        queries = json.load(f)
    with open("data/pdf/arxiv/qrels.json", "r", encoding="utf-8") as f:
        qrels = json.load(f)
    with open("data/subset_doc_ids.json", "r", encoding="utf-8") as f:
        subset_doc_ids = set(json.load(f))

    eval_set = []
    for qid, qinfo in qrels.items():
        doc_id = qinfo["doc_id"]
        if doc_id in subset_doc_ids and qid in queries:
            eval_set.append({
                "query_id": qid,
                "query_text": queries[qid]["query"],
                "gold_doc_id": doc_id,
            })
    return eval_set


def evaluate_strategy(db, embedding_model, strategy, eval_queries, k):
    hits = 0
    total = len(eval_queries)

    for item in eval_queries:
        query_vector = embedding_model.encode(item["query_text"]).tolist()

        results = (
            db.query(ExperimentChunk)
            .filter(ExperimentChunk.strategy == strategy)
            .order_by(ExperimentChunk.embedding.cosine_distance(query_vector))
            .limit(k)
            .all()
        )

        retrieved_paper_ids = {r.document.paper_id for r in results}
        if item["gold_doc_id"] in retrieved_paper_ids:
            hits += 1

    hit_rate = hits / total if total else 0
    return hit_rate, hits, total


def main():
    db = SessionLocal()
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    eval_queries = load_eval_queries()
    print(f"Evaluating on {len(eval_queries)} queries (subset-matched)\n")

    report_lines = ["| Strategy | Top-K | Hit Rate | Hits/Total |", "|---|---|---|---|"]

    for strategy in STRATEGIES:
        for k in TOP_K_VALUES:
            hit_rate, hits, total = evaluate_strategy(db, embedding_model, strategy, eval_queries, k)
            print(f"{strategy} @ top-{k}: hit rate = {hit_rate:.3f} ({hits}/{total})")
            report_lines.append(f"| {strategy} | {k} | {hit_rate:.3f} | {hits}/{total} |")

    db.close()

    with open("report/hit_rate_results.md", "w", encoding="utf-8") as f:
        f.write("# Retrieval Hit Rate Results\n\n")
        f.write("\n".join(report_lines))
    print("\nSaved results table to report/hit_rate_results.md")


if __name__ == "__main__":
    main()