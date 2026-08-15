import json
import os
from app.models import Document, ExperimentChunk
# just a helper file for the chunking experiments
CORPUS_DIR = "data/pdf/arxiv/corpus"


def load_subset_docs():
    with open("data/subset_doc_ids.json", "r", encoding="utf-8") as f:
        subset_doc_ids = json.load(f)

    docs = []
    for doc_id in subset_doc_ids:
        filepath = os.path.join(CORPUS_DIR, f"{doc_id}.json")
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                doc_data = json.load(f)
            full_text = "\n\n".join(s["text"] for s in doc_data.get("sections", []))
            docs.append({
                "paper_id": doc_data["id"],
                "title": doc_data["title"],
                "text": full_text,
                "abstract": doc_data.get("abstract"),
                "category": doc_data.get("categories"),
            })
        except FileNotFoundError:
            print(f"File not found for {doc_id}, skipping.")
            continue
    return docs


def get_or_create_document(db, doc_data):
    existing = db.query(Document).filter(Document.paper_id == doc_data["paper_id"]).first()
    if existing:
        return existing
    categories = doc_data.get("category")
    category_str = ", ".join(categories) if isinstance(categories, list) else categories
    new_doc = Document(
        paper_id=doc_data["paper_id"],
        title=doc_data["title"],
        category=category_str,
        abstract=doc_data.get("abstract"),
    )
    db.add(new_doc)
    db.flush()
    return new_doc


def clear_strategy(db, strategy):
    """Re-runnable: wipes old chunks for this strategy before re-chunking."""
    db.query(ExperimentChunk).filter(ExperimentChunk.strategy == strategy).delete()
    db.commit()


def save_chunks(db, document, strategy, chunks_text, embedding_model):
    for idx, text in enumerate(chunks_text):
        vector = embedding_model.encode(text).tolist()
        chunk = ExperimentChunk(
            document_id=document.id,
            strategy=strategy,
            chunk_index=idx,
            text=text,
            embedding=vector,
        )
        db.add(chunk)
    db.commit()