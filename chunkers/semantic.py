import sys, os
sys.path.append(os.getcwd())
from dotenv import load_dotenv
load_dotenv()

from sentence_transformers import SentenceTransformer
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
from app.database import SessionLocal
from chunkers.common import load_subset_docs, get_or_create_document, clear_strategy, save_chunks

STRATEGY = "semantic"

def main():
    db = SessionLocal()
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    hf_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    splitter = SemanticChunker(hf_embeddings)

    clear_strategy(db, STRATEGY)
    docs = load_subset_docs()
    for doc_data in docs:
        document = get_or_create_document(db, doc_data)
        chunks_text = splitter.split_text(doc_data["text"])
        save_chunks(db, document, STRATEGY, chunks_text, embedding_model)
        print(f"{doc_data['paper_id']}: {len(chunks_text)} chunks ({STRATEGY})")

    db.close()
    print("Done.")

if __name__ == "__main__":
    main()