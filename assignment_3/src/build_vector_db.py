import json
import os
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "../data/contract_data.json")
DB_PATH = os.path.join(BASE_DIR, "../chroma_db")


def build_database():
    print("1. Loading Embedding Model (English-optimized)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print("2. Reading contract data...")
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    documents = []
    for item in data:
        metadata = {
            "clause_id": item["clause_id"],
            "intent": item["intent"],
            "entities": json.dumps(item.get("entities", []), ensure_ascii=False)
        }
        doc = Document(page_content=item["text"], metadata=metadata)
        documents.append(doc)
        
    print(f"3. Building Vector Database for {len(documents)} clauses...")
    if os.path.exists(DB_PATH):
        print("   Found existing DB, overwriting...")
        
    vector_store = Chroma.from_documents(
        documents=documents, 
        embedding=embeddings, 
        persist_directory=DB_PATH
    )
    
    print(" Done! Vector Database saved to:", DB_PATH)

if __name__ == "__main__":
    build_database()