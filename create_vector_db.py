
import json
import chromadb

from pathlib import Path
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_FOLDER = Path("data")
VECTOR_DB_FOLDER = Path("vector_db")

INPUT_FILE = DATA_FOLDER / "document_chunks.json"

MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "mef_primary_school"


# --------------------------------------------------
# 2. LOAD DOCUMENT CHUNKS
# --------------------------------------------------

def load_chunks():

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print(f"Loaded {len(chunks)} document chunks.")

    return chunks


# --------------------------------------------------
# 3. LOAD THE EMBEDDING MODEL
# --------------------------------------------------

def load_embedding_model():

    print(f"\nLoading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded successfully.")

    return model


# --------------------------------------------------
# 4. CREATE EMBEDDINGS
# --------------------------------------------------

def create_embeddings(chunks, model):

    texts = [chunk["text"] for chunk in chunks]

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    print("Embeddings generated successfully.")

    print("Embedding dimensions:", embeddings.shape[1])

    return embeddings


# --------------------------------------------------
# 5. STORE EMBEDDINGS IN CHROMADB
# --------------------------------------------------

def store_in_chromadb(chunks, embeddings):

    VECTOR_DB_FOLDER.mkdir(exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_FOLDER)
    )

    # Recreate the collection to avoid duplicate records
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    ids = []
    documents = []
    metadatas = []

    for chunk in chunks:

        ids.append(chunk["chunk_id"])
        documents.append(chunk["text"])

        metadatas.append({
            "document_title": chunk["document_title"],
            "filename": chunk["filename"],
            "source_url": chunk["source_url"],
            "category": chunk["category"],
            "grade": chunk["grade"],
            "page_number": chunk["page_number"],
            "chunk_number": chunk["chunk_number"],
            "word_count": chunk["word_count"]
        })

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    print("\nEmbeddings stored in ChromaDB.")
    print("Collection name:", COLLECTION_NAME)
    print("Stored records:", collection.count())

    return collection


# --------------------------------------------------
# 6. VERIFY THE VECTOR DATABASE
# --------------------------------------------------

def verify_database(collection):

    print("\nVerifying vector database...")

    results = collection.get(
        limit=3,
        include=["documents", "metadatas"]
    )

    print("Verification records:", len(results["ids"]))

    for index, chunk_id in enumerate(results["ids"]):

        metadata = results["metadatas"][index]

        print(f"\nRecord {index + 1}")
        print("ID:", chunk_id)
        print("Document:", metadata["document_title"])
        print("Page:", metadata["page_number"])


# --------------------------------------------------
# 7. MAIN PROGRAM
# --------------------------------------------------

def main():

    print("MEF PRIMARY SCHOOL VECTOR DATABASE")
    print("----------------------------------")

    chunks = load_chunks()

    model = load_embedding_model()

    embeddings = create_embeddings(chunks, model)

    collection = store_in_chromadb(
        chunks,
        embeddings
    )

    verify_database(collection)

    print("\n----------------------------------")
    print("VECTOR DATABASE CREATED SUCCESSFULLY")
    print("----------------------------------")


if __name__ == "__main__":
    main()
