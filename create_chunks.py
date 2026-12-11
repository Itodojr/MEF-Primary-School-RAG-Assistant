
import json
import re
from pathlib import Path


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_FOLDER = Path("data")

INPUT_FILE = DATA_FOLDER / "extracted_pages.json"
OUTPUT_FILE = DATA_FOLDER / "document_chunks.json"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60


# --------------------------------------------------
# 2. SPLIT TEXT INTO WORD-BASED CHUNKS
# --------------------------------------------------

def split_into_chunks(text):

    words = re.findall(r"\S+", text)

    chunks = []

    start = 0

    while start < len(words):

        end = start + CHUNK_SIZE

        chunk_words = words[start:end]

        chunk_text = " ".join(chunk_words)

        if chunk_text.strip():
            chunks.append(chunk_text)

        if end >= len(words):
            break

        start = end - CHUNK_OVERLAP

    return chunks


# --------------------------------------------------
# 3. PROCESS EXTRACTED PAGES
# --------------------------------------------------

def create_document_chunks():

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        pages = json.load(file)

    all_chunks = []

    for page in pages:

        page_text = page["text"]

        if not page_text.strip():
            continue

        page_chunks = split_into_chunks(page_text)

        for chunk_number, chunk_text in enumerate(
            page_chunks, start=1
        ):

            chunk = {
                "chunk_id": (
                    f"{page['filename']}_"
                    f"page_{page['page_number']}_"
                    f"chunk_{chunk_number}"
                ),
                "document_title": page["document_title"],
                "filename": page["filename"],
                "source_url": page["source_url"],
                "category": page["category"],
                "grade": page["grade"],
                "page_number": page["page_number"],
                "chunk_number": chunk_number,
                "text": chunk_text,
                "word_count": len(chunk_text.split())
            }

            all_chunks.append(chunk)

    return all_chunks


# --------------------------------------------------
# 4. SAVE CHUNKS
# --------------------------------------------------

def main():

    print("MEF DOCUMENT CHUNKING")
    print("---------------------")

    chunks = create_document_chunks()

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"\nTotal chunks created: {len(chunks)}")
    print(f"Output file: {OUTPUT_FILE}")

    print("\nChunks by document:")

    document_counts = {}

    for chunk in chunks:
        title = chunk["document_title"]
        document_counts[title] = (
            document_counts.get(title, 0) + 1
        )

    for title, count in document_counts.items():
        print(f"{title}: {count} chunks")

    print("\nChunking completed successfully.")


if __name__ == "__main__":
    main()
