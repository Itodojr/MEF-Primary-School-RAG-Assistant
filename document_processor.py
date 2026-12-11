
import pymupdf
import json
import requests
import hashlib

from pathlib import Path
from datetime import datetime, timezone


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

DOCUMENTS_FOLDER = Path("documents")
DATA_FOLDER = Path("data")

DATA_FOLDER.mkdir(exist_ok=True)

EXTRACTED_FILE = DATA_FOLDER / "extracted_pages.json"
REPORT_FILE = DATA_FOLDER / "extraction_report.json"

# Official MEF document sources
DOCUMENT_SOURCES = [
    {
        "title": "MEF Primary School Parent Handbook 2025-2026",
        "filename": "parent_handbook.pdf",
        "url": (
            "https://www.mefis.k12.tr/istanbul/downloads/"
            "mef-is-parent-handbook-ps-2025-2026.pdf"
        ),
        "category": "school_policies",
        "grade": "Primary School"
    },
    {
        "title": "MEF Grade 3 Curriculum Guide 2025-2026",
        "filename": "grade3_curriculum.pdf",
        "url": (
            "https://www.mefis.k12.tr/istanbul/downloads/"
            "mef-is-grade-3-curriculum-guide-2025-2026.pdf"
        ),
        "category": "curriculum",
        "grade": "Grade 3"
    },
    {
        "title": "MEF Grade 4 Curriculum Guide 2025-2026",
        "filename": "grade4_curriculum.pdf",
        "url": (
            "https://www.mefis.k12.tr/istanbul/downloads/"
            "mef-is-grade-4-curriculum-guide-2025-2026.pdf"
        ),
        "category": "curriculum",
        "grade": "Grade 4"
    }
]


# --------------------------------------------------
# 2. DOWNLOAD OFFICIAL PDF DOCUMENTS
# --------------------------------------------------

def download_documents():

    DOCUMENTS_FOLDER.mkdir(exist_ok=True)

    downloaded_documents = []

    for source in DOCUMENT_SOURCES:

        pdf_path = DOCUMENTS_FOLDER / source["filename"]

        print(f"\nDownloading: {source['title']}")

        response = requests.get(
            source["url"],
            timeout=60,
            headers={"User-Agent": "MEF-RAG-Research-Project/1.0"}
        )

        response.raise_for_status()

        # Confirm that the response contains a PDF
        if not response.content.startswith(b"%PDF"):
            raise ValueError(
                f"The downloaded file is not a valid PDF: "
                f"{source['filename']}"
            )

        pdf_path.write_bytes(response.content)

        # Calculate a checksum for document integrity
        checksum = hashlib.sha256(response.content).hexdigest()

        document_info = source.copy()
        document_info["downloaded_at"] = (
            datetime.now(timezone.utc).isoformat()
        )
        document_info["sha256"] = checksum
        document_info["file_size_bytes"] = len(response.content)

        downloaded_documents.append(document_info)

        print(f"Saved: {pdf_path}")
        print(f"File size: {len(response.content):,} bytes")

    return downloaded_documents


# --------------------------------------------------
# 3. EXTRACT TEXT PAGE BY PAGE
# --------------------------------------------------

def extract_documents(document_sources):

    all_pages = []
    extraction_report = []

    for source in document_sources:

        pdf_path = DOCUMENTS_FOLDER / source["filename"]

        print(f"\nExtracting: {source['title']}")

        pdf = pymupdf.open(pdf_path)

        total_pages = len(pdf)
        pages_with_text = 0
        empty_pages = []
        total_characters = 0

        for page_index, page in enumerate(pdf):

            text = page.get_text("text").strip()

            if text:
                pages_with_text += 1
                total_characters += len(text)
            else:
                empty_pages.append(page_index + 1)

            all_pages.append({
                "document_title": source["title"],
                "filename": source["filename"],
                "source_url": source["url"],
                "category": source["category"],
                "grade": source["grade"],
                "page_number": page_index + 1,
                "text": text
            })

        pdf.close()

        extraction_report.append({
            "document_title": source["title"],
            "filename": source["filename"],
            "source_url": source["url"],
            "downloaded_at": source["downloaded_at"],
            "sha256": source["sha256"],
            "total_pages": total_pages,
            "pages_with_text": pages_with_text,
            "pages_without_text": empty_pages,
            "total_characters": total_characters,
            "extraction_status": (
                "completed" if pages_with_text > 0 else "needs_review"
            )
        })

        print(f"Total pages: {total_pages}")
        print(f"Pages with text: {pages_with_text}")
        print(f"Pages without text: {len(empty_pages)}")

    return all_pages, extraction_report


# --------------------------------------------------
# 4. SAVE STRUCTURED DATA AND REPORT
# --------------------------------------------------

def save_results(pages, report):

    with open(EXTRACTED_FILE, "w", encoding="utf-8") as file:
        json.dump(
            pages,
            file,
            ensure_ascii=False,
            indent=4
        )

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n--------------------------------")
    print("DOCUMENT PROCESSING COMPLETED")
    print("--------------------------------")

    print(f"Extracted pages: {len(pages)}")
    print(f"Extracted data: {EXTRACTED_FILE}")
    print(f"Validation report: {REPORT_FILE}")


# --------------------------------------------------
# 5. MAIN PROGRAM
# --------------------------------------------------

def main():

    print("MEF PRIMARY SCHOOL DOCUMENT PROCESSOR")
    print("-------------------------------------")

    downloaded_documents = download_documents()

    pages, report = extract_documents(downloaded_documents)

    save_results(pages, report)


if __name__ == "__main__":
    main()
