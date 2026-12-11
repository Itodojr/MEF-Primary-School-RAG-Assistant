# MEF Primary School RAG Assistant

An English-language Retrieval-Augmented Generation (RAG) assistant for
parents of MEF International School Primary School students.

The assistant answers questions using three supplied official MEF
documents from the **2025--2026 academic year**. It retrieves relevant
passages, generates answers with a locally hosted LLM, and provides
source-document and PDF-page citations.

> **Important scope note:** The knowledge base reflects the supplied
> 2025--2026 documents. It should not be treated as confirmation of
> current or future school policies, schedules, fees, or curriculum.

## Features

-   PDF text extraction with page-level tracking
-   Text chunking with document and page metadata
-   Sentence-transformer embeddings
-   Persistent ChromaDB vector storage
-   Hybrid retrieval using semantic search and BM25
-   Reciprocal Rank Fusion (RRF)
-   Local answer generation using Ollama and `llama3.2:3b`
-   Source document and PDF-page citations
-   Streamlit chat interface
-   Retrieval diagnostics and a preliminary evaluation script

## Source documents

The project uses these official MEF documents:

1.  [Primary School Parent Handbook
    2025--2026](https://www.mefis.k12.tr/istanbul/downloads/mef-is-parent-handbook-ps-2025-2026.pdf)
2.  [Grade 3 Curriculum Guide
    2025--2026](https://www.mefis.k12.tr/istanbul/downloads/mef-is-grade-3-curriculum-guide-2025-2026.pdf)
3.  [Grade 4 Curriculum Guide
    2025--2026](https://www.mefis.k12.tr/istanbul/downloads/mef-is-grade-4-curriculum-guide-2025-2026.pdf)

The PDFs, extracted data, vector database, and virtual environment are
excluded from Git tracking. Run the preparation steps below to recreate
the local data.

## Technology

-   Python 3.11
-   Streamlit
-   Ollama (`llama3.2:3b`)
-   Sentence Transformers (`all-MiniLM-L6-v2`)
-   ChromaDB
-   PyMuPDF
-   `rank-bm25`

## Project files

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `app.py`                            Streamlit user interface

  `document_processor.py`             Downloads, validates, and extracts
                                      source PDFs

  `create_chunks.py`                  Creates overlapping text chunks
                                      with metadata

  `create_vector_db.py`               Embeds chunks and builds the
                                      ChromaDB collection

  `rag_assistant_llm.py`              Retrieval, evidence selection,
                                      answer generation, and citations

  `test_retrieval.py`                 Retrieval diagnostic tests

  `evaluate_rag.py`                   Preliminary answer-evaluation
                                      script

  `requirements.txt`                  Python dependencies

  `.gitignore`                        Excludes local data and environment
                                      files
  -----------------------------------------------------------------------

## Setup on Windows (Command Prompt)

### 1. Clone the repository

``` cmd
git clone https://github.com/Itodojr/MEF-Primary-School-RAG-Assistant.git
cd MEF-Primary-School-RAG-Assistant
```

### 2. Create and activate a virtual environment

``` cmd
py -3.11 -m venv venv
venv\Scripts\activate.bat
```

### 3. Install dependencies

``` cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install and prepare Ollama

Install Ollama from https://ollama.com/ and download the model:

``` cmd
ollama pull llama3.2:3b
```

Make sure the Ollama service is running before launching the assistant.

### 5. Build the local knowledge base

Run these commands from the project folder, with the virtual environment
activated:

``` cmd
python document_processor.py
python create_chunks.py
python create_vector_db.py
```

These steps download the source PDFs, extract page text, create chunks,
and build the persistent vector database.

### 6. Run the assistant

``` cmd
streamlit run app.py
```

Streamlit will print a local address, normally `http://localhost:8501`,
which can be opened in a browser.

## Testing

Run retrieval diagnostics:

``` cmd
python test_retrieval.py
```

Run the preliminary answer evaluation:

``` cmd
python evaluate_rag.py
```

The evaluation script checks a small set of answerable and unanswerable
questions. Its results are screening indicators, not a validated
accuracy score. Citation presence does not by itself prove that every
claim is supported by the cited page.

## Current evaluation snapshot

In the recorded ten-question evaluation:

-   7 tests passed the script's preliminary screening checks.
-   3 tests were flagged for manual review.
-   0 execution errors occurred.

The review cases included transportation information, a specific future
cafeteria menu, and a question about the 2027--2028 curriculum. The
results and limitations should be reported honestly; the screening
result should not be described as proven model accuracy.

## Limitations

-   The current knowledge base contains only three supplied 2025--2026
    MEF documents.
-   It does not automatically update when MEF publishes new documents.
-   The evaluation set is small and requires further manual validation.
-   Retrieval of a related passage does not guarantee that the passage
    supports every part of an answer.
-   Users should confirm missing, ambiguous, or time-sensitive
    information with the school.

## Repository

https://github.com/Itodojr/MEF-Primary-School-RAG-Assistant
