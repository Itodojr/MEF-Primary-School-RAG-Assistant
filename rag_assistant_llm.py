"""
MEF Primary School RAG Assistant
Hybrid retrieval with intent-aware document routing and source-ID-bound citations.
LLM-only answer generation version: all answers are generated from retrieved evidence.
Answers are grounded in official source PDFs with programmatically mapped page citations.

Run from the project folder:
    python rag_assistant.py
"""

import re
from pathlib import Path

import chromadb
import ollama
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# ----------------------------- Configuration -----------------------------

PROJECT_DIR = Path(__file__).resolve().parent
VECTOR_DB_DIR = PROJECT_DIR / "vector_db"

COLLECTION_NAME = "mef_primary_school"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_MODEL_NAME = "llama3.2:3b"

SEMANTIC_CANDIDATES = 44
BM25_CANDIDATES = 44
FINAL_CONTEXT_CHUNKS = 8
GENERATION_EVIDENCE_CHUNKS = 3
RRF_K = 60

OLLAMA_OPTIONS = {"temperature": 0.1, "num_predict": 180, "num_ctx": 4096}

ABSTENTION = (
    "The provided MEF documents do not contain enough information "
    "to answer this question."
)

TOKEN_PATTERN = re.compile(r"\b\w+\b")
TIME_PATTERN = re.compile(
    r"\b(?:\d{1,2}:\d{2}|\d{1,2}\s*(?:a\.?m\.?|p\.?m\.?))\b",
    re.IGNORECASE,
)

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "by", "can", "could", "did", "do", "does", "for", "from", "had",
    "has", "have", "how", "i", "in", "into", "is", "it", "its", "may",
    "might", "of", "on", "or", "our", "please", "should", "the", "their",
    "them", "there", "these", "they", "this", "those", "to", "was", "were",
    "what", "when", "where", "which", "who", "why", "will", "would", "you",
    "your", "me", "we", "about", "tell", "give", "name", "much", "many",
    "school", "student", "students", "child", "children",
}

# Small, explicit synonym groups help common parent questions retrieve the
# wording used in the handbook without pretending that unrelated evidence fits.
QUERY_SYNONYMS = {
    "closing": {"dismissal", "finish", "finishes", "end", "pick-up", "pickup"},
    "close": {"dismissal", "finish", "finishes", "end"},
    "ends": {"dismissal", "finish", "finishes", "end"},
    "ending": {"dismissal", "finish", "finishes", "end"},
    "pickup": {"dismissal", "pick-up"},
    "pick-up": {"dismissal", "pickup"},
    "arrival": {"drop-off", "dropoff", "arrive"},
    "arrive": {"arrival", "drop-off", "dropoff"},
    "dropoff": {"arrival", "drop-off"},
    "drop-off": {"arrival", "dropoff"},
    "principal": {"principal"},
    "cafeteria": {"lunch", "food", "menu", "meal"},
    "served": {"lunch", "food", "menu", "meal"},
    "menu": {"lunch", "food", "meal"},
}


# ----------------------------- Load resources ----------------------------

print("Loading the MEF RAG assistant...")

client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
collection = client.get_collection(name=COLLECTION_NAME)
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

stored = collection.get(include=["documents", "metadatas"])
ALL_IDS = stored["ids"]
ALL_DOCUMENTS = stored["documents"]
ALL_METADATAS = stored["metadatas"]

if not ALL_DOCUMENTS:
    raise RuntimeError("The vector database is empty. Run create_vector_db.py first.")

BM25_CORPUS = [TOKEN_PATTERN.findall((doc or "").lower()) for doc in ALL_DOCUMENTS]
BM25_INDEX = BM25Okapi(BM25_CORPUS)

print(f"Ready. Loaded {len(ALL_DOCUMENTS)} chunks.\n")


# ----------------------------- Query filtering ----------------------------

HANDBOOK_TERMS = (
    "handbook", "arrival", "arrive", "dismissal", "homework", "uniform",
    "attendance", "absence", "parent", "school day", "school hours",
    "early departure", "late", "closing", "close", "finish", "finishes",
    "end of school", "pick-up", "pickup", "cafeteria", "lunch", "menu",
)

MATH_TERMS = (
    "math", "mathematics", "numeracy", "number", "fractions",
    "geometry", "measurement",
)

ENGLISH_TERMS = (
    "english", "reading", "writing", "language", "grammar",
    "vocabulary", "phonics", "ell",
)


def select_filter(question):
    """Route by question intent without letting a grade mention hide handbook evidence."""
    q = question.lower()

    # Parent/policy topics belong to the handbook even when a grade is mentioned.
    if any(term in q for term in HANDBOOK_TERMS):
        return {
            "document_title": "MEF Primary School Parent Handbook 2025-2026"
        }, "Parent Handbook"

    grade_match = re.search(r"\bgrade\s*([34])\b", q)
    if grade_match:
        grade = f"Grade {grade_match.group(1)}"
        return {"grade": grade}, f"{grade} curriculum"

    if any(term in q for term in MATH_TERMS):
        return {
            "document_title": {
                "$in": [
                    "MEF Grade 3 Curriculum Guide 2025-2026",
                    "MEF Grade 4 Curriculum Guide 2025-2026",
                ]
            }
        }, "Grade 3 and Grade 4 curriculum guides"

    if any(term in q for term in ENGLISH_TERMS):
        return {
            "document_title": {
                "$in": [
                    "MEF Grade 3 Curriculum Guide 2025-2026",
                    "MEF Grade 4 Curriculum Guide 2025-2026",
                    "MEF Primary School Parent Handbook 2025-2026",
                ]
            }
        }, "English-related official sources"

    return None, "All official sources"


def eligible_for_filter(metadata, metadata_filter):
    if metadata_filter is None:
        return True
    if "grade" in metadata_filter:
        return metadata.get("grade") == metadata_filter["grade"]
    if "document_title" in metadata_filter:
        title_filter = metadata_filter["document_title"]
        if isinstance(title_filter, dict):
            return metadata.get("document_title") in title_filter.get("$in", [])
        return metadata.get("document_title") == title_filter
    return True


def expanded_query_terms(question):
    """Return meaningful query tokens plus a small set of defined synonyms."""
    original = set(TOKEN_PATTERN.findall(question.lower()))
    terms = {t for t in original if t not in STOP_WORDS and len(t) > 2}
    expanded = set(terms)
    for term in terms:
        expanded.update(QUERY_SYNONYMS.get(term, set()))

    # Curriculum questions often refer to "English" while the guide describes
    # language learning through literacy and communication skills. Expand only
    # when the question explicitly asks about English curriculum content.
    if "english" in terms and any(t in terms for t in {"curriculum", "subject", "topics", "content", "learn"}):
        expanded.update({
            "language", "literacy", "communication", "listening",
            "speaking", "reading", "writing", "skills", "learning"
        })
    return expanded


# ----------------------------- Hybrid retrieval ---------------------------

def retrieve_chunks(question):
    """Retrieve passages using semantic search, BM25, and reciprocal rank fusion."""
    metadata_filter, filter_label = select_filter(question)

    eligible_indices = [
        i for i, metadata in enumerate(ALL_METADATAS)
        if eligible_for_filter(metadata, metadata_filter)
    ]
    if not eligible_indices:
        return [], filter_label

    # Include carefully chosen synonyms in both retrieval channels.
    expanded_terms = expanded_query_terms(question)
    retrieval_query = question
    extra_terms = sorted(expanded_terms - set(TOKEN_PATTERN.findall(question.lower())))
    if extra_terms:
        retrieval_query += " " + " ".join(extra_terms)

    query_embedding = embedding_model.encode(
        [retrieval_query], normalize_embeddings=True
    ).tolist()

    semantic_results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(SEMANTIC_CANDIDATES, len(eligible_indices)),
        where=metadata_filter,
        include=["documents", "metadatas", "distances"],
    )

    semantic_ids = semantic_results["ids"][0]
    semantic_rank = {chunk_id: rank for rank, chunk_id in enumerate(semantic_ids, 1)}

    bm25_query_tokens = TOKEN_PATTERN.findall(retrieval_query.lower())
    bm25_scores = BM25_INDEX.get_scores(bm25_query_tokens)
    ranked_bm25_indices = sorted(
        eligible_indices, key=lambda idx: bm25_scores[idx], reverse=True
    )[:BM25_CANDIDATES]
    bm25_rank = {
        ALL_IDS[idx]: rank for rank, idx in enumerate(ranked_bm25_indices, 1)
    }

    candidate_ids = set(semantic_rank) | set(bm25_rank)
    fused = []
    for chunk_id in candidate_ids:
        score = 0.0
        if chunk_id in semantic_rank:
            score += 1.0 / (RRF_K + semantic_rank[chunk_id])
        if chunk_id in bm25_rank:
            score += 1.0 / (RRF_K + bm25_rank[chunk_id])
        fused.append((chunk_id, score))

    fused.sort(key=lambda item: item[1], reverse=True)
    id_to_index = {chunk_id: idx for idx, chunk_id in enumerate(ALL_IDS)}

    results = []
    for chunk_id, score in fused[:FINAL_CONTEXT_CHUNKS]:
        idx = id_to_index[chunk_id]
        results.append({
            "id": chunk_id,
            "text": ALL_DOCUMENTS[idx],
            "metadata": ALL_METADATAS[idx],
            "rrf_score": score,
            "semantic_rank": semantic_rank.get(chunk_id),
            "bm25_rank": bm25_rank.get(chunk_id),
        })

    return results, filter_label


# ----------------------------- Evidence selection -------------------------

def make_citation(metadata):
    title = metadata.get("document_title", "MEF official source")
    page = metadata.get("page_number", "?")
    return f"[{title}, PDF p. {page}]"



# ----------------------------- Targeted extraction ------------------------

def build_generation_context(retrieved_chunks, question=""):
    """Choose a few passages and keep their original page metadata for citations."""
    if not retrieved_chunks:
        return "", {}

    texts = [chunk["text"] or "" for chunk in retrieved_chunks]
    query_vector = embedding_model.encode([question], normalize_embeddings=True)[0]
    passage_vectors = embedding_model.encode(texts, normalize_embeddings=True)
    query_terms = expanded_query_terms(question)

    scored = []
    for index, chunk in enumerate(retrieved_chunks):
        passage_terms = set(TOKEN_PATTERN.findall(texts[index].lower()))
        overlap = len(query_terms & passage_terms) / max(1, len(query_terms))
        semantic_score = float(query_vector @ passage_vectors[index])
        score = semantic_score + 0.25 * overlap + 0.05 * chunk["rrf_score"]
        scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    selected = [item[1] for item in scored[:GENERATION_EVIDENCE_CHUNKS]]

    source_map = {}
    blocks = []
    for number, chunk in enumerate(selected, start=1):
        source_id = f"E{number}"
        citation = make_citation(chunk["metadata"])
        source_map[source_id] = citation
        text = " ".join((chunk["text"] or "").split())
        # Keep a useful passage, but avoid overwhelming the local language model.
        if len(text) > 2600:
            text = text[:2600].rsplit(" ", 1)[0] + " ..."
        blocks.append(f"[{source_id}] {citation}\n{text}")

    return "\n\n".join(blocks), source_map


def attach_verified_citations(answer, source_map):
    """Replace model evidence IDs only when they exist in this answer's source map."""
    used_ids = []

    def replace_id(match):
        source_id = match.group(1).upper()
        if source_id not in source_map:
            return match.group(0)
        if source_id not in used_ids:
            used_ids.append(source_id)
        return source_map[source_id]

    converted = re.sub(r"\[(E\d+)\]", replace_id, answer, flags=re.IGNORECASE)
    all_ids = re.findall(r"\[(E\d+)\]", answer, flags=re.IGNORECASE)
    if not used_ids or any(item.upper() not in source_map for item in all_ids):
        return None
    return converted.strip()


def generate_answer(question, retrieved_chunks, context=None, source_map=None):
    if not retrieved_chunks:
        return ABSTENTION

    if context is None or source_map is None:
        context, source_map = build_generation_context(retrieved_chunks, question)
    if not context:
        return ABSTENTION

    # The model is asked to extract and explain, not to decide whether the
    # documents are relevant in a broad, open-ended way.
    system_prompt = (
        "You answer questions for parents of MEF International School Primary School. "
        "The passages below are the ONLY permitted source of facts. Read them carefully. "
        "If a passage states the answer, give that answer directly in simple English. "
        "Do not refuse when the answer is plainly stated. Do not add facts from memory. "
        "Put the matching evidence ID at the end of every factual sentence, for example [E1]. "
        "Use only evidence IDs shown in the passages. If none of the passages contains "
        "the answer, reply exactly: " + ABSTENTION
    )
    user_prompt = (
        f"PARENT QUESTION: {question}\n\n"
        f"OFFICIAL MEF PASSAGES:\n{context}\n\n"
        "Write a direct answer in one to three sentences. Identify the specific fact, "
        "topic, person, or time requested. Cite it with the correct [E#]. "
        "Do not merely repeat the question or list citations."
    )

    def ask(prompt, system=system_prompt):
        response = ollama.chat(
            model=OLLAMA_MODEL_NAME,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            options=OLLAMA_OPTIONS,
        )
        return response["message"]["content"].strip()

    draft = ask(user_prompt)

    abstention_phrases = (
        "the provided mef documents do not contain enough information",
        "the documents do not contain enough information",
        "not enough information to answer",
        "i cannot answer",
        "i can't answer",
    )

    def is_abstention(text):
        normalized = text.lower().strip().strip('"')
        return any(phrase in normalized for phrase in abstention_phrases)

    def has_answer_prose(text):
        without_ids = re.sub(r"\[E\d+\]", " ", text, flags=re.IGNORECASE)
        return len(re.findall(r"[A-Za-z0-9]+", without_ids)) >= 5

    # One focused retry: explicitly direct the model to extract the answer
    # from the supplied passage, rather than broadening the evidence.
    if is_abstention(draft) or not has_answer_prose(draft):
        retry_system = (
            "You are a careful information extraction assistant. The answer may be "
            "written explicitly in the supplied passages. Search the passages for the "
            "requested detail and state it plainly. Use only the passages. Never invent "
            "facts or citations. If the detail truly does not appear, use this exact "
            "sentence: " + ABSTENTION
        )
        retry_prompt = (
            f"Question: {question}\n\nPassages:\n{context}\n\n"
            "Please extract the answer if it appears in any passage. Write a complete "
            "sentence and cite the supporting passage using its [E#] label."
        )
        draft = ask(retry_prompt, retry_system)

    if is_abstention(draft) or not has_answer_prose(draft):
        return ABSTENTION

    verified = attach_verified_citations(draft, source_map)
    if verified is None:
        return ABSTENTION
    return verified


# ----------------------------- CLI interface ------------------------------

def answer_question(question, show_passages=True):
    retrieved_chunks, filter_label = retrieve_chunks(question)

    print(f"\nRetrieval scope: {filter_label}")
    print(f"Retrieved passages: {len(retrieved_chunks)}")

    if show_passages:
        print("\n" + "=" * 72)
        print("RETRIEVED PASSAGES (the evidence sent to the language model)")
        print("=" * 72)
        for number, chunk in enumerate(retrieved_chunks, start=1):
            print(
                f"\n[{number}] {make_citation(chunk['metadata'])} "
                f"| RRF={chunk['rrf_score']:.5f}"
            )
            print("-" * 72)
            print(chunk["text"])
        print("\n" + "=" * 72)

    context, source_map = build_generation_context(retrieved_chunks, question)
    print("\nEVIDENCE PROVIDED TO THE ANSWER MODEL")
    print("-" * 72)
    print(context)
    print("-" * 72)

    answer = generate_answer(question, retrieved_chunks, context, source_map)
    print("\nANSWER")
    print("-" * 72)
    print(answer)
    print("-" * 72)
    return answer, retrieved_chunks


def main():
    print("MEF Primary School Parent Assistant")
    print("Ask a question about the official MEF Primary School documents.")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            question = input("Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        if not question:
            continue

        try:
            answer_question(question, show_passages=True)
        except Exception as error:
            print(f"\nAn error occurred: {error}")
            print("Check that Ollama is running and the vector database exists.")
        print()


if __name__ == "__main__":
    main()
