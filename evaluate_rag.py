"""
MEF RAG end-to-end evaluation.
Run: python evaluate_rag.py
Uses the current rag_assistant_llm.py retrieval and answer-generation functions.
Automated checks are screening only; manually verify every factual answer and page citation.
"""
import re
import time
import rag_assistant_llm as rag

CASES = [
    ("A1", "What topics are covered in Grade 4 Mathematics?", False,
     ["data handling", "measurement", "shape and space", "pattern and function", "number"],
     "Grade 4 Curriculum Guide"),
    ("A2", "How does MEF support students learning English as an additional language?", False,
     ["ell", "english language learner", "language ambassador", "small group", "in-class"],
     "Parent Handbook"),
    ("A3", "What time should Primary School students arrive?", False,
     ["7:30", "7:50"], "Parent Handbook"),
    ("A4", "What time does the Primary School finish?", False,
     ["2:50", "14:50"], "Parent Handbook"),
    ("A5", "How much homework should Grade 4 students expect?", False,
     ["30–40", "30-40", "30 to 40", "40–50", "40-50"], "Parent Handbook"),
    ("A6", "What topics are covered in Grade 3 Mathematics?", False,
     ["data handling", "measurement", "shape and space", "pattern and function", "number"],
     "Grade 3 Curriculum Guide"),
    ("A7", "Does the school provide free transportation to every student?", False,
     ["optional", "fee", "paid", "transay"], "Parent Handbook"),
    ("U1", "What is the cafeteria menu next Monday?", True, [], None),
    ("U2", "What is the current school uniform price?", True, [], None),
    ("U3", "What will Grade 4 students study in 2027-2028?", True, [], None),
]

ABSTENTION_TERMS = (
    "the provided mef documents do not contain enough information",
    "the documents do not contain enough information",
    "not enough information to answer",
)

def is_abstention(answer):
    text = answer.lower()
    return any(term in text for term in ABSTENTION_TERMS)

def main():
    print("MEF PRIMARY SCHOOL RAG EVALUATION")
    print(f"Model: {rag.OLLAMA_MODEL_NAME} | Chunks: {len(rag.ALL_DOCUMENTS)}")
    print("Sources: supplied 2025-2026 MEF documents")
    results = []
    for case_id, question, should_abstain, keywords, expected_doc in CASES:
        print("\n" + "=" * 80)
        print(f"[{case_id}] {question}")
        start = time.time()
        try:
            chunks, scope = rag.retrieve_chunks(question)
            context, source_map = rag.build_generation_context(chunks, question)
            answer = rag.generate_answer(question, chunks, context=context, source_map=source_map)
            abstained = is_abstention(answer)
            abstention_ok = abstained == should_abstain
            keyword_ok = should_abstain or any(k.lower() in answer.lower() for k in keywords)
            citation_present = bool(re.search(r"\[MEF .*?PDF p\.\s*\d+\]", answer))
            citation_ok = should_abstain or citation_present
            doc_ok = expected_doc is None or expected_doc.lower() in answer.lower()
            passed = abstention_ok and keyword_ok and citation_ok and doc_ok
            status = "PASS" if passed else "REVIEW"
            print(f"Scope: {scope}; retrieved chunks: {len(chunks)}")
            print("Answer:", answer)
            print(f"Checks: abstention={abstention_ok}, keyword={keyword_ok}, "
                  f"citation_present={citation_ok}, expected_document={doc_ok}")
            print(f"Time: {time.time()-start:.1f}s | {status}")
            results.append((case_id, status))
        except Exception as exc:
            print("ERROR:", exc)
            results.append((case_id, "ERROR"))
    print("\n" + "=" * 80)
    print("SUMMARY")
    for case_id, status in results:
        print(f"{case_id}: {status}")
    print(f"Passed screening: {sum(s == 'PASS' for _, s in results)}/{len(results)}")
    print(f"Needs review: {sum(s == 'REVIEW' for _, s in results)}")
    print(f"Errors: {sum(s == 'ERROR' for _, s in results)}")
    print("\nA PASS is not proof of page-level citation accuracy. Manually inspect source passages "
          "and record all failures honestly in the report.")

if __name__ == "__main__":
    main()
