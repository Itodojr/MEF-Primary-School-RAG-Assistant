"""
MEF RAG retrieval diagnostic.
Run: python test_retrieval.py
Uses the current rag_assistant_llm.py pipeline. Does not generate answers.
"""
import rag_assistant_llm as rag

QUESTIONS = [
    ("Grade 4 mathematics", "What topics are covered in Grade 4 Mathematics?"),
    ("Grade 3 mathematics", "What topics are covered in Grade 3 Mathematics?"),
    ("ELL support", "How does MEF support students learning English as an additional language?"),
    ("Arrival", "What time should Primary School students arrive?"),
    ("Dismissal", "What time does the Primary School finish?"),
    ("Grade 4 homework", "How much homework should Grade 4 students expect?"),
    ("Transportation", "Does the school provide free transportation to every student?"),
    ("Cafeteria menu", "What is the cafeteria menu next Monday?"),
]

def main():
    print(f"Loaded chunks: {len(rag.ALL_DOCUMENTS)}")
    print("Retrieval: semantic + BM25 + Reciprocal Rank Fusion")
    for label, question in QUESTIONS:
        print("\n" + "=" * 80)
        print(f"{label}: {question}")
        chunks, scope = rag.retrieve_chunks(question)
        print(f"Scope: {scope} | Retrieved: {len(chunks)}")
        context, source_map = rag.build_generation_context(chunks, question)
        print("\nEvidence selected for answer generation:")
        print(context or "(No evidence selected)")
        print("\nTop retrieved passages:")
        for rank, chunk in enumerate(chunks, 1):
            print(f"{rank}. {rag.make_citation(chunk['metadata'])} "
                  f"| RRF={chunk['rrf_score']:.6f}")
            preview = " ".join((chunk.get("text") or "").split())
            print("   " + preview[:350])
        print("Evidence ID map:", source_map)
    print("\nDiagnostic complete. Manually check whether the passages support each question.")

if __name__ == "__main__":
    main()
