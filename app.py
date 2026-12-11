"""
MEF International School Primary School Parent Assistant
Browser-based Streamlit interface for the existing local RAG pipeline.

Run:
    streamlit run app.py
"""

import streamlit as st

# This imports the existing RAG implementation and reuses its retrieval,
# evidence selection, generation, and citation-verification functions.
import rag_assistant_llm as rag


st.set_page_config(
    page_title="MEF Primary School Parent Assistant",
    page_icon="🎓",
    layout="centered",
)

st.title("MEF Primary School Parent Assistant")
st.caption(
    "An English-language assistant that answers from the provided "
    "MEF Primary School documents and cites the source PDF pages."
)

st.info(
    "Source limitation: this assistant uses the supplied 2025–2026 "
    "MEF documents. Check the school for the latest 2026–2027 information."
)

with st.sidebar:
    st.header("About this assistant")
    st.write(
        "Ask questions about the MEF Primary School Parent Handbook "
        "and the Grade 3 and Grade 4 Curriculum Guides."
    )
    st.write("Answers are generated from retrieved document passages.")
    st.write("If the documents do not contain enough evidence, the assistant should abstain.")
    st.divider()
    st.caption("Model: llama3.2:3b via Ollama")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous conversation turns.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved source passages"):
                for item in message["sources"]:
                    st.markdown(f"**{item['citation']}**")
                    st.write(item["text"])

question = st.chat_input("Ask a question about MEF Primary School...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the MEF documents and preparing an answer..."):
            try:
                retrieved, filter_label = rag.retrieve_chunks(question)
                context, source_map = rag.build_generation_context(retrieved, question)
                answer = rag.generate_answer(
                    question,
                    retrieved,
                    context=context,
                    source_map=source_map,
                )

                st.markdown(answer)

                selected_sources = []
                for source_id, citation in source_map.items():
                    # The context contains the matching evidence blocks.
                    # Keep the source text available for transparent inspection.
                    marker = f"[{source_id}]"
                    block = next(
                        (part for part in context.split("\n\n") if part.startswith(marker)),
                        "",
                    )
                    source_text = block.split("\n", 1)[1] if "\n" in block else ""
                    selected_sources.append(
                        {"citation": citation, "text": source_text}
                    )

                if selected_sources:
                    with st.expander("Retrieved source passages"):
                        st.caption(f"Retrieval scope: {filter_label}")
                        for item in selected_sources:
                            st.markdown(f"**{item['citation']}**")
                            st.write(item["text"])

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": selected_sources,
                    }
                )

            except Exception as error:
                error_message = (
                    "I couldn't process that question. Please check that Ollama "
                    "is running, the llama3.2:3b model is installed, and the "
                    "vector database is present in the project folder.\n\n"
                    f"Technical detail: `{error}`"
                )
                st.error(error_message)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message}
                )
