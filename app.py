from __future__ import annotations

import streamlit as st
from src.counselling_bot import CounsellingChatbot

st.set_page_config(
    page_title="Ontology-Enhanced RAG Counselling Chatbot",
    layout="wide",
)

st.title("Undergraduate Counselling Support Chatbot")
st.caption("Local Ollama + RDFLib Ontology + Evidence-Grounded RAG (Preliminary support only)")

with st.sidebar:
    st.header("Configuration")
    model_name = st.text_input("Ollama Model", value="gemma3:4b")
    use_ontology = st.toggle("Enable Ontology-Enhanced RAG", value=True)
    top_k = st.slider("Top-K Retrieved Chunks", min_value=1, max_value=6, value=3)
    min_score = st.slider("Min Evidence Score (Abstention)", min_value=0.05, max_value=0.60, value=0.48, step=0.01)

    st.divider()
    st.markdown(
        "**Safety Notice:** This assistant provides preliminary informational guidance only and is not a "
        "substitute for a qualified counsellor or emergency services."
    )


@st.cache_resource
def load_bot(model: str, threshold: float) -> CounsellingChatbot:
    return CounsellingChatbot(model_name=model, min_evidence_score=threshold)


bot = load_bot(model_name, min_score)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

query = st.chat_input("Ask about exam stress, study planning, time management, adjustment, or support services...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving ontology & KB evidence and generating response..."):
            result = bot.ask(query=query, use_ontology=use_ontology, top_k=top_k)

        st.markdown(result.answer)

        if result.sources:
            st.caption("Sources: " + ", ".join(result.sources))
        elif result.is_abstained:
            st.warning("Abstained: Insufficient verified evidence in the knowledge base.")

        col1, col2 = st.columns(2)
        with col1:
            with st.expander("Ontology Trace (E5 / E6)", expanded=use_ontology):
                if result.ontology_match:
                    st.json(
                        {
                            "concern": result.ontology_match.concern_title,
                            "type": result.ontology_match.concern_type,
                            "severity": result.ontology_match.severity,
                            "is_crisis": result.ontology_match.is_crisis,
                            "resources": [r["title"] for r in result.ontology_match.recommended_resources],
                            "referrals": [r["title"] for r in result.ontology_match.referrals],
                        }
                    )
                else:
                    st.write("Ontology disabled or query too brief.")

        with col2:
            with st.expander("Retrieved KB Chunks (E4)", expanded=True):
                if result.retrieved_chunks:
                    for c in result.retrieved_chunks:
                        st.markdown(f"**{c.source}** (chunk {c.chunk_id}, score={c.score:.3f}, `{c.method}`)")
                        st.write(c.text)
                else:
                    st.write("No chunks retrieved.")

    st.session_state.messages.append({"role": "assistant", "content": result.answer})