import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_index


@st.cache_resource
def load_rag_state():
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    chunks, vecs, _ = build_index("data/kb_articles.csv", choice["strategy"])
    return choice, chunks, vecs


st.title("Airtel Care Desk Assistant")

if "history" not in st.session_state:
    st.session_state.history = []

choice, chunks, vecs = load_rag_state()
question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = f"Blocked: {decision}"
        st.warning(outcome)
    else:
        answer = answer_question(
            question,
            chunks,
            vecs,
            k=choice["k"],
            threshold=choice["threshold"],
        )
        outcome = answer
        if answer in (FALLBACK, REFUSAL):
            st.error(answer)
        else:
            st.success(answer)
    st.session_state.history.append((question, outcome))

for q_item, out_item in st.session_state.history:
    st.sidebar.markdown(f"**Q:** {q_item}\n\n**A:** {out_item}")
    st.sidebar.divider()
