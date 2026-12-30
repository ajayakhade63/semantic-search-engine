import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Semantic Search", page_icon="🔎")
st.title("🔎 Semantic Search")
st.write("Search 24 short articles by meaning, not just by matching words.")

with st.form("search"):
    question = st.text_input("Your question", placeholder="how to grow my savings", max_chars=300)
    k = st.slider("Number of results", 1, 10, 3)
    submitted = st.form_submit_button("Search")

try:
    if submitted and len(question.strip()) < 2:
        st.warning("Please type a question first.")
    elif submitted:
        response = requests.post(f"{API_URL}/search", json={"question": question, "k": k}, timeout=30)
        response.raise_for_status()
        answer = response.json()

        if answer["cache"] == "HIT":
            st.success(
                f"Cache HIT: reused the answer to \"{answer['matched_question']}\" "
                f"(similarity {answer['similarity']:.2f})"
            )
        else:
            st.info("Cache MISS: this is a new question, so we ran a fresh search.")

        for result in answer["results"]:
            with st.container(border=True):
                st.subheader(result["title"])
                st.write(result["text"])
                st.caption(f"Match score: {result['score']:.2f}")
                for name, share in result["groups"].items():
                    st.progress(share, text=f"{name}: {share:.0%}")

    stats = requests.get(f"{API_URL}/cache/stats", timeout=30).json()
    st.sidebar.header("Cache")
    st.sidebar.metric("Hits", stats["hits"])
    st.sidebar.metric("Misses", stats["misses"])
    st.sidebar.metric("Hit rate", f"{stats['hit_rate']:.0%}")
except requests.RequestException:
    st.error("Can't reach the search API. Is the FastAPI server running?")
