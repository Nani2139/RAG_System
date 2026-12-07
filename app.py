import streamlit as st

import config
from rag.pipeline import RAGPipeline, RAGResponse

st.set_page_config(page_title="Regulations Assistant", layout="wide")


@st.cache_resource(show_spinner="Loading index and embedding model...")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline()


def render_sources(response: RAGResponse, show_debug: bool) -> None:
    cited = response.cited_sources
    if cited:
        with st.expander(f"Sources ({len(cited)} cited)", expanded=True):
            for s in cited:
                tag = " - via cross-reference" if s.role == "referenced" else ""
                st.markdown(f"**[{s.number}] {s.label}** - {s.doc_title}, {s.pages}{tag}")
                st.caption(s.text[:1200] + ("..." if len(s.text) > 1200 else ""))
    if show_debug:
        with st.expander("Retrieval debug"):
            if response.expansions:
                st.write("Keyword expansions:", ", ".join(response.expansions))
            if response.rewritten_queries:
                st.write("Rewritten queries:", response.rewritten_queries)
            st.write(f"Best dense similarity: {response.best_dense_similarity:.3f}"
                     + (f" | refusal reason: {response.refusal_reason}" if response.refusal_reason else ""))
            st.dataframe([{
                "#": s.number, "cited": s.cited, "role": s.role, "source": s.label, "pages": s.pages,
                "fused": round(s.fused_score, 4), "bm25 rank": s.bm25_rank, "dense rank": s.dense_rank,
                "dense sim": None if s.dense_similarity is None else round(s.dense_similarity, 3),
                "chunk_id": s.chunk_id,
            } for s in response.sources], hide_index=True, use_container_width=True)
            st.caption(" | ".join(f"{k}: {v:.2f}s" for k, v in response.timings.items()))


pipeline = load_pipeline()

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Chunks retrieved (top-k)", 3, 10, config.TOP_K)
    bm25_weight = st.slider("Keyword (BM25) weight", 0.0, 1.0, config.BM25_WEIGHT, 0.1,
                            help="0 = semantic search only, 1 = keyword search only")
    use_xref = st.toggle("Follow cross-references", value=True)
    use_multi_query = st.toggle("LLM query rewriting", value=False, help="Slower; helps with informal wording")
    docs = pipeline.retriever.doc_ids
    selected_docs = st.multiselect("Documents", options=list(docs), default=list(docs),
                                   format_func=lambda d: docs[d])
    show_debug = st.toggle("Show retrieval debug", value=False)
    if st.button("Clear chat"):
        st.session_state.messages = []

st.title("Regulations Assistant")
st.caption("Answers come only from the indexed documents, with citations. "
           "If the documents do not cover a question, the assistant says so.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("response"):
            render_sources(message["response"], show_debug)

if question := st.chat_input("Ask about the regulations..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching and answering..."):
            try:
                response = pipeline.answer(question, top_k=top_k, doc_ids=selected_docs or None,
                                           bm25_weight=bm25_weight, use_xref=use_xref,
                                           use_multi_query=use_multi_query)
            except Exception as exc:
                st.error(f"Could not answer: {exc}")
                st.stop()
        st.markdown(response.answer)
        render_sources(response, show_debug)
    st.session_state.messages.append({"role": "assistant", "content": response.answer, "response": response})
