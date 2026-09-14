"""
STREAMLIT UI
=============
The main app. Ties all modules together.

Layout:
  Sidebar  → upload PDF, trigger ingestion
  Main     → ask a question
             ↓
             retrieved chunks for Vector RAG and Graph RAG
             ↓
             generated answers for Vector RAG | Graph RAG | Fusion
             ↓
             Hallucination score breakdown (claim by claim)
"""

import streamlit as st
from openai import OpenAI
from neo4j import GraphDatabase
import os
import tempfile
from dotenv import load_dotenv

from rag.ingest import ingest_document, get_vector_collection
from rag.retriever import vector_retrieve, graph_retrieve, fuse_results
from rag.generator import generate_answer
from rag.scorer import score_answer

load_dotenv()


@st.cache_resource
def get_neo4j_driver():
    """
    One Neo4j driver per Streamlit process, reused across reruns.
    Connects to the neo4j container (see docker-compose.yml) or a
    locally-running instance if NEO4J_URI isn't set.
    """
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "password")
    driver = GraphDatabase.driver(uri, auth=(user, password))
    driver.verify_connectivity()
    return driver


def md_safe(text) -> str:
    """
    Streamlit markdown treats $...$ as LaTeX. Financial answers are full of
    dollar amounts, so unescaped text often renders as blank or broken math.
    """
    if text is None:
        return ""
    return str(text).replace("$", r"\$")


def show_answer(text: str) -> None:
    body = (text or "").strip()
    if not body:
        st.warning("No answer was generated for this mode.")
        return
    with st.container(border=True):
        st.markdown(md_safe(body))

# ── Page config ──────────────────────────────
st.set_page_config(
    page_title="Finance RAG Explorer",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Finance RAG Explorer")
st.caption("Upload an annual report and compare Vector RAG vs Graph RAG vs Fusion")

# ── Session state (persists across reruns) ───
if "ingested" not in st.session_state:
    st.session_state.ingested = False
if "collection" not in st.session_state:
    st.session_state.collection = None
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None
if "graph_stats" not in st.session_state:
    st.session_state.graph_stats = {"nodes": 0, "edges": 0}
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "pages" not in st.session_state:
    st.session_state.pages = []
if "rag_run" not in st.session_state:
    st.session_state.rag_run = None

neo4j_driver = get_neo4j_driver()

# ── Sidebar: Upload + Ingest ─────────────────
with st.sidebar:
    st.header("1. Upload Document")
    uploaded_file = st.file_uploader("Annual report PDF", type=["pdf"])

    api_key = os.getenv("OPENAI_API_KEY", "")


    if not api_key:
        st.warning("OPENAI_API_KEY is missing. Add it to .env, then restart Streamlit.")

    can_ingest = uploaded_file is not None and bool(api_key)
    if st.button("Ingest Document", type="primary", disabled=not can_ingest):
        if uploaded_file and api_key:
            with st.spinner("Ingesting... this takes 1-2 minutes for large PDFs"):
                # Save uploaded file to a temp path
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                doc_name = uploaded_file.name.replace(".pdf", "").replace(" ", "_")

                result = ingest_document(tmp_path, doc_name, neo4j_driver)
                os.unlink(tmp_path)

                # Store in session state
                st.session_state.collection = result["collection"]
                st.session_state.doc_name = result["doc_name"]
                st.session_state.graph_stats = result["graph_stats"]
                st.session_state.chunks = result["chunks"]
                st.session_state.pages = result["pages"]
                st.session_state.ingested = True
                st.session_state.rag_run = None

            st.success("Ingestion complete!")

    if st.session_state.ingested:
        st.divider()
        st.subheader("Index stats")
        st.metric("Chunks (Vector)", len(st.session_state.chunks))
        st.metric("Nodes (Graph)", st.session_state.graph_stats["nodes"])
        st.metric("Edges (Graph)", st.session_state.graph_stats["edges"])


# ── Main: Q&A ────────────────────────────────
if not st.session_state.ingested:
    st.info("Upload a PDF and click 'Ingest Document' to get started.")
    st.stop()

st.header("2. Ask a Question")
question = st.text_input(
    "Your question",
    placeholder="e.g. What was the total revenue and how did it change year-over-year?"
)

top_k = st.slider(
    "Chunks to retrieve (top_k)",
    2,
    8,
    4,
    help="How many chunks each retriever fetches"
)

if st.button("Run RAG", type="primary", disabled=not question):
    client = OpenAI(api_key=api_key)

    try:
        collection = get_vector_collection(st.session_state.doc_name)
        st.session_state.collection = collection
    except Exception:
        collection = st.session_state.collection

    if collection is None:
        st.error("Vector index is missing. Re-ingest the document.")
        st.stop()

    with st.spinner("Retrieving..."):
        vector_results = vector_retrieve(question, collection, top_k)
        graph_results = graph_retrieve(
            question, neo4j_driver, st.session_state.doc_name,
            st.session_state.pages, top_k
        )
        fusion_data = fuse_results(vector_results, graph_results)

    with st.spinner("Generating answers..."):
        vector_context = "\n\n".join(r["text"] for r in vector_results)
        graph_context = (
            "\n\n".join(r["text"] for r in graph_results)
            if graph_results else "No graph results found."
        )
        fusion_context = fusion_data["context_string"]

        vector_answer = generate_answer(question, vector_context, client, mode="vector")
        graph_answer = generate_answer(question, graph_context, client, mode="graph")
        fusion_answer = generate_answer(question, fusion_context, client, mode="fusion")

    with st.spinner("Verifying claims against source document..."):
        vector_score_result = score_answer(vector_answer, vector_results, client)
        graph_score_result = score_answer(graph_answer, graph_results, client)
        fusion_score_result = score_answer(fusion_answer, fusion_data["fused_chunks"], client)

    st.session_state.rag_run = {
        "question": question,
        "vector_results": vector_results,
        "graph_results": graph_results,
        "fusion_data": fusion_data,
        "vector_answer": vector_answer,
        "graph_answer": graph_answer,
        "fusion_answer": fusion_answer,
        "score_results": {
            "Vector": vector_score_result,
            "Graph": graph_score_result,
            "Fusion": fusion_score_result,
        },
    }

run = st.session_state.rag_run
if not run:
    st.stop()

vector_results = run["vector_results"]
graph_results = run["graph_results"]
fusion_data = run["fusion_data"]
vector_answer = run["vector_answer"]
graph_answer = run["graph_answer"]
fusion_answer = run["fusion_answer"]
score_results = run.get("score_results")
if score_results is None:
    score_results = {"Fusion": run["score_result"]}

st.divider()
st.header("3. Retrieved Chunks")
st.caption(f"Question: {run['question']}")

chunk_col1, chunk_col2 = st.columns(2)

with chunk_col1:
    st.subheader("Vector RAG Chunks")
    if not vector_results:
        st.warning("No vector chunks were retrieved.")
    for r in vector_results:
        with st.container(border=True):
            st.markdown(f"**Page {r['page']} | similarity: {r['similarity_score']}**")
            st.caption(md_safe(r["text"][:300] + "..."))

with chunk_col2:
    st.subheader("Graph RAG Chunks")
    if graph_results:
        if graph_results[0].get("graph_context"):
            with st.expander("Entity relationships found", expanded=True):
                for gc in graph_results[0]["graph_context"][:5]:
                    st.caption(
                        f"**{gc['seed_entity']}** ↔ **{gc['related_entity']}** "
                        f"({gc['relation_type']}, co-occurs {gc['co_occurrence_count']}×)"
                    )
        for r in graph_results:
            with st.container(border=True):
                st.markdown(f"**Page {r['page']}** (entity match)")
                st.caption(md_safe(r["text"][:300] + "..."))
    else:
        st.warning("Graph RAG found no matching entities for this question.")
        st.caption("Try a question that mentions a specific company, person, or financial metric.")

st.divider()
st.header("4. Generated Answers")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Vector RAG")
    show_answer(vector_answer)

with col2:
    st.subheader("Graph RAG")
    show_answer(graph_answer)

with col3:
    st.subheader("Fusion")
    show_answer(fusion_answer)
    with st.expander("Fusion details"):
        st.markdown(f"**Vector pages:** {fusion_data['vector_only_pages']}")
        st.markdown(f"**Graph-only pages:** {fusion_data['graph_only_pages']}")
        for ctx in fusion_data["fused_chunks"]:
            tag = "🔵 Vector" if ctx["source"] == "vector" else "🟣 Graph"
            score_str = f" | sim={ctx['score']}" if ctx["score"] else ""
            st.markdown(f"**{tag} | page {ctx['page']}{score_str}**")
            st.caption(md_safe(ctx["text"][:300] + "..."))
            st.divider()

st.divider()
st.header("5. Hallucination Check")

score_cols = st.columns(len(score_results))
for col, (mode_name, result) in zip(score_cols, score_results.items()):
    with col:
        st.subheader(mode_name)
        st.metric(
            "Faithfulness Score",
            f"{result['faithfulness_score']:.0%}",
            help="% of claims in the answer that are supported by the source document"
        )
        st.caption(
            f"Supported: {result['supported']} | "
            f"Contradicted: {result['contradicted']} | "
            f"Not found: {result['not_found']}"
        )
        if result.get("skipped_reason"):
            st.warning(f"Scoring skipped: {result['skipped_reason']}")

st.subheader("Claim-by-claim breakdown")
for mode_name, result in score_results.items():
    with st.expander(f"{mode_name} claims ({result['total_claims']})", expanded=(mode_name == "Fusion")):
        if not result["claim_results"]:
            st.caption("No claims to show.")
        for r in result["claim_results"]:
            verdict_icon = {"SUPPORTED": "✅", "CONTRADICTED": "❌", "NOT_FOUND": "❓"}.get(r["verdict"], "❓")
            st.caption(
                f"{verdict_icon} {md_safe(r['claim'])} — {r['verdict']} "
                f"(confidence: {r['confidence']})"
            )
            st.caption(f"Evidence: {md_safe(r['evidence'])}")
            st.divider()
