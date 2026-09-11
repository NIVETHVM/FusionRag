"""
STREAMLIT UI
=============
The main app. Ties all modules together.

Layout:
  Sidebar  → upload PDF, trigger ingestion
  Main     → ask a question
             ↓
             3 columns: Vector RAG | Graph RAG | Fusion
             each shows: answer + what was retrieved
             ↓
             Hallucination score breakdown (claim by claim)
             ↓
             Reprompt result if score was low
"""

import streamlit as st
from openai import OpenAI
from neo4j import GraphDatabase
import os
import tempfile
from dotenv import load_dotenv

from rag.ingest import ingest_document
from rag.retriever import vector_retrieve, graph_retrieve, fuse_results
from rag.generator import generate_answer
from rag.scorer import score_answer
from rag.reprompt import reprompt_if_needed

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

neo4j_driver = get_neo4j_driver()

# ── Sidebar: Upload + Ingest ─────────────────
with st.sidebar:
    st.header("1. Upload Document")
    uploaded_file = st.file_uploader("Annual report PDF", type=["pdf"])

    api_key = os.getenv("OPENAI_API_KEY", "")


    if uploaded_file and api_key:
        if st.button("Ingest Document", type="primary"):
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

col_thresh, col_topk = st.columns(2)
with col_thresh:
    threshold = st.slider("Hallucination threshold", 0.5, 1.0, 0.7, 0.05,
                          help="Answers below this faithfulness score trigger a reprompt")
with col_topk:
    top_k = st.slider("Chunks to retrieve (top_k)", 2, 8, 4,
                      help="How many chunks each retriever fetches")

if st.button("Run RAG", type="primary", disabled=not question):

    client = OpenAI(api_key=api_key)

    # ── RETRIEVAL ──────────────────────────────
    with st.spinner("Retrieving..."):
        vector_results = vector_retrieve(question, st.session_state.collection, top_k)
        graph_results  = graph_retrieve(question, neo4j_driver, st.session_state.doc_name,
                                        st.session_state.pages, top_k)
        fusion_data    = fuse_results(vector_results, graph_results)

    # ── GENERATION ─────────────────────────────
    with st.spinner("Generating answers..."):
        vector_context = "\n\n".join(r["text"] for r in vector_results)
        graph_context  = "\n\n".join(r["text"] for r in graph_results) if graph_results else "No graph results found."
        fusion_context = fusion_data["context_string"]

        vector_answer  = generate_answer(question, vector_context, client, mode="vector")
        graph_answer   = generate_answer(question, graph_context,  client, mode="graph")
        fusion_answer  = generate_answer(question, fusion_context, client, mode="fusion")

    # ── DISPLAY: 3 columns ─────────────────────
    st.divider()
    st.header("3. Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("🔵 Vector RAG")
        st.write(vector_answer)
        with st.expander(f"Retrieved chunks ({len(vector_results)})"):
            for r in vector_results:
                st.markdown(f"**Page {r['page']} | similarity: {r['similarity_score']}**")
                st.caption(r["text"][:300] + "...")
                st.divider()

    with col2:
        st.subheader("🟣 Graph RAG")
        if graph_results:
            st.write(graph_answer)
            with st.expander(f"Graph context ({len(graph_results)} pages)"):
                if graph_results and graph_results[0].get("graph_context"):
                    st.markdown("**Entity relationships found:**")
                    for gc in graph_results[0]["graph_context"][:5]:
                        st.caption(
                            f"**{gc['seed_entity']}** ↔ **{gc['related_entity']}** "
                            f"({gc['relation_type']}, co-occurs {gc['co_occurrence_count']}×)"
                        )
                st.divider()
                for r in graph_results:
                    st.markdown(f"**Page {r['page']}** (entity match)")
                    st.caption(r["text"][:300] + "...")
                    st.divider()
        else:
            st.warning("Graph RAG found no matching entities for this question.")
            st.caption("Try a question that mentions a specific company, person, or financial metric.")

    with col3:
        st.subheader("🟡 Fusion")
        st.write(fusion_answer)
        with st.expander("Fusion details"):
            st.markdown(f"**Vector pages:** {fusion_data['vector_only_pages']}")
            st.markdown(f"**Graph-only pages:** {fusion_data['graph_only_pages']}")
            for ctx in fusion_data["fused_chunks"]:
                tag = "🔵 Vector" if ctx["source"] == "vector" else "🟣 Graph"
                score_str = f" | sim={ctx['score']}" if ctx["score"] else ""
                st.markdown(f"**{tag} | page {ctx['page']}{score_str}**")
                st.caption(ctx["text"][:300] + "...")
                st.divider()

    # ── HALLUCINATION SCORING ──────────────────
    st.divider()
    st.header("4. Hallucination Check (Fusion Answer)")

    with st.spinner("Verifying claims against source document..."):
        all_source_chunks = fusion_data["fused_chunks"]
        score_result = score_answer(fusion_answer, all_source_chunks, client)

    # Score gauge
    score = score_result["faithfulness_score"]
    color = "green" if score >= threshold else "orange" if score >= 0.5 else "red"

    st.metric(
        "Faithfulness Score",
        f"{score:.0%}",
        help="% of claims in the answer that are supported by the source document"
    )

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("✅ Supported",     score_result["supported"])
    col_b.metric("❌ Contradicted",  score_result["contradicted"])
    col_c.metric("❓ Not found",     score_result["not_found"])

    # Per-claim breakdown table
    if score_result.get("skipped_reason"):
        st.warning(f"Scoring skipped: {score_result['skipped_reason']}")
    st.subheader("Claim-by-claim breakdown")
    for r in score_result["claim_results"]:
        verdict_icon = {"SUPPORTED": "✅", "CONTRADICTED": "❌", "NOT_FOUND": "❓"}.get(r["verdict"], "❓")
        with st.expander(f"{verdict_icon} {r['claim']}"):
            st.caption(f"**Verdict:** {r['verdict']}  |  **Confidence:** {r['confidence']}")
            st.caption(f"**Evidence:** {r['evidence']}")

    # ── REPROMPT ───────────────────────────────
    # ── REPROMPT ───────────────────────────────
    if score < threshold:
        st.divider()
        st.header("5. Reprompt (score below threshold)")
        st.caption(f"Score {score:.0%} < threshold {threshold:.0%}")

        enable_reprompt = st.toggle("Enable reprompt", value=True,
                                    help="Turn off to skip reprompting and keep the fusion answer as-is")

        if not enable_reprompt:
            st.info("Reprompt disabled — fusion answer is the final output.")
            st.stop()

        with st.spinner("Reprompting..."):
            reprompt_result = reprompt_if_needed(
                question=question,
                original_answer=fusion_answer,
                score_result=score_result,
                source_chunks=all_source_chunks,
                client=client,
                threshold=threshold
            )

        st.success(f"Reprompt complete after {reprompt_result['reprompt_count']} attempt(s)")
        st.metric("Final score", f"{reprompt_result['final_score']:.0%}")

        # Score journey across all attempts
        history = reprompt_result["score_history"]
        history_str = " → ".join(f"`{s:.0%}`" for s in history)
        st.markdown(f"**Score journey:** {history_str}")

        # Per-attempt breakdown
        for attempt in reprompt_result["attempts_log"]:
            n = attempt["attempt_number"]
            before = attempt["score_before"]
            after  = attempt["score_after"]
            passed = attempt["passed_threshold"]
            icon   = "✅" if passed else "❌"

            with st.expander(f"{icon} Attempt {n} — score {before:.0%} → {after:.0%} (threshold: {attempt['threshold']:.0%})"):

                st.markdown("**Claims that were excluded (failed in previous check):**")
                for claim in attempt["failed_claims_sent"]:
                    st.caption(f"🚫 {claim}")

                st.markdown("**Constrained prompt sent to LLM:**")
                st.code(attempt["constrained_prompt"], language="text")

                st.markdown("**LLM reply:**")
                st.info(attempt["answer"])

                st.markdown("**Claim verification for this reply:**")
                for r in attempt["claim_results"]:
                    verdict_icon = {"SUPPORTED": "✅", "CONTRADICTED": "❌", "NOT_FOUND": "❓"}.get(r["verdict"], "❓")
                    st.caption(f"{verdict_icon} {r['claim']} — {r['verdict']} (confidence: {r['confidence']})")

        st.subheader("Final Answer")
        st.write(reprompt_result["final_answer"])

    else:
        st.success(f"Score {score:.0%} ≥ threshold {threshold:.0%} — no reprompt needed.")
        st.subheader("Final Answer")
        st.write(fusion_answer)