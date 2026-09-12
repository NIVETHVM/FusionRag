"""
MODULE 2: RETRIEVAL
===================
Vector retrieval: cosine similarity on embeddings
Graph retrieval:  typed edge traversal (now uses relation types)

Key improvement over v1:
  Graph retriever now filters neighbors by relation type based on
  what kind of question is being asked — value questions follow
  has_value edges, percentage questions follow has_percentage edges, etc.
"""

import chromadb
from chromadb.utils import embedding_functions
from neo4j import Driver

FINANCE_QUERY_ALIASES = {
    "revenue": ["revenue", "net sales", "sales", "turnover"],
    "net income": ["net income", "net earnings", "profit", "earnings"],
    "operating income": ["operating income", "income from operations"],
    "gross margin": ["gross margin", "gross profit margin"],
    "operating margin": ["operating margin"],
    "eps": ["eps", "earnings per share", "diluted earnings per share"],
    "total assets": ["total assets", "assets"],
    "total liabilities": ["total liabilities", "liabilities"],
    "cash flow": ["cash flow", "operating cash flow", "cash provided by operating activities"],
    "debt": ["debt", "borrowings"],
    "salary": ["salary", "package", "ctc", "compensation"],
    "offers": ["offers", "placements", "placement offers"],
    "placement percentage": ["placement percentage", "placement rate", "placed"],
}


# ─────────────────────────────────────────────
# QUESTION TYPE DETECTOR
# ─────────────────────────────────────────────

def detect_question_intent(question: str) -> list[str]:
    """
    Looks at the question and decides which relation types to prioritize.

    WHY?
      Without this, graph traversal returns ALL neighbors regardless of
      what the question is asking about.
      "How many offers did Accenture make?" → prioritize has_value edges
      "What % of CSE students were placed?" → prioritize has_percentage edges
      "Who is the CEO?" → prioritize has_person / works_at edges

    This makes graph retrieval much more targeted.
    """
    q = question.lower()

    if any(w in q for w in ["how many", "number of", "count", "total", "offers", "most", "least"]):
        return ["has_value", "related_to"]

    if any(w in q for w in ["percent", "%", "percentage", "rate", "placed", "placement"]):
        return ["has_percentage", "has_value", "related_to"]

    if any(w in q for w in ["who", "ceo", "director", "person", "officer", "head"]):
        return ["has_person", "works_at", "related_to"]

    if any(w in q for w in ["where", "location", "country", "city", "region"]):
        return ["located_in", "related_to"]

    if any(w in q for w in ["when", "year", "quarter", "fiscal", "date"]):
        return ["reported_in", "related_to"]

    if any(w in q for w in ["salary", "package", "ctc", "lakh", "pay"]):
        return ["has_value", "has_percentage", "related_to"]

    # Default: follow all relation types
    return ["has_value", "has_percentage", "has_person", "reported_in",
            "located_in", "works_at", "co_occurs_with", "related_to"]


def detect_metric_terms(question: str) -> list[str]:
    """
    Maps user wording to canonical finance metrics stored during ingestion.
    Example: "sales" and "turnover" both target the "revenue" metric node.
    """
    q = question.lower()
    matches = []
    for canonical, aliases in FINANCE_QUERY_ALIASES.items():
        if any(alias in q for alias in aliases):
            matches.append(canonical)
    return matches


# ─────────────────────────────────────────────
# VECTOR RETRIEVAL
# ─────────────────────────────────────────────

def vector_retrieve(question: str, collection: chromadb.Collection,
                    top_k: int = 4) -> list[dict]:
    """
    Finds top_k chunks most semantically similar to the question.

    GOOD AT: narrative text, single-paragraph facts, conceptual questions
    MISSES:  facts spread across pages, entity relationships
    """
    results = collection.query(
        query_texts=[question],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []
    for i in range(len(results["documents"][0])):
        retrieved.append({
            "text": results["documents"][0][i],
            "page": results["metadatas"][0][i]["page"],
            "similarity_score": round(1 - results["distances"][0][i], 3),
        })

    return retrieved


# ─────────────────────────────────────────────
# GRAPH RETRIEVAL
# ─────────────────────────────────────────────

def graph_retrieve(question: str, driver: Driver, doc_name: str,
                   pages: list[dict], top_k: int = 4) -> list[dict]:
    """
    Finds relevant context by querying the knowledge graph in Neo4j.

    IMPROVEMENTS OVER V1:
      1. Detects question intent → chooses which relation types to follow
      2. Filters neighbors by relation type (not just weight)
      3. Falls back to all relation types if nothing found
      4. Shows the actual relation type in graph_context for the UI

    HOW IT WORKS:
      1. Keyword-match the question against entity text stored on Entity nodes
         for this document ("accenture" in question → find node ORG::accenture)
      2. From matched nodes, run a Cypher query for neighbors filtered by
         relevant relation types (question about offers → follow has_value edges)
      3. Collect the pages where those connected entities co-occur
      4. Return those page texts as context for the LLM
    """
    question_lower = question.lower()

    # Detect what kind of answer the question is looking for
    relevant_relations = detect_question_intent(question)
    metric_terms = detect_metric_terms(question)

    with driver.session() as session:
        metric_rows = []
        if metric_terms:
            metric_rows = session.run(
                """
                MATCH (m:Metric {doc: $doc})-[r:HAS_VALUE]->(v:Value {doc: $doc})
                WHERE m.text IN $metrics
                RETURN m.text AS metric, v.text AS value, v.year AS year,
                       r.page AS page, r.evidence AS evidence, r.alias AS alias,
                       r.weight AS weight
                ORDER BY r.weight DESC, r.page ASC
                LIMIT $limit
                """,
                doc=doc_name,
                metrics=metric_terms,
                limit=top_k,
            ).data()

        if metric_rows:
            graph_context = []
            retrieved = []
            for row in metric_rows:
                year_suffix = f" ({row['year']})" if row.get("year") else ""
                graph_context.append({
                    "seed_entity": row["metric"],
                    "related_entity": f"{row['value']}{year_suffix}",
                    "relation_type": "metric_value",
                    "co_occurrence_count": row["weight"],
                    "pages": [row["page"]],
                })
                retrieved.append({
                    "text": row["evidence"],
                    "page": row["page"],
                    "graph_context": graph_context,
                    "similarity_score": None,
                })
            return retrieved

        # Step 1: Pull all entity texts/ids for this document, match in Python
        # (substring/word-overlap matching is easier here than in Cypher)
        all_entities = session.run(
            "MATCH (n:Entity {doc: $doc}) RETURN n.id AS id, n.text AS text",
            doc=doc_name
        ).data()

        matched_nodes = [
            e["id"] for e in all_entities
            if e["text"] and len(e["text"]) > 2 and e["text"] in question_lower
        ]

        # Fallback: partial word match
        if not matched_nodes:
            question_words = set(question_lower.split())
            for e in all_entities:
                entity_text = (e["text"] or "").lower()
                entity_words = set(entity_text.split())
                overlap = {w for w in (entity_words & question_words) if len(w) > 3}
                substring_match = any(
                    qw in entity_text for qw in question_words if len(qw) > 3
                )
                if overlap or substring_match:
                    matched_nodes.append(e["id"])

        if not matched_nodes:
            return []

        # Step 2: For each matched node, get neighbors filtered by relation type
        relevant_pages = set()
        graph_context = []

        for node_id in matched_nodes[:3]:
            # Try filtered by relevant relation types first
            neighbors = session.run(
                """
                MATCH (n:Entity {id: $node_id})-[r]-(m:Entity)
                WHERE r.relation IN $relations
                RETURN n.text AS node_text, m.text AS neighbor_text,
                       r.relation AS relation, r.weight AS weight, r.pages AS pages
                ORDER BY r.weight DESC
                LIMIT 5
                """,
                node_id=node_id, relations=relevant_relations
            ).data()

            # Fall back to all relation types if filtering left nothing
            if not neighbors:
                neighbors = session.run(
                    """
                    MATCH (n:Entity {id: $node_id})-[r]-(m:Entity)
                    RETURN n.text AS node_text, m.text AS neighbor_text,
                           r.relation AS relation, r.weight AS weight, r.pages AS pages
                    ORDER BY r.weight DESC
                    LIMIT 5
                    """,
                    node_id=node_id
                ).data()

            for row in neighbors:
                for page_num in row.get("pages") or []:
                    relevant_pages.add(page_num)

                graph_context.append({
                    "seed_entity":         row["node_text"],
                    "related_entity":      row["neighbor_text"],
                    "relation_type":       row["relation"],
                    "co_occurrence_count": row["weight"],
                    "pages":               row.get("pages") or []
                })

    # Step 3: Pull page text for relevant pages (unchanged — pages still come
    # from the ingestion result held in session state, not from Neo4j)
    page_lookup = {p["page"]: p["text"] for p in pages}
    retrieved = []

    for page_num in sorted(relevant_pages)[:top_k]:
        if page_num in page_lookup:
            retrieved.append({
                "text":          page_lookup[page_num],
                "page":          page_num,
                "graph_context": graph_context,
                "similarity_score": None
            })

    return retrieved


# ─────────────────────────────────────────────
# FUSION
# ─────────────────────────────────────────────

def fuse_results(vector_results: list[dict], graph_results: list[dict]) -> dict:
    """
    Merges vector and graph results, deduplicates by page,
    and tags each chunk with its source so the LLM knows where it came from.
    """
    seen_pages = set()
    fused_context = []

    # Vector results first (sorted by similarity)
    for r in sorted(vector_results, key=lambda x: x["similarity_score"], reverse=True):
        if r["page"] not in seen_pages:
            seen_pages.add(r["page"])
            fused_context.append({
                "source": "vector",
                "text":   r["text"],
                "page":   r["page"],
                "score":  r["similarity_score"]
            })

    # Graph results — pages vector search missed
    for r in graph_results:
        if r["page"] not in seen_pages:
            seen_pages.add(r["page"])
            fused_context.append({
                "source": "graph",
                "text":   r["text"],
                "page":   r["page"],
                "score":  None
            })

    context_str = ""
    for ctx in fused_context:
        source_tag = f"[{ctx['source'].upper()} | page {ctx['page']}]"
        if ctx["score"]:
            source_tag += f" similarity={ctx['score']}"
        context_str += f"\n\n{source_tag}\n{ctx['text']}"

    return {
        "context_string":    context_str.strip(),
        "fused_chunks":      fused_context,
        "vector_only_pages": [r["page"] for r in vector_results],
        "graph_only_pages":  [
            r["page"] for r in graph_results
            if r["page"] not in [v["page"] for v in vector_results]
        ]
    }
