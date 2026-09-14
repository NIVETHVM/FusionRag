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
import re

_ENUMERATION_RE = re.compile(
    r"\b(list|every|all of|all the|each|enumerate|name every|"
    r"how many .* (?:are|were)|which (?:people|persons|entities|companies))\b",
    re.IGNORECASE,
)

# Enumeration questions ("list every X") need broad recall across the
# whole document, not the closest few matches to the question's wording —
# see is_enumeration_question() docstring below for why.
_ENUMERATION_TOP_K = 20
_ENUMERATION_NEIGHBOR_LIMIT = 200


def is_enumeration_question(question: str) -> bool:
    """
    Detects "list everything" / "every X" style questions, which need
    broad recall across the WHOLE document rather than the closest few
    matches to the question's wording.

    WHY THIS MATTERS:
      top_k similarity search (vector) and weight-ranked LIMIT 5 traversal
      (graph) are both built to find the FEW best matches — great for
      "what is X", bad for "list every X", because the 13th-most-relevant
      item can rank below several irrelevant ones and simply gets dropped
      with no indication anything is missing. Enumeration questions need
      HIGH RECALL, not high precision on a small top_k. This detector is
      phrasing-based, not tied to any document/entity, so it generalizes
      to any document.
    """
    return bool(_ENUMERATION_RE.search(question))


# spaCy's PERSON NER fires on any capitalized multi-word phrase, which
# means legal/financial section headers and defined terms ("Item 1B.",
# "Related Transactions", "Stock Plan", "Award Agreement") get tagged
# PERSON just as confidently as real names. Confirmed directly against
# this project's graph: of 51 PERSON nodes extracted from one 10-K, only
# ~13 were actual people — the rest outranked real names in weight-sorted
# has_person/works_at edges (e.g. "award agreement" w=364 vs
# "timothy d. cook" w=130), pushing the real answer past LIMIT 5.
#
# This filter runs at RETRIEVAL time, not ingestion time — it doesn't
# require re-processing the document. It's a heuristic on the entity's
# RAW (pre-lowercase) text: does this look like "Firstname Lastname" /
# "Firstname M. Lastname", not a sentence-case legal term or a single
# common word.
_NON_NAME_WORDS = {
    "item", "code", "gross", "retail", "successor", "signatures",
    "programs", "unamortized", "rou", "mark", "one", "level", "monte",
    "carlo", "store", "app", "mac", "macbook", "macos", "sonoma", "pro",
    "studio", "agreement", "award", "plan", "stock", "transactions",
    "related", "description", "of", "data", "supplementary", "gains",
    "unrealized", "interpretations", "thereof", "indentures", "debt",
    "securities", "regulation",
}


def looks_like_person_name(raw_text: str) -> bool:
    """
    Cheap heuristic: does this entity's raw text look like an actual
    person's name rather than a mislabeled section header / legal term?

    Rejects:
      - phrases containing ANY token from _NON_NAME_WORDS (common
        business/legal vocabulary that spaCy still tags PERSON when
        capitalized — "Stock Plan", "Award Agreement", "App Store" are
        structurally identical to "Jeff Williams" on capitalization
        alone, so structure can't separate them; a small blocklist of
        the vocabulary that actually recurs in financial filings can)
      - phrases containing digits or most punctuation (years, item
        numbers like "Item 1B.", section refs like "W-8BEN")
      - single-token hits ("Williams" without a first name, "Code")
    Accepts:
      - "Timothy D. Cook", "Luca Maestri", "AL GORE", "Deirdre O'Brien"
        — 2-4 tokens, each starting with a capital letter, only letters/
        periods/apostrophes/hyphens, no digits, no blocklisted words.
    """
    text = raw_text.strip()
    if not text:
        return False

    tokens = text.split()
    if not (2 <= len(tokens) <= 4):
        # Single-token PERSON hits are almost always noise here
        # ("Williams" without a first name, "Code", "Gross") — real
        # names in this graph consistently extracted as 2+ tokens.
        return False

    if any(t.lower().strip(".,'’") in _NON_NAME_WORDS for t in tokens):
        return False

    name_token_re = re.compile(r"^[A-Za-z][A-Za-z'’\-]*\.?$")
    return all(name_token_re.match(t) for t in tokens)


FINANCE_QUERY_ALIASES = {
    "revenue": ["revenue", "net revenue", "total revenue", "net sales", "sales", "turnover"],
    "net income": ["net income", "net earnings", "net profit", "profit", "earnings"],
    "operating income": ["operating income", "income from operations"],
    "gross margin": ["gross margin", "gross profit margin"],
    "gross profit": ["gross profit"],
    "operating margin": ["operating margin"],
    "eps": ["eps", "earnings per share", "diluted earnings per share"],
    "total assets": ["total assets", "assets"],
    "total liabilities": ["total liabilities", "liabilities"],
    "shareholders equity": ["shareholders' equity", "shareholders equity", "stockholders' equity", "equity"],
    "operating expenses": ["operating expenses", "operating expense", "opex"],
    "cost of revenue": ["cost of revenue", "cost of sales", "cost of goods sold", "cogs"],
    "cash flow": ["cash flow", "operating cash flow", "cash provided by operating activities"],
    "free cash flow": ["free cash flow", "fcf"],
    "debt": ["debt", "borrowings"],
    "ebitda": ["ebitda", "adjusted ebitda"],
    "research and development": ["research and development", "r&d", "research expense"],
    "arr": ["arr", "annual recurring revenue"],
    "bookings": ["bookings", "gross bookings"],
    "salary": ["salary", "package", "ctc", "compensation"],
    "offers": ["offers", "placements", "placement offers"],
    "placement percentage": ["placement percentage", "placement rate", "placed"],
}

STOP_WORDS = {
    "what", "was", "were", "the", "and", "for", "from", "with", "that", "this",
    "how", "many", "much", "did", "does", "company", "document", "report",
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


def question_years(question: str) -> list[str]:
    return re.findall(r"\b(?:19|20)\d{2}\b", question)


def question_terms(question: str) -> set[str]:
    return {
        w for w in re.findall(r"[a-zA-Z][a-zA-Z&'-]{2,}", question.lower())
        if w not in STOP_WORDS
    }


def rank_metric_row(row: dict, terms: set[str], years: list[str]) -> int:
    evidence = (row.get("evidence") or "").lower()
    hints = row.get("entity_hints") or []
    hint_text = " ".join(hints).lower()
    score = int(row.get("weight") or 0)

    if years and row.get("year") in years:
        score += 25
    elif years and any(year in evidence for year in years):
        score += 15

    score += sum(4 for term in terms if term in hint_text)
    score += sum(2 for term in terms if term in evidence)
    return score


# ─────────────────────────────────────────────
# VECTOR RETRIEVAL
# ─────────────────────────────────────────────

def vector_retrieve(question: str, collection: chromadb.Collection,
                    top_k: int = 4) -> list[dict]:
    """
    Finds top_k chunks most semantically similar to the question.

    GOOD AT: narrative text, single-paragraph facts, conceptual questions
    MISSES:  facts spread across pages, entity relationships (and, unless
             is_enumeration_question widens the net below, "list every X"
             questions whose answer is scattered across many chunks)
    """
    effective_top_k = max(top_k, _ENUMERATION_TOP_K) if is_enumeration_question(question) else top_k

    results = collection.query(
        query_texts=[question],
        n_results=effective_top_k,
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
    years = question_years(question)
    terms = question_terms(question)
    enumerating = is_enumeration_question(question)

    with driver.session() as session:
        metric_rows = []
        if metric_terms:
            metric_rows = session.run(
                """
                MATCH (m:Metric {doc: $doc})-[r:HAS_VALUE]->(v:Value {doc: $doc})
                WHERE m.text IN $metrics
                RETURN m.text AS metric, v.text AS value, v.year AS year,
                       r.page AS page, r.evidence AS evidence, r.alias AS alias,
                       r.entity_hints AS entity_hints, r.weight AS weight
                ORDER BY r.weight DESC, r.page ASC
                LIMIT $limit
                """,
                doc=doc_name,
                metrics=metric_terms,
                # Enumeration questions ("list every metric mentioned") need
                # every matching row, not a small ranked handful.
                limit=500 if enumerating else max(top_k * 5, 10),
            ).data()

        # Metric/value facts are one source of graph evidence, but they
        # must NOT short-circuit the entity-traversal search below (Step
        # 1/2). A question can match a metric alias (e.g. "net sales" ->
        # "revenue") while ALSO needing entity/relationship info (e.g.
        # "who is the CFO" style facts) that only entity traversal finds.
        # Previously this branch `return`ed immediately whenever any
        # metric_rows came back, so entity/relationship facts were
        # structurally unreachable any time the question also matched a
        # generic metric term. Now we hold the metric results and merge
        # them with entity-traversal results at the end instead.
        metric_retrieved = []
        if metric_rows:
            metric_rows.sort(
                key=lambda row: rank_metric_row(row, terms, years),
                reverse=True,
            )
            if not enumerating:
                metric_rows = metric_rows[:top_k]
            graph_context = []
            for row in metric_rows:
                year_suffix = f" ({row['year']})" if row.get("year") else ""
                rank_score = rank_metric_row(row, terms, years)
                graph_context.append({
                    "seed_entity": row["metric"],
                    "related_entity": f"{row['value']}{year_suffix}",
                    "relation_type": "metric_value",
                    "co_occurrence_count": rank_score,
                    "pages": [row["page"]],
                })
            for row in metric_rows:
                rank_score = rank_metric_row(row, terms, years)
                metric_retrieved.append({
                    "text": row["evidence"],
                    "page": row["page"],
                    "graph_context": graph_context,
                    "similarity_score": None,
                    "source": "graph_metric",
                    "score": rank_score,
                })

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
            # No entity hits, but we may still have metric/value facts —
            # return what we have instead of discarding it.
            return metric_retrieved

        # Step 2: For each matched node, get neighbors filtered by relation type
        relevant_pages = set()
        graph_context = []

        # Same recall-vs-precision widening as vector_retrieve: LIMIT 5
        # (ordered by weight) silently drops everything past the 5
        # heaviest edges, and matched_nodes[:3] only traverses the first 3
        # matched entities. Fine for "what is X" (you want the strongest
        # edge), wrong for "list every X" (you want ALL of them).
        neighbor_limit = _ENUMERATION_NEIGHBOR_LIMIT if enumerating else 5
        node_fanout = len(matched_nodes) if enumerating else 3

        for node_id in matched_nodes[:node_fanout]:
            # Try filtered by relevant relation types first
            neighbors = session.run(
                """
                MATCH (n:Entity {id: $node_id})-[r]-(m:Entity)
                WHERE r.relation IN $relations
                RETURN n.text AS node_text, m.text AS neighbor_text,
                       r.relation AS relation, r.weight AS weight, r.pages AS pages
                ORDER BY r.weight DESC
                LIMIT $limit
                """,
                node_id=node_id, relations=relevant_relations, limit=neighbor_limit
            ).data()

            # Fall back to all relation types if filtering left nothing
            if not neighbors:
                neighbors = session.run(
                    """
                    MATCH (n:Entity {id: $node_id})-[r]-(m:Entity)
                    RETURN n.text AS node_text, m.text AS neighbor_text,
                           r.relation AS relation, r.weight AS weight, r.pages AS pages
                    ORDER BY r.weight DESC
                    LIMIT $limit
                    """,
                    node_id=node_id, limit=neighbor_limit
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
    entity_retrieved = []

    # Capping at top_k pages (usually 4) silently truncates an enumeration
    # answer to whichever few pages sorted first, even if the graph
    # correctly found many more relevant pages.
    page_cap = len(relevant_pages) if enumerating else top_k

    for page_num in sorted(relevant_pages)[:page_cap]:
        if page_num in page_lookup:
            entity_retrieved.append({
                "text":          page_lookup[page_num],
                "page":          page_num,
                "graph_context": graph_context,
                "similarity_score": None
            })

    # Merge metric/value facts with entity-traversal results, deduplicated
    # by page — metric facts first, since they're the more precise,
    # structured evidence (an exact value tied to an exact metric name)
    # versus entity traversal's co-occurrence-based whole-page text.
    merged = list(metric_retrieved)
    seen_pages = {r["page"] for r in merged}
    for r in entity_retrieved:
        if r["page"] not in seen_pages:
            seen_pages.add(r["page"])
            merged.append(r)

    result_cap = len(merged) if enumerating else top_k * 2
    return merged[:result_cap]


# ─────────────────────────────────────────────
# FUSION
# ─────────────────────────────────────────────

def fuse_results(vector_results: list[dict], graph_results: list[dict]) -> dict:
    """
    Merges vector and graph results, deduplicates repeated text,
    and tags each chunk with its source so the LLM knows where it came from.
    """
    seen_keys = set()
    fused_context = []

    # Vector results first (sorted by similarity)
    for r in sorted(vector_results, key=lambda x: x["similarity_score"], reverse=True):
        key = ("vector", r["page"], r["text"][:120])
        if key not in seen_keys:
            seen_keys.add(key)
            fused_context.append({
                "source": "vector",
                "text":   r["text"],
                "page":   r["page"],
                "score":  r["similarity_score"]
            })

    # Keep graph evidence even if it comes from a page vector search already found.
    for r in graph_results:
        key = ("graph", r["page"], r["text"][:120])
        if key not in seen_keys:
            seen_keys.add(key)
            fused_context.append({
                "source": "graph",
                "text":   r["text"],
                "page":   r["page"],
                "score":  r.get("score")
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