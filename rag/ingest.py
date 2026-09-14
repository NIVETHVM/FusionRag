"""
MODULE 1: INGESTION
===================
What this file does:
  1. Takes a PDF (annual report, 10-K, etc.)
  2. Extracts raw text page by page using PyMuPDF
  3. Splits text into overlapping chunks  --> feeds Vector RAG
  4. Embeds each chunk and stores in ChromaDB (Vector index)
  5. Extracts finance metric/value evidence
  6. Runs spaCy NER to find named entities
  7. Builds a typed knowledge graph in Neo4j --> feeds Graph RAG

Improvements over v1:
  - CARDINAL added as entity type (captures offer counts like "31", "45")
  - Typed edges (has_value, has_percentage, reported_in, etc.)
  - Entity text normalization (deduplicates "31" vs "31 offers")
  - en_core_web_lg for better NER accuracy
"""

import fitz
import re
import threading
import time
import spacy
import chromadb
from chromadb.utils import embedding_functions
from collections import defaultdict
from neo4j import Driver
from neo4j.exceptions import TransientError

# Serialize Neo4j graph writes in this process. Streamlit can run two
# ingestions at once (second tab, rerun, double-click), and overlapping
# MERGE updates on the same relationship deadlock Forseti.
_GRAPH_WRITE_LOCK = threading.Lock()
_WRITE_RETRIES = 8
_WRITE_BATCH = 400


# ─────────────────────────────────────────────
# RELATION RULES
# ─────────────────────────────────────────────

# Defines what kind of relationship exists between two entity types.
# Key = (entity_type_A, entity_type_B), Value = relationship label.
# Order matters: put the more specific/meaningful type first.
#
# Example: ("ORG", "CARDINAL") → "has_value"
#   means: Accenture ── has_value ──> 31
#
# This replaces the old generic "co-occurs" edge with meaningful labels
# so the retriever can filter by relation type when answering questions.

RELATION_RULES = {
    ("ORG",     "CARDINAL"): "has_value",       # Accenture → 31 offers
    ("ORG",     "MONEY"):    "has_value",        # company → $4.2B revenue
    ("ORG",     "PERCENT"):  "has_percentage",   # CSE dept → 93.33% placed
    ("ORG",     "PERSON"):   "has_person",       # NIT Calicut → Tim Cook
    ("ORG",     "DATE"):     "reported_in",      # company → fiscal 2023
    ("ORG",     "GPE"):      "located_in",       # company → India
    ("ORG",     "ORG"):      "co_occurs_with",   # company ↔ company (same sentence)
    ("PERSON",  "ORG"):      "works_at",         # Tim Cook → Apple
    ("PERSON",  "CARDINAL"): "associated_with",  # CEO → 31 mentions
    ("GPE",     "CARDINAL"): "has_value",        # region → revenue figure
    ("GPE",     "PERCENT"):  "has_percentage",   # region → growth %
    ("DATE",    "CARDINAL"): "has_value",        # Q3 2023 → figure
    ("DATE",    "PERCENT"):  "has_percentage",   # year → growth rate
}

_ALLOWED_RELATIONS = set(RELATION_RULES.values()) | {"related_to"}

FINANCE_METRIC_ALIASES = {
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

_VALUE_RE = re.compile(
    r"(?:(?:[$€£₹]\s*)?\d[\d,]*(?:\.\d+)?\s*(?:million|billion|trillion|lakhs?|crores?|%|percent)?)",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_BARE_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")

# Entity types we capture — now includes CARDINAL for raw numbers
FINANCE_ENTITY_TYPES = {
    "ORG",      # companies, institutions
    "MONEY",    # "$4.2 billion"
    "PERCENT",  # "93.33%"
    "DATE",     # "fiscal 2023", "Q3"
    "GPE",      # countries, cities
    "PERSON",   # executives, people
    "PRODUCT",  # products, programmes
    "CARDINAL", # raw numbers: "31", "45", "695" — critical for offer counts
}


# ─────────────────────────────────────────────
# STEP 1: EXTRACT TEXT FROM PDF
# ─────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """
    Opens a PDF and returns text page by page.
    Page numbers are preserved so we can cite sources later.
    """
    doc = fitz.open(pdf_path)
    pages = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()

        if len(text.strip()) < 50:
            continue

        pages.append({
            "page": page_num + 1,
            "text": text.strip()
        })

    doc.close()
    print(f"  Extracted text from {len(pages)} pages")
    return pages


# ─────────────────────────────────────────────
# STEP 2: CHUNK
# ─────────────────────────────────────────────

def chunk_pages(pages: list[dict], chunk_size: int = 500, overlap: int = 50) -> list[dict]:
    """
    Splits each page into overlapping chunks for vector search.
    500 chars = roughly one financial fact with context.
    50 char overlap = no fact lost at chunk boundaries.
    """
    chunks = []
    chunk_id = 0

    for page_data in pages:
        text = page_data["text"]
        start = 0

        while start < len(text):
            chunk_text = text[start:start + chunk_size]

            if len(chunk_text.strip()) < 100:
                break

            chunks.append({
                "id": f"chunk_{chunk_id}",
                "text": chunk_text,
                "page": page_data["page"],
                "start_char": start
            })

            chunk_id += 1
            start += (chunk_size - overlap)

    print(f"  Created {len(chunks)} chunks from {len(pages)} pages")
    return chunks


# ─────────────────────────────────────────────
# STEP 3: VECTOR INDEX (ChromaDB)
# ─────────────────────────────────────────────

def build_vector_index(chunks: list[dict], collection_name: str,
                       persist_dir: str = "./data/chroma_db") -> chromadb.Collection:
    """
    Embeds each chunk and stores in ChromaDB for cosine similarity search.
    Uses all-MiniLM-L6-v2: fast, free, runs locally.
    """
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    client = chromadb.PersistentClient(path=persist_dir)

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{"page": c["page"], "start_char": c["start_char"]} for c in chunks]
    )

    print(f"  Vector index built — {len(chunks)} chunks embedded in ChromaDB")
    return collection


def get_vector_collection(collection_name: str,
                          persist_dir: str = "./data/chroma_db") -> chromadb.Collection:
    """
    Re-open a persisted Chroma collection by name.

    Streamlit reruns wipe live client handles stored in session_state,
    so query-time lookup by name is more reliable than keeping the
    Collection object from ingestion.
    """
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_collection(
        name=collection_name,
        embedding_function=embedding_fn,
    )


# ─────────────────────────────────────────────
# STEP 4: KNOWLEDGE GRAPH (spaCy + NetworkX)
# ─────────────────────────────────────────────

def normalize_entity_text(text: str, label: str) -> str:
    """
    Cleans up entity text so duplicates collapse into one node.

    WHY?
      Without this, "31", "31 offers", "031" become THREE separate nodes
      even though they all mean the same thing.
      After normalization they all become "31" — one node, stronger edges.

    Examples:
      CARDINAL: "31 offers" → "31"
      MONEY:    "$4.2 billion" → "4.2 billion" (keep unit, remove $)
      PERCENT:  "93.33%" → "93.33%"  (keep as-is, already clean)
      ORG:      "NIT Calicut " → "nit calicut" (lowercase, strip whitespace)
    """
    text = text.strip()

    if label == "CARDINAL":
        # Extract just the number, drop surrounding words like "offers", "students"
        nums = re.findall(r"[\d,\.]+", text)
        return nums[0].replace(",", "") if nums else text.lower()

    if label == "MONEY":
        # Remove currency symbols, keep number + unit
        cleaned = re.sub(r"[$€£₹]", "", text).strip()
        return cleaned.lower()

    if label == "PERCENT":
        # Already clean, just normalize whitespace
        return text.strip()

    # For ORG, PERSON, GPE, DATE, PRODUCT — lowercase and strip
    return text.lower().strip()


def split_evidence_sentences(text: str) -> list[str]:
    """Split PDF text into compact evidence snippets without requiring NLP models."""
    pieces = []
    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        pieces.extend(re.split(r"(?<=[.!?])\s+", line))
    return [s.strip() for s in pieces if len(s.strip()) >= 20]


def is_bare_year(value: str) -> bool:
    return bool(_BARE_YEAR_RE.match(value.strip()))


def is_percentage_value(value: str) -> bool:
    lowered = value.lower()
    return "%" in lowered or "percent" in lowered


def metric_accepts_value(metric: str, value: str) -> bool:
    if metric in {"gross margin", "operating margin", "placement percentage"}:
        return is_percentage_value(value)
    if metric in {"revenue", "net income", "operating income", "gross profit",
                  "total assets", "total liabilities", "shareholders equity",
                  "operating expenses", "cost of revenue", "cash flow",
                  "free cash flow", "debt", "ebitda", "research and development",
                  "arr", "bookings", "salary"}:
        return not is_percentage_value(value)
    return True


def extract_entity_hints(sentence: str) -> list[str]:
    hints = re.findall(r"\b[A-Z][A-Za-z&.'-]*(?:\s+[A-Z][A-Za-z&.'-]*){0,4}", sentence)
    return sorted({h.strip().lower() for h in hints if len(h.strip()) > 2})[:8]


def closest_values(sentence: str, alias: str, metric: str = "", limit: int = 2) -> list[str]:
    alias_match = re.search(re.escape(alias), sentence, re.IGNORECASE)
    if not alias_match:
        return []

    candidates = []
    for match in _VALUE_RE.finditer(sentence):
        value = match.group().strip()
        if is_bare_year(value):
            continue
        if metric and not metric_accepts_value(metric, value):
            continue
        distance = min(
            abs(match.start() - alias_match.end()),
            abs(alias_match.start() - match.end()),
        )
        candidates.append((distance, match.start(), value))

    candidates.sort(key=lambda item: (item[0], item[1]))
    return [value for _, _, value in candidates[:limit]]


def extract_finance_metric_facts(pages: list[dict], doc_name: str) -> list[dict]:
    """
    Finds metric/value/year facts with evidence text.

    This complements spaCy NER because financial metric labels like "revenue",
    "net income", and "operating margin" are usually not named entities.
    """
    facts = []
    seen = set()

    for page_data in pages:
        page_num = page_data["page"]
        for sentence in split_evidence_sentences(page_data["text"]):
            sentence_lower = sentence.lower()
            values = _VALUE_RE.findall(sentence)
            if not values:
                continue

            years = _YEAR_RE.findall(sentence)
            year = years[0] if years else ""

            for canonical, aliases in FINANCE_METRIC_ALIASES.items():
                matched_alias = next((a for a in aliases if a in sentence_lower), None)
                if not matched_alias:
                    continue

                fact_values = closest_values(sentence, matched_alias, canonical)
                for value in fact_values:
                    normalized_value = value.strip()
                    key = (canonical, normalized_value.lower(), year, page_num, sentence)
                    if key in seen:
                        continue
                    seen.add(key)
                    facts.append({
                        "doc": doc_name,
                        "metric_id": f"{doc_name}::METRIC::{canonical}",
                        "metric": canonical,
                        "alias": matched_alias,
                        "value_id": f"{doc_name}::VALUE::{canonical}::{normalized_value.lower()}::{year or 'no_year'}::{page_num}",
                        "value": normalized_value,
                        "year": year,
                        "page": page_num,
                        "evidence": sentence[:1000],
                        "entity_hints": extract_entity_hints(sentence),
                    })

    return facts


def get_relation(label_a: str, label_b: str) -> str:
    """
    Returns the relationship type for a pair of entity labels.

    Checks both orderings (A→B and B→A) since entity order in a
    sentence doesn't always match our RELATION_RULES key order.

    Falls back to "related_to" if no specific rule matches.
    """
    return (
        RELATION_RULES.get((label_a, label_b)) or
        RELATION_RULES.get((label_b, label_a)) or
        "related_to"
    )

def ensure_constraints(driver: Driver) -> None:
    """
    Creates a uniqueness constraint on Entity.id if it doesn't already exist.
    Safe to call every ingestion — Neo4j no-ops if it's already there.
    """
    with driver.session() as session:
        session.run(
            "CREATE CONSTRAINT entity_id IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE e.id IS UNIQUE"
        ).consume()
        session.run(
            "CREATE CONSTRAINT metric_id IF NOT EXISTS "
            "FOR (m:Metric) REQUIRE m.id IS UNIQUE"
        ).consume()
        session.run(
            "CREATE CONSTRAINT value_id IF NOT EXISTS "
            "FOR (v:Value) REQUIRE v.id IS UNIQUE"
        ).consume()


def _run_write_with_retry(session, work) -> None:
    """Retry Neo4j writes on deadlock / transient errors (official driver pattern)."""
    last_error = None
    for attempt in range(_WRITE_RETRIES):
        try:
            session.execute_write(work)
            return
        except TransientError as exc:
            last_error = exc
            time.sleep(0.2 * (2 ** attempt))
    raise last_error


def _chunks(rows: list, size: int):
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


def build_knowledge_graph(pages: list[dict], doc_name: str, driver: Driver) -> dict:
    """
    Builds a knowledge graph by connecting entities that co-occur on the same PAGE,
    and writes it directly into Neo4j (instead of an in-memory NetworkX graph).

    Page-level is better for annual reports — each page is tightly scoped to one topic.
    Keeps typed edges and CARDINAL support from v2.

    NODE SCOPING:
      Node ids are prefixed with doc_name (f"{doc_name}::{label}::{normalized}")
      so multiple documents can share the same Neo4j instance without entities
      from different reports merging into one node.

    EDGE MODEL:
      Relationship type in Neo4j = relation.upper(), e.g. HAS_VALUE, HAS_PERCENTAGE.
      Edges are stored as a single directed relationship with canonical
      endpoint order (smaller entity id → larger id). That keeps lock
      acquisition ordered and avoids Forseti deadlocks from undirected MERGE.
      Properties: relation (lowercase label), weight, pages.
    """
    print("  Loading spaCy model...")
    try:
        nlp = spacy.load("en_core_web_lg")
    except OSError:
        print("  Falling back to en_core_web_sm")
        try:
            nlp = spacy.load("en_core_web_sm")
        except OSError:
            raise OSError("No spaCy model found. Run: python -m spacy download en_core_web_sm")

    ensure_constraints(driver)

    nodes_by_id = {}
    # (relation, src_id, dst_id) -> {weight, pages}
    edge_agg = {}

    for page_data in pages:
        doc = nlp(page_data["text"])
        page_entities = {}
        for ent in doc.ents:
            if ent.label_ not in FINANCE_ENTITY_TYPES:
                continue
            normalized = normalize_entity_text(ent.text, ent.label_)
            if len(normalized) < 2:
                continue
            node_id = f"{doc_name}::{ent.label_}::{normalized}"
            page_entities[node_id] = {
                "node_id": node_id,
                "label": ent.label_,
                "text": normalized,
                "raw": ent.text.strip(),
            }
            nodes_by_id[node_id] = page_entities[node_id]

        entities = list(page_entities.values())
        if len(entities) < 2:
            continue

        page_num = page_data["page"]
        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                a, b = entities[i], entities[j]
                if a["node_id"] == b["node_id"]:
                    continue
                relation = get_relation(a["label"], b["label"])
                if relation not in _ALLOWED_RELATIONS:
                    relation = "related_to"
                src, dst = a["node_id"], b["node_id"]
                if src > dst:
                    src, dst = dst, src
                key = (relation, src, dst)
                bucket = edge_agg.get(key)
                if bucket is None:
                    edge_agg[key] = {"weight": 1, "pages": {page_num}}
                else:
                    bucket["weight"] += 1
                    bucket["pages"].add(page_num)

    node_rows = [
        {"id": n["node_id"], "label": n["label"], "text": n["text"],
         "raw": n["raw"], "doc": doc_name}
        for n in nodes_by_id.values()
    ]
    metric_rows = extract_finance_metric_facts(pages, doc_name)
    edges_by_relation = defaultdict(list)
    for (relation, src, dst), meta in edge_agg.items():
        edges_by_relation[relation].append({
            "a": src,
            "b": dst,
            "weight": meta["weight"],
            "pages": sorted(meta["pages"]),
        })
    node_rows.sort(key=lambda n: n["id"])
    for rows in edges_by_relation.values():
        rows.sort(key=lambda r: (r["a"], r["b"]))

    with _GRAPH_WRITE_LOCK, driver.session() as session:
        def delete_doc(tx):
            tx.run(
                "MATCH (n {doc: $doc}) DETACH DELETE n",
                doc=doc_name,
            ).consume()

        _run_write_with_retry(session, delete_doc)

        for batch in _chunks(node_rows, _WRITE_BATCH):
            def write_nodes(tx, rows=batch):
                tx.run(
                    """
                    UNWIND $rows AS row
                    MERGE (n:Entity {id: row.id})
                    SET n.label = row.label, n.text = row.text,
                        n.raw = row.raw, n.doc = row.doc
                    """,
                    rows=rows,
                ).consume()

            _run_write_with_retry(session, write_nodes)

        for batch in _chunks(metric_rows, _WRITE_BATCH):
            def write_metric_facts(tx, rows=batch):
                tx.run(
                    """
                    UNWIND $rows AS row
                    MERGE (m:Metric {id: row.metric_id})
                    SET m.text = row.metric, m.doc = row.doc
                    MERGE (v:Value {id: row.value_id})
                    SET v.text = row.value, v.year = row.year, v.doc = row.doc
                    MERGE (m)-[r:HAS_VALUE]->(v)
                    SET r.relation = 'metric_value',
                        r.alias = row.alias,
                        r.year = row.year,
                        r.page = row.page,
                        r.pages = [row.page],
                        r.evidence = row.evidence,
                        r.entity_hints = row.entity_hints,
                        r.weight = 10
                    """,
                    rows=rows,
                ).consume()

            _run_write_with_retry(session, write_metric_facts)

        for relation, rows in edges_by_relation.items():
            rel_type = relation.upper()
            for batch in _chunks(rows, _WRITE_BATCH):
                def write_edges(tx, rel=rel_type, rel_name=relation, edge_rows=batch):
                    tx.run(
                        f"""
                        UNWIND $rows AS row
                        MATCH (a:Entity {{id: row.a}}), (b:Entity {{id: row.b}})
                        MERGE (a)-[r:{rel}]->(b)
                        SET r.weight = row.weight,
                            r.pages = row.pages,
                            r.relation = $relation
                        """,
                        rows=edge_rows,
                        relation=rel_name,
                    ).consume()

                _run_write_with_retry(session, write_edges)

        node_count = session.run(
            "MATCH (n {doc: $doc}) RETURN count(n) AS c", doc=doc_name
        ).single()["c"]

        edge_count = session.run(
            "MATCH (a {doc: $doc})-[r]->(b {doc: $doc}) "
            "RETURN count(r) AS c", doc=doc_name
        ).single()["c"]

        print(f"  Knowledge graph built in Neo4j — {node_count} nodes, {edge_count} edges")
        print(f"  Extracted {len(metric_rows)} finance metric facts")

        print("  Sample edges (strongest):")
        sample = session.run(
            """
            MATCH (a:Entity {doc: $doc})-[r]->(b:Entity {doc: $doc})
            RETURN a.text AS a_text, r.relation AS relation, r.weight AS weight, b.text AS b_text
            ORDER BY r.weight DESC
            LIMIT 5
            """,
            doc=doc_name,
        )
        for row in sample:
            print(f"    {row['a_text']} ── {row['relation']}(w:{row['weight']}) ──> {row['b_text']}")

    return {"nodes": node_count, "edges": edge_count}

# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def ingest_document(pdf_path: str, doc_name: str, driver: Driver) -> dict:
    """
    Full ingestion pipeline. Vector index lives in ChromaDB (local, persisted).
    Knowledge graph lives in Neo4j (driver passed in, connected to a container).
    """
    print(f"\n{'='*50}")
    print(f"Ingesting: {doc_name}")
    print(f"{'='*50}")

    print("\n[1/4] Extracting text from PDF...")
    pages = extract_text_from_pdf(pdf_path)

    print("\n[2/4] Splitting into chunks...")
    chunks = chunk_pages(pages)

    print("\n[3/4] Building vector index (ChromaDB)...")
    collection = build_vector_index(chunks, collection_name=doc_name)

    print("\n[4/4] Building knowledge graph (Neo4j)...")
    graph_stats = build_knowledge_graph(pages, doc_name, driver)

    print(f"\n{'='*50}")
    print(f"Ingestion complete!")
    print(f"  Chunks in vector index : {len(chunks)}")
    print(f"  Nodes in graph         : {graph_stats['nodes']}")
    print(f"  Edges in graph         : {graph_stats['edges']}")
    print(f"{'='*50}\n")

    return {
        "collection": collection,
        "doc_name": doc_name,
        "graph_stats": graph_stats,
        "chunks": chunks,
        "pages": pages
    }


# ─────────────────────────────────────────────
# TEST — run: python rag/ingest.py
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import os
    from neo4j import GraphDatabase

    test_pdf = "sample_report.pdf"

    if not os.path.exists(test_pdf):
        print("Creating a small test PDF...")
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), (
            "NIT Calicut Placement Report 2024-25\n"
            "Accenture made 31 offers to B.Tech students.\n"
            "Bharat Electronics Limited made 45 offers in 2024.\n"
            "B.Tech Computer Science had a placement percentage of 93.33%.\n"
            "The average salary for UG students was 12.40 lakhs.\n"
            "Deloitte and Larsen & Toubro each made over 30 offers."
        ))
        doc.save(test_pdf)
        doc.close()

    neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password = os.getenv("NEO4J_PASSWORD", "password")

    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
    driver.verify_connectivity()

    try:
        result = ingest_document(test_pdf, "test_doc", driver)

        print("\nSample graph edges (from Neo4j):")
        with driver.session() as session:
            rows = session.run(
                """
                MATCH (a:Entity {doc: $doc})-[r]-(b:Entity {doc: $doc})
                RETURN a.text AS a_text, r.relation AS relation, r.weight AS weight, b.text AS b_text
                ORDER BY r.weight DESC
                LIMIT 8
                """,
                doc="test_doc"
            )
            for row in rows:
                print(f"  {row['a_text']} ── {row['relation']}(w:{row['weight']}) ──> {row['b_text']}")
    finally:
        driver.close()
