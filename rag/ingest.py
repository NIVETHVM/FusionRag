"""
MODULE 1: INGESTION
===================
What this file does:
  1. Takes a PDF (annual report, 10-K, etc.)
  2. Extracts raw text page by page using PyMuPDF
  3. Splits text into overlapping chunks  --> feeds Vector RAG
  4. Embeds each chunk and stores in ChromaDB (Vector index)
  5. Runs spaCy NER to find named entities
  6. Builds a typed knowledge graph using NetworkX --> feeds Graph RAG

Improvements over v1:
  - CARDINAL added as entity type (captures offer counts like "31", "45")
  - Typed edges (has_value, has_percentage, reported_in, etc.)
  - Entity text normalization (deduplicates "31" vs "31 offers")
  - en_core_web_lg for better NER accuracy
"""

import fitz
import re
import spacy
import chromadb
from chromadb.utils import embedding_functions
from collections import defaultdict
from neo4j import Driver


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
        )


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
      Each relationship also stores relation (lowercase label), weight (co-occurrence
      count) and pages (list of page numbers it was seen on) as properties, updated
      via MERGE ON CREATE / ON MATCH — same semantics as the old NetworkX version.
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

    with driver.session() as session:
        for page_data in pages:
            doc = nlp(page_data["text"])

            # Extract all entities from the whole page
            entities = []
            for ent in doc.ents:
                if ent.label_ not in FINANCE_ENTITY_TYPES:
                    continue
                normalized = normalize_entity_text(ent.text, ent.label_)
                if len(normalized) < 2:
                    continue
                entities.append({
                    "node_id": f"{doc_name}::{ent.label_}::{normalized}",
                    "label":   ent.label_,
                    "text":    normalized,
                    "raw":     ent.text.strip()
                })

            if not entities:
                continue

            # ── Write nodes (batched with UNWIND) ──
            node_rows = [
                {"id": e["node_id"], "label": e["label"], "text": e["text"],
                 "raw": e["raw"], "doc": doc_name}
                for e in entities
            ]
            session.run(
                """
                UNWIND $rows AS row
                MERGE (n:Entity {id: row.id})
                SET n.label = row.label, n.text = row.text,
                    n.raw = row.raw, n.doc = row.doc
                """,
                rows=node_rows
            )

            # ── Write edges, grouped by relation type ──
            # (grouped because relationship TYPE can't be parameterized in Cypher —
            #  it's interpolated into the query string, so we batch same-type edges
            #  together and only interpolate from our fixed, code-defined relation set)
            edges_by_relation = defaultdict(list)
            for i in range(len(entities)):
                for j in range(i + 1, len(entities)):
                    a = entities[i]["node_id"]
                    b = entities[j]["node_id"]
                    relation = get_relation(entities[i]["label"], entities[j]["label"])
                    edges_by_relation[relation].append({
                        "a": a, "b": b, "page": page_data["page"]
                    })

            for relation, rows in edges_by_relation.items():
                rel_type = relation.upper()
                session.run(
                    f"""
                    UNWIND $rows AS row
                    MATCH (a:Entity {{id: row.a}}), (b:Entity {{id: row.b}})
                    MERGE (a)-[r:{rel_type}]-(b)
                    ON CREATE SET r.weight = 1, r.pages = [row.page], r.relation = $relation
                    ON MATCH SET
                        r.weight = r.weight + 1,
                        r.pages = CASE WHEN row.page IN r.pages
                                       THEN r.pages ELSE r.pages + row.page END
                    """,
                    rows=rows, relation=relation
                )

        # ── Stats for this document ──
        node_count = session.run(
            "MATCH (n:Entity {doc: $doc}) RETURN count(n) AS c", doc=doc_name
        ).single()["c"]

        edge_count = session.run(
            "MATCH (:Entity {doc: $doc})-[r]-(:Entity {doc: $doc}) "
            "RETURN count(DISTINCT r) AS c", doc=doc_name
        ).single()["c"]

        print(f"  Knowledge graph built in Neo4j — {node_count} nodes, {edge_count} edges")

        print("  Sample edges (strongest):")
        sample = session.run(
            """
            MATCH (a:Entity {doc: $doc})-[r]-(b:Entity {doc: $doc})
            RETURN a.text AS a_text, r.relation AS relation, r.weight AS weight, b.text AS b_text
            ORDER BY r.weight DESC
            LIMIT 5
            """,
            doc=doc_name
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