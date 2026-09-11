# FusionRag: Finance RAG Explorer

This project is a Python-based Retrieval-Augmented Generation (RAG) application for annual reports and financial PDFs. It compares three retrieval styles side by side:

- Vector RAG: semantic search over text chunks
- Graph RAG: entity/relationship reasoning over a knowledge graph
- Fusion RAG: combines both sources before answering

The goal is to help users ask finance questions such as revenue, company relationships, percentages, leadership, locations, and trends, while checking whether the answer is actually supported by the source document.

---

## 1. What this project does

The app allows a user to:

1. Upload a PDF annual report
2. Extract all text from the document
3. Split the text into chunks for vector search
4. Build a knowledge graph of entities and relationships in Neo4j
5. Ask a question
6. Retrieve relevant context from:
   - semantic vector search
   - graph-based entity search
   - a merged fusion result
7. Generate answers with GPT-4o
8. Automatically verify each factual claim against the retrieved document chunks
9. Re-prompt if the answer is not faithful enough

This is useful in financial analysis because reports contain both:

- explicit numerical facts and narrative text
- cross-entity relationships such as company → revenue, company → location, person → role, date → percentage

A pure vector search can miss relationship-based answer patterns, while a pure graph-based approach may miss textual context. Fusion helps combine both strengths.

---

## 2. Architecture overview

```mermaid
graph TD
A[Uploaded PDF Annual Report] --> B[PyMuPDF text extraction]
B --> C[Chunking]
C --> D[ChromaDB vector index]
C --> E[spaCy NER entity extraction]
E --> F[Neo4j knowledge graph]
D --> G[Vector Retrieval]
F --> H[Graph Retrieval]
G --> I[Fusion Layer]
H --> I
I --> J[GPT-4o answer generation]
J --> K[Hallucination / claim checker]
K --> L{Faithfulness >= threshold?}
L -- Yes --> M[Final answer]
L -- No --> N[Reprompt with constraints]
N --> J
```

The architecture has four major layers:

1. Data ingestion layer
2. Retrieval layer
3. Generation layer
4. Verification and correction layer

---

## 3. Main technologies used

### Programming language

- Python 3.11 is the main language used throughout the project

### UI

- Streamlit for the front-end dashboard
- The app is run through the browser at port 8501

### AI / LLM

- OpenAI Python SDK
- GPT-4o is used for:
  - answer generation
  - fact extraction from responses
  - claim verification against document evidence

### Vector store

- ChromaDB
- Stores text chunks and their embeddings
- Uses sentence-transformers with the model all-MiniLM-L6-v2
- Search is cosine similarity based

### Graph database

- Neo4j
- Stores entities as nodes and relationships as typed edges
- Example relationships:
  - has_value
  - has_percentage
  - has_person
  - works_at
  - reported_in
  - located_in
  - related_to

### NLP / extraction

- spaCy for named entity recognition
- PyMuPDF for PDF parsing
- Regex normalization for financial entity cleanup

### Containers / infrastructure

- Docker
- Docker Compose
- Neo4j runs in a container
- The app runs as a container too

### Other libraries

- python-dotenv for environment variables
- pandas (present, though not central to the app logic)
- sentence-transformers for embeddings

---

## 4. Project structure

```text
FusionRag/
├── app.py                  # Main Streamlit application
├── docker-compose.yml      # Neo4j + app container setup
├── Dockerfile              # App container build
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── rag/
│   ├── ingest.py           # PDF ingestion, chunking, embeddings, graph building
│   ├── retriever.py        # Vector retrieval, graph retrieval, fusion logic
│   ├── generator.py        # LLM answer generation
│   ├── scorer.py           # Claim extraction and hallucination scoring
│   ├── reprompt.py         # A constrained re-answer flow if score is low
│   └── __init__.py
├── data/
│   └── chroma_db/          # Chroma persistence folder
└── .env                    # Environment file with API key (not always committed)
```

---

## 5. How the system works end-to-end

### Step 1: User uploads a PDF

The app in [app.py](app.py) uses Streamlit to upload a PDF. Once uploaded, the user clicks Ingest Document.

### Step 2: PDF text extraction

In [rag/ingest.py](rag/ingest.py), the function extract_text_from_pdf reads the PDF page by page using PyMuPDF. It keeps the page numbers so later answers can point back to source pages.

### Step 3: Chunking for vector search

The text is broken into overlapping chunks using a chunk size of around 500 characters and an overlap of 50 characters. This improves retrieval quality and avoids splitting important facts across boundaries.

### Step 4: Vector index creation

Each chunk is embedded using SentenceTransformer and stored in ChromaDB.

This gives the project a semantic memory:

- question → embed question
- compare against chunk embeddings
- get top-k nearest chunks by cosine similarity

### Step 5: Knowledge graph extraction

The same document pages are analyzed with spaCy NER to find entities like:

- organizations
- people
- percentages
- money values
- dates
- countries
- raw numbers

The project then creates a graph in Neo4j where:

- each entity becomes a node
- related entities on the same page are connected by typed edges
- connection strength is tracked with a weight count
- page numbers are stored on edges so the app can retrieve the source pages later

Example typed relations:

- Accenture — has_value — 31
- Computer Science — has_percentage — 93.33%
- Person — works_at — Organization
- Company — reported_in — Year

### Step 6: Querying the system

When the user asks a question, [app.py](app.py) calls:

- vector_retrieve(question, collection, top_k)
- graph_retrieve(question, driver, doc_name, pages, top_k)
- fuse_results(vector_results, graph_results)

---

## 6. How retrieval works

### 6.1 Vector retrieval

The vector retriever is implemented in [rag/retriever.py](rag/retriever.py).

It uses ChromaDB query APIs:

```python
results = collection.query(
    query_texts=[question],
    n_results=top_k,
    include=["documents", "metadatas", "distances"]
)
```

These results are ranked by semantic similarity.

This works well for:

- narrative explanation
- general context questions
- conceptual “what happened” questions
- direct fact lookup in nearby text

It is weaker for:

- relational reasoning
- questions involving multiple entities
- cross-page factual connections

### 6.2 Graph retrieval

The graph retriever uses Neo4j and question intent detection.

Before querying, the code inspects the wording of the question:

- “how many” → prioritize has_value
- “percentage” or “%” → prioritize has_percentage
- “who” or “CEO” → prioritize has_person / works_at
- “where” → prioritize located_in
- “when” or “year” → prioritize reported_in

This is done in detect_question_intent.

Then it:

1. Finds entities in the current document matching the question
2. Looks up their neighboring nodes in Neo4j
3. Filters by relevant relation types
4. Collects page numbers from those relationships
5. Retrieves the corresponding page text

This is good for:

- entity connectedness
- company-to-number relationships
- leadership and organization relations
- multi-entity comparisons

### 6.3 Fusion retrieval

Fusion combines both sources into one context.

The main idea is:

- keep the strongest vector snippets first
- add graph-only pages that were not already retrieved
- deduplicate by page
- build a single merged context string with source labels

This lets the answer generator use both semantic context and relational context together.

---

## 7. How answer generation works

The LLM prompt is built in [rag/generator.py](rag/generator.py).

The app creates three separate answers:

- vector answer
- graph answer
- fusion answer

Each one is generated by calling the OpenAI chat completion API with a constrained financial prompt.

Prompt behavior:

- answer only from the provided context
- do not infer facts not in the document
- be precise with numbers
- if information is missing, say “Not found in document.”

This setup helps the app compare which retrieval strategy is strongest for each question.

---

## 8. Hallucination checking and verification

This is one of the most important parts of the project.

After the fusion answer is generated, [rag/scorer.py](rag/scorer.py) checks whether the response is grounded in the actual document.

### How it works

1. The answer is split into atomic claims using GPT-4o
2. Each claim is checked against the source chunks
3. The claim is marked as:
   - SUPPORTED
   - CONTRADICTED
   - NOT_FOUND
4. A faithfulness score is computed as:

$$
\text{faithfulness score} = \frac{\text{supported claims}}{\text{total claims}}
$$

The result is shown with a breakdown for each claim and the exact evidence that supported or contradicted it.

This is important because LLMs often sound confident even when they are wrong. This project explicitly checks the answer against the source document before trusting it.

---

## 9. Reprompting logic

If the faithfulness score falls below the threshold, the app triggers the reprompt pipeline in [rag/reprompt.py](rag/reprompt.py).

The idea is:

- tell the model not to repeat failed claims
- provide only evidence-backed context
- re-ask the question with strong constraints
- retry up to a small number of attempts

This is a lightweight self-correction loop that improves answer grounding without requiring a fully retrained model.

---

## 10. Data flow inside the app

The actual app flow in [app.py](app.py) is:

1. Load environment variables
2. Connect Neo4j using a reusable driver
3. Let the user upload a PDF
4. Ingest and index the document
5. Store document metadata in Streamlit session state
6. Ask a question
7. Run vector retrieval and graph retrieval
8. Fuse both contexts
9. Generate 3 answers
10. Score the final fused answer
11. Optionally reprompt if the score is too low

This gives the user a comparison dashboard with the three answer modes side by side and a claim-level truth check.

---

## 11. Why this is called FusionRag

The name comes from combining two retrieval strategies:

- Vector retrieval gives semantic similarity and contextual depth
- Graph retrieval gives relational understanding and entity-linked facts
- Fusion combines them to get more complete answers for complex factual questions

This is especially useful in finance documents where numbers, relationships, and narrative explanation all matter.

---

## 12. Example question types

This project is particularly strong on questions like:

- What was the total revenue and how did it change year-over-year?
- Who is the CEO of the company?
- Which company had the highest number of offers?
- What percentage of students were placed in Computer Science?
- Which cities or countries are mentioned in relation to the company?
- What was the salary trend across fiscal years?

Examples of where each mode wins:

- Vector RAG wins for direct narrative fact questions
- Graph RAG wins for entity-relationship queries
- Fusion wins for multi-part or cross-linked financial questions

---

## 13. Runtime setup

### Local Python setup

```bash
cd FusionRag
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

### Docker setup

```bash
cd FusionRag
docker compose up --build
```

This starts:

- Neo4j database on ports 7474 and 7687
- the Streamlit app on port 8501

---

## 14. Important configuration notes

The project depends on environment variables such as:

- OPENAI_API_KEY
- NEO4J_URI
- NEO4J_USER
- NEO4J_PASSWORD

The Neo4j service in [docker-compose.yml](docker-compose.yml) is configured so the app can connect to the graph database in the Docker network.

---

## 15. Summary

This project is a full-stack Python RAG application for financial document analysis. It combines:

- PDF extraction
- document chunking
- vector search
- graph reasoning
- LLM answer generation
- factual verification
- automatic reprompting

It is designed to compare retrieval strategies and to make LLM answers more trustworthy for financial data.

In short, the project is not just a chatbot over a PDF. It is a grounded document reasoning system that tries to answer questions based on facts, relationships, and evidence rather than just text similarity alone.

