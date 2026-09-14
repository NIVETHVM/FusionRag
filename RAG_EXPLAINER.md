# FusionRag Explanation

This document explains how Vector RAG, Graph RAG, Fusion RAG, hallucination scoring, and reprompting work in this project.

It also explains why Vector RAG often gives better results than Graph RAG in the current system, what was improved, and why Fusion RAG is usually stronger than either method alone.

---

## 1. Full Pipeline Overview

FusionRag takes a financial PDF and builds two retrieval systems from it:

1. **Vector index**
   - The PDF is split into text chunks.
   - Each chunk is embedded using `all-MiniLM-L6-v2`.
   - Chunks are stored in ChromaDB.
   - A user question retrieves the most semantically similar chunks.

2. **Graph index**
   - The PDF text is processed with spaCy NER.
   - Named entities such as organizations, dates, money values, percentages, people, products, and raw numbers become graph nodes.
   - Co-occurring entities are connected with typed relationships in Neo4j.
   - We also added finance-specific metric extraction for terms spaCy usually misses, such as revenue, EBITDA, free cash flow, R&D, ARR, bookings, salary, offers, and placement percentage.

At query time, the app runs:

```text
Question
  -> Vector retrieval
  -> Graph retrieval
  -> Fusion of both contexts
  -> LLM answer generation
  -> Hallucination / faithfulness scoring
```

---

## 2. Vector RAG Prompt Flow

Vector RAG starts by searching ChromaDB for chunks that are semantically close to the question.

In `app.py`, the Vector context is built like this:

```python
vector_context = "\n\n".join(r["text"] for r in vector_results)
```

Then the app calls:

```python
vector_answer = generate_answer(question, vector_context, client, mode="vector")
```

The prompt is created in `rag/generator.py`.

System prompt:

```text
You are a financial analyst assistant.
Answer questions based ONLY on the provided document context.
If the information is not in the context, say "Not found in document."
Be precise with numbers — do not round or approximate figures.
```

User prompt:

```text
Context from document:
{vector_context}

Question: {question}

Answer based only on the context above:
```

### What the model sees in Vector RAG

The model sees raw document chunks retrieved by semantic similarity.

Example:

```text
Context from document:
Net sales were $383.3 billion in 2023 compared to $394.3 billion in 2022...

Question: What was revenue in 2023?

Answer based only on the context above:
```

### Why Vector RAG works well

Vector RAG is strong because annual reports are mostly natural language and tables converted into text. If the relevant paragraph says "net sales were $383.3 billion", vector search can usually retrieve that chunk even if the user asks "what was revenue?"

Vector RAG is good for:

- direct factual questions
- summaries
- narrative explanations
- risk factors
- business segment descriptions
- questions where the answer exists in one paragraph or nearby text

---

## 3. Graph RAG Prompt Flow

Graph RAG does not directly search all text chunks first. It searches Neo4j.

There are now two graph layers:

1. **spaCy entity graph**
2. **finance metric graph**

### 3.1 spaCy Entity Graph

spaCy detects entities such as:

```text
ORG
MONEY
PERCENT
DATE
GPE
PERSON
PRODUCT
CARDINAL
```

These become `Entity` nodes in Neo4j.

Example:

```text
Apple -> ORG
$383.3 billion -> MONEY
2023 -> DATE
Tim Cook -> PERSON
```

The system then connects entities that appear on the same page.

Example:

```text
Apple -- has_value --> $383.3 billion
Apple -- reported_in --> 2023
Tim Cook -- works_at --> Apple
```

The relation labels are inferred from entity types.

For example:

```python
("ORG", "MONEY") -> "has_value"
("ORG", "PERCENT") -> "has_percentage"
("PERSON", "ORG") -> "works_at"
("ORG", "DATE") -> "reported_in"
```

### 3.2 Finance Metric Graph

spaCy does not reliably detect financial concepts such as:

```text
revenue
net income
operating income
gross margin
EBITDA
free cash flow
R&D
ARR
bookings
salary
offers
placement percentage
```

These are not traditional named entities. They are domain-specific metrics.

So we added custom extraction in `rag/ingest.py`.

The extractor searches for finance metric aliases and nearby values.

Example sentence:

```text
Revenue increased 8% to $383.3 billion in 2023.
```

The improved extractor avoids treating `2023` as the value, and it avoids using `8%` as the revenue value. For revenue-like metrics, it prefers money-like values such as `$383.3 billion`.

The graph now stores:

```text
Metric(revenue) -- HAS_VALUE --> Value($383.3 billion)
```

The edge also stores:

```text
page
year
alias
evidence sentence
entity hints
weight
```

This is much better than only knowing that some entities appeared on the same page.

### 3.3 Graph RAG Question Flow

When the user asks a question, `graph_retrieve()` does this:

1. Detects question intent.
2. Detects finance metric terms.
3. Looks for matching `Metric` nodes first.
4. Ranks metric facts by:
   - requested year
   - entity/segment terms in the question
   - entity hints stored from the evidence
   - evidence text overlap
5. Returns exact evidence snippets.
6. If no metric facts are found, falls back to the older spaCy entity graph.

Graph context is then built:

```python
graph_context = "\n\n".join(r["text"] for r in graph_results)
```

Then the same generator prompt is used:

```python
graph_answer = generate_answer(question, graph_context, client, mode="graph")
```

So the Graph RAG prompt is structurally the same as Vector RAG. The difference is the context.

Vector gives semantically similar chunks.

Graph gives graph-selected evidence.

---

## 4. Fusion RAG Prompt Flow

Fusion RAG combines Vector RAG and Graph RAG.

In `app.py`:

```python
fusion_data = fuse_results(vector_results, graph_results)
fusion_context = fusion_data["context_string"]
fusion_answer = generate_answer(question, fusion_context, client, mode="fusion")
```

The fused context contains labelled evidence:

```text
[VECTOR | page 10] similarity=0.82
...

[GRAPH | page 10] similarity=35
...
```

The final prompt is:

```text
Context from document:
{fusion_context}

Question: {question}

Answer based only on the context above:
```

### Why Fusion is better

Fusion is better because it combines two different strengths:

Vector RAG finds relevant text by meaning.

Graph RAG finds structured facts and relationships.

Vector may find the right paragraph, but miss a relationship spread across the document.

Graph may find the exact metric-value evidence, but miss the broader explanation.

Fusion gives the LLM both:

```text
semantic context + structured graph evidence
```

This usually produces answers that are more complete and better grounded.

---

## 5. Hallucination Scoring Prompt

After answers are generated, the scorer checks whether the answer is faithful to the retrieved source.

The scoring pipeline has two prompts:

1. claim extraction prompt
2. claim verification prompt

### 5.1 Claim Extraction Prompt

The answer is broken into small factual claims.

Prompt:

```text
Break this answer into individual, atomic, verifiable claims.
Each claim should be one specific fact that could be checked against a document.
Focus on: numbers, percentages, names, dates, and specific assertions.
Ignore vague statements like "the company faces challenges".

Answer to break down:
{answer}

Return ONLY a numbered list of claims, one per line. No preamble.
Example format:
1. Revenue was $383.3 billion
2. Revenue grew 8% year-over-year
3. Tim Cook is the CEO
```

Example answer:

```text
Revenue was $383.3 billion in 2023, down from $394.3 billion in 2022.
```

Extracted claims:

```text
1. Revenue was $383.3 billion in 2023
2. Revenue was $394.3 billion in 2022
3. Revenue decreased from 2022 to 2023
```

### 5.2 Claim Verification Prompt

Each claim is checked against source chunks.

Prompt:

```text
You are a fact-checker for financial documents.

Given ONLY the source passages below, determine if the claim is:
- SUPPORTED: the source explicitly states this (numbers must match exactly)
- CONTRADICTED: the source states something different
- NOT_FOUND: the source does not contain enough information to verify this

Be strict about numbers and percentages — $383.3B is NOT the same as $384B.

SOURCE PASSAGES:
{source_text}

CLAIM TO VERIFY:
"{claim}"

Respond in exactly this format:
VERDICT: [SUPPORTED|CONTRADICTED|NOT_FOUND]
EVIDENCE: [quote the specific source text that led to your verdict, or "none found"]
CONFIDENCE: [0.0-1.0]
```

The faithfulness score is:

```text
supported claims / total claims
```

The UI now scores:

```text
Vector answer
Graph answer
Fusion answer
```

This helps compare not just which answer sounds better, but which answer is actually supported by the retrieved evidence.

---

## 6. Reprompting Prompt

The reprompting module is in `rag/reprompt.py`.

The current UI no longer runs reprompting, because we removed it from the screen when simplifying the workflow. But the module still exists and explains an important improvement technique.

Reprompting is used when an answer gets a low faithfulness score.

The idea is:

1. Generate an answer.
2. Score its claims.
3. Find unsupported or contradicted claims.
4. Ask the model again, but explicitly tell it not to repeat those failed claims.

Reprompt prompt:

```text
The following context is from the financial document:
{context}

Question: {question}

IMPORTANT CONSTRAINTS:
- Answer using ONLY information explicitly stated in the context above.
- Do NOT include the following claims as they could not be verified:
{failed_claims}
- If you cannot answer without those claims, say what you CAN verify from the document.
- Be precise with every number and percentage.

Answer:
```

### How reprompting adds value

Reprompting improves results because it gives the model feedback from the verifier.

The first answer may include:

```text
Revenue was $384 billion.
```

But the verifier may say:

```text
NOT_FOUND or CONTRADICTED
```

The reprompt then tells the model:

```text
Do not include: Revenue was $384 billion.
```

Now the model must either:

- use the exact supported value
- say the answer is not available
- only answer the parts that are verifiable

This reduces hallucinated numbers and unsupported claims.

Reprompting is especially useful in finance because small differences matter:

```text
$383.3 billion != $384 billion
8% != 8.5%
FY2023 != calendar year 2023
```

---

## 7. Why Graph RAG Was Bad Earlier

Graph RAG was weaker than Vector RAG for several reasons.

### 7.1 spaCy Could Not Detect Many Finance Metrics

spaCy NER is designed for general named entities.

It detects things like:

```text
Apple
India
Tim Cook
2023
$383.3 billion
93.33%
```

But it usually does not treat these as entities:

```text
revenue
gross margin
EBITDA
operating expenses
free cash flow
ARR
R&D
bookings
salary
placement percentage
```

So the graph missed the most important financial concepts.

### 7.2 Edges Were Based on Page Co-Occurrence

The old graph connected entities if they appeared on the same page.

That can create noisy relationships.

Example:

```text
Apple, 2023, $383.3 billion, Europe, iPhone, Mac
```

If all of these appear on one page, the graph may connect them even if not every number belongs to every entity.

This is not true relationship extraction. It is mostly co-occurrence.

### 7.3 Graph Retrieval Used Simple Matching

Earlier graph retrieval matched entities with simple substring logic.

For example:

```python
e["text"] in question_lower
```

This can fail if:

- the question says "sales" but the document says "revenue"
- the question says "profit" but the document says "net income"
- the question asks about a segment or region that was not captured well

### 7.4 Graph Returned Whole Pages

Graph RAG often returned full page text. This can be noisy.

A graph should ideally return precise evidence:

```text
Revenue was $383.3 billion in 2023.
```

Not a full page containing many unrelated numbers.

---

## 8. Why Vector RAG Was Better

Vector RAG was better because it searched the actual document text.

It did not depend on spaCy successfully identifying every important finance concept.

If the document had a paragraph like:

```text
Net sales were $383.3 billion during 2023.
```

Vector search could still find it when the user asked:

```text
What was revenue in 2023?
```

Even if spaCy did not create a `revenue` node, the vector embedding could understand that "revenue" and "net sales" are semantically related.

This is why Vector RAG often looked smarter.

It preserved more context.

---

## 9. How We Changed Graph RAG

We improved Graph RAG by adding a custom finance metric layer.

### 9.1 Added More Finance Concepts

We added custom metric aliases for:

```text
revenue
net revenue
net sales
turnover
net income
net profit
operating income
gross margin
gross profit
operating margin
EPS
total assets
total liabilities
shareholders equity
operating expenses
cost of revenue
cost of sales
COGS
cash flow
free cash flow
FCF
debt
borrowings
EBITDA
R&D
ARR
bookings
salary
CTC
offers
placement percentage
```

These are not spaCy entities. They are custom domain terms.

### 9.2 Added Metric and Value Nodes

Instead of only creating `Entity` nodes, the graph now also creates:

```text
Metric
Value
```

Example:

```text
Metric(revenue)
Value($383.3 billion)
```

Relationship:

```text
Metric(revenue) -- HAS_VALUE --> Value($383.3 billion)
```

### 9.3 Added Evidence to Graph Edges

The relationship stores:

```text
page
year
alias
evidence
entity_hints
weight
```

Example:

```text
page: 10
year: 2023
alias: net sales
evidence: Net sales were $383.3 billion during 2023.
entity_hints: ["apple"]
```

This makes Graph RAG more useful because it can retrieve exact evidence.

### 9.4 Improved Value Selection

The extractor now avoids obvious mistakes:

- ignores bare years as values
- uses nearby values
- prefers money-like values for revenue/profit/debt/cash metrics
- prefers percentage values for margin/percentage metrics

Example:

```text
Revenue increased 8% to $383.3 billion in 2023.
```

For `revenue`, it should prefer:

```text
$383.3 billion
```

Not:

```text
8%
2023
```

### 9.5 Improved Graph Retrieval Ranking

Graph retrieval now considers:

- metric aliases in the question
- requested year
- terms from the question
- entity hints from evidence
- text overlap with evidence

So a question like:

```text
What was Europe revenue in 2024?
```

should rank evidence containing:

```text
Europe
revenue
2024
```

higher than a generic revenue sentence from another year.

---

## 10. Remaining Graph RAG Limitations

The graph is better now, but it is still not perfect.

Remaining issues:

- PDF tables can still be extracted poorly.
- Regex cannot fully understand complex financial tables.
- Some sentences contain multiple metrics and values.
- Company, region, segment, and product relationships are still only lightly captured.
- The graph does not yet parse full table rows into structured records.

The ideal future graph would store facts like:

```text
Company: Apple
Segment: iPhone
Metric: Net sales
Value: $200.6 billion
Year: 2023
Page: 31
Evidence: exact table row or sentence
```

That would make Graph RAG much stronger.

---

## 11. How to Make Graph RAG Even Better

Best next upgrades:

1. **Table extraction**
   - Use a table parser such as Camelot, Tabula, or PyMuPDF table extraction.
   - Convert rows into structured facts.

2. **Sentence-level relation extraction**
   - Connect entities in the same sentence instead of the same page.
   - Page-level edges are too broad.

3. **Metric-value-year parser**
   - Parse patterns like:

```text
Revenue | 2024 | $391B
Revenue | 2023 | $383B
```

4. **Segment-aware graph nodes**
   - Add nodes for:

```text
company
segment
region
product
metric
value
year
page
```

5. **Hybrid graph-vector retrieval**
   - Use vector search to find candidate chunks.
   - Run graph extraction only inside those chunks.
   - This reduces noise.

6. **LLM-based extraction**
   - Ask an LLM to extract structured financial facts into JSON.
   - Validate the JSON before writing to Neo4j.

---

## 12. Why Fusion Is Better Than Vector or Graph Alone

Fusion RAG is better because it does not force one retrieval method to solve every problem.

### Vector Alone

Vector RAG is strong at semantic matching.

But it can:

- miss facts spread across pages
- retrieve similar but wrong chunks
- struggle with exact relationships
- confuse nearby numbers in tables

### Graph Alone

Graph RAG is strong at structured facts.

But it can:

- miss concepts not extracted as nodes
- depend heavily on extraction quality
- create noisy co-occurrence edges
- lose narrative context

### Fusion

Fusion combines them.

Vector contributes:

```text
rich paragraph context
semantic relevance
narrative explanation
```

Graph contributes:

```text
metric-value evidence
entity relationships
year/page/evidence grounding
```

Together, Fusion gives the LLM a better context package:

```text
Here is the relevant text, plus the exact structured facts found in the graph.
```

That is why Fusion should usually produce the best final answer.

It is not because Fusion is a different LLM. It uses the same answer-generation prompt.

The improvement comes from better context.

---

## 13. Simple Final Summary

Vector RAG answers from semantically similar text chunks.

Graph RAG answers from entities, relationships, and finance metric facts stored in Neo4j.

Fusion RAG combines both.

Vector was better earlier because the graph was missing finance concepts and was based mostly on noisy page-level co-occurrence.

We improved Graph RAG by adding custom finance metric nodes, value nodes, aliases, exact evidence sentences, entity hints, and better ranking.

Reprompting adds value by using the hallucination checker's failed claims as feedback, forcing the model to produce a more evidence-backed answer.

Fusion is best because it gives the model both semantic document context and structured graph evidence.
