# Agentic RAG with LangGraph

A question-answering agent that does not trust its first retrieval. It routes each question
to the right source, checks that the retrieved documents are relevant, falls back to web
search when they are not, and verifies its own answer before returning it.

It combines three advanced RAG patterns in one LangGraph workflow:

| Pattern | What it adds | In this graph |
|---|---|---|
| **Adaptive RAG** | Picks the data source per question | `route_question`: vector store or web search |
| **Corrective RAG (CRAG)** | Repairs a weak retrieval | `grade_documents` drops irrelevant chunks and triggers web search |
| **Self-RAG** | Checks the generated answer | Hallucination grader, then answer grader, before ending |

## The graph

<p align="center">
  <img src="graph.png" width="420" alt="LangGraph workflow: routing, retrieval, grading, generation, web search">
</p>

1. **Route.** An LLM with structured output (`RouteQuery`) sends questions about agents,
   prompt engineering or adversarial attacks to the vector store, and everything else to
   web search.
2. **Retrieve.** Chroma returns the closest chunks of the indexed articles.
3. **Grade documents.** Each chunk is graded relevant or not (`GradeDocuments`). Irrelevant
   chunks are dropped; if any was irrelevant, the graph adds a web search.
4. **Web search.** Tavily returns 3 results, added to the documents.
5. **Generate.** The answer is written from the documents only.
6. **Check the answer.**
   - *Grounded?* The hallucination grader checks the answer against the documents. If not,
     the graph generates again (`not supported`).
   - *Useful?* The answer grader checks that it addresses the question. If not, the graph
     searches the web and generates again (`not useful`); if so, it ends (`useful`).

The router and the graders use structured output (Pydantic models), so the conditional
edges read a field of a typed object rather than parsing free text.

## Project layout

```
graph/
├── graph.py            # StateGraph: nodes, routing and conditional edges
├── state.py            # GraphState: question, generation, web_search, documents
├── consts.py           # node names
├── nodes/              # retrieve, grade_documents, generate, web_search
└── chains/             # router, retrieval / hallucination / answer graders, generation
ingestion.py            # loads the source articles, splits them, Chroma retriever
main.py                 # runs one question through the graph
```

## Run it

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Create a `.env` file:

```env
OPENAI_API_KEY=...
TAVILY_API_KEY=...
# optional, to trace every node in LangSmith
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
```

**Build the vector store once.** The index is not stored in the repository. In
`ingestion.py`, uncomment the `Chroma.from_documents(...)` block and run:

```bash
uv run ingestion.py
```

It loads three articles by Lilian Weng (LLM agents, prompt engineering, adversarial attacks
on LLMs), splits them into 250-token chunks and writes the index to `.chroma/`. Comment the
block again afterwards, so that the index is not rebuilt at every start.

Then ask a question:

```bash
uv run main.py
```

The console prints each decision (`---ROUTE QUESTION TO RAG---`,
`---GRADE: DOCUMENT NOT RELEVANT---`, `---DECISION: GENERATION IS GROUNDED IN DOCUMENTS---`…),
so you can follow the path the question takes through the graph.

## Limits

- The "not supported" loop has no retry limit: an answer that keeps failing the
  hallucination check would regenerate indefinitely. A retry counter in the state would
  bound it.
- `ingestion.py` loads the source pages each time it is imported, even when the index
  already exists.
- The graders are themselves LLM calls: each question costs several model calls.

## Credits

Built while following Eden Marco's LangGraph course
([emarco177/langgraph-course](https://github.com/emarco177/langgraph-course), Apache 2.0).
The patterns come from the Corrective RAG, Self-RAG and Adaptive-RAG papers, as implemented
in LangGraph's examples.

**Alioune Badara Diouf** · [GitHub](https://github.com/AliouneDiouf) ·
[LinkedIn](https://www.linkedin.com/in/alioune-badara-diouf-019036120)
