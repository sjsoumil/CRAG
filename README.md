# Agentic Corrective RAG System with LangGraph

![CRAG Workflow](https://i.imgur.com/oAfXksw.png)

An end-to-end implementation of an **Agentic Corrective RAG (CRAG)** system built with LangGraph, inspired by the [Corrective Retrieval Augmented Generation](https://arxiv.org/pdf/2401.15884) research paper. The system intelligently detects when retrieved context is insufficient and automatically falls back to web search — ensuring grounded, accurate answers even for queries outside the vector database's knowledge.

---

## The Problem with Standard RAG

Standard RAG pipelines blindly trust whatever documents are retrieved from a vector database. This leads to:

- **Hallucinated answers** when retrieved documents are loosely related
- **No-answer failures** when the query is outside the indexed knowledge base
- **Silently wrong responses** with no quality check on retrieval quality

CRAG solves this by adding an LLM-based grading step and a corrective web search fallback.

---

## How It Works

The system routes each query through a dynamic, self-correcting workflow:

1. **Retrieve** — Fetch top-k documents from a ChromaDB vector store using cosine similarity with a relevance threshold
2. **Grade** — An LLM evaluates each document as `yes` (relevant) or `no` (irrelevant) against the query
3. **Decide** — If **> 50%** of documents are relevant → proceed to RAG generation. If **≤ 50%** → trigger the corrective path
4. **Rewrite** — The query is rephrased by an LLM to be better suited for web search
5. **Web Search** — Tavily fetches fresh, relevant context from the web
6. **Generate** — A constrained RAG prompt uses only grounded context to produce the final answer

---

## Tech Stack

| Component | Library |
|---|---|
| Agent Orchestration | `langgraph==0.3.18` |
| LLM & Embeddings | `langchain-openai==0.3.9` (gpt-4.1-mini, text-embedding-3-small) |
| Vector Database | `langchain-chroma==0.2.2` |
| Web Search | `langchain-tavily==0.1.5` |
| PDF Loader | `pymupdf==1.25.4` |
| Core Framework | `langchain==0.3.20`, `langchain-community==0.3.20` |

---

## Quickstart

### 1. Clone the repo

```bash
git clone https://github.com/sjsoumil/CRAG.git
cd CRAG
```

### 2. Install dependencies

```bash
pip install langchain==0.3.20 langchain-openai==0.3.9 langchain-community==0.3.20 \
            langgraph==0.3.18 langchain-tavily==0.1.5 pymupdf==1.25.4 langchain-chroma==0.2.2
```

### 3. Get API Keys

- **OpenAI** — [platform.openai.com](https://platform.openai.com/)
- **Tavily** — Free key at [tavily.com](https://tavily.com/#api)

### 4. Run the notebook

Open `Build_an_Agentic_Corrective_RAG_System_with_LangGraph.ipynb` in Jupyter or Google Colab and run all cells. The notebook will prompt you to enter your API keys securely.

---

## Knowledge Base

The vector database is built from 5 AI research papers:

| Paper | Topic |
|---|---|
| Attention Is All You Need | Transformer architecture & self-attention |
| Chain-of-Thought Prompting | Reasoning in LLMs |
| Denoising Diffusion Models | Generative image modeling |
| DINO | Self-supervised vision transformers |
| PEFT | Parameter-efficient fine-tuning |

Download the papers zip:
```python
!gdown 1ZOtPmuR-2KpzPvkiQiTVxAyJFo6NszG-
!unzip research_papers.zip
```

Or manually from [Google Drive](https://drive.google.com/file/d/1ZOtPmuR-2KpzPvkiQiTVxAyJFo6NszG-/view?usp=sharing).

---

## Example Queries

| Query | Path Taken |
|---|---|
| *"What is chain-of-thought prompting?"* | Vector DB (100% relevant docs) → RAG generation |
| *"Explain self-attention in detail"* | Vector DB (60% relevant docs) → RAG generation |
| *"What are popular Agentic AI patterns?"* | Vector DB miss → Query rewrite → Web search → RAG generation |
| *"What is time series forecasting?"* | No docs retrieved → Query rewrite → Web search → RAG generation |

---

## Project Structure

```
CRAG/
├── Build_an_Agentic_Corrective_RAG_System_with_LangGraph.ipynb
├── README.md
└── .gitignore
```

---

## References

- [Corrective Retrieval Augmented Generation (CRAG)](https://arxiv.org/pdf/2401.15884) — Yan et al., 2024
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [Tavily Search API](https://tavily.com/)
