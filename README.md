# [WIP] Multi-Agent Research System (MARS)

MARS is a production-grade, stateful multi-agent orchestration service built on **LangGraph** and **Gemini 2.5 Flash**. It automates deep technical literature synthesis by coordinating specialized AI agents. The system pairs autonomous web/ArXiv search execution with a high-performance local **RAG (Retrieval-Augmented Generation)** data pipeline capable of parsing, chunking, and querying dense academic PDFs while preserving tabular structures.

## 🚀 Key Architectural Features
* **Hierarchical Agent Topology:** Leverages a central **Supervisor Agent** that acts as a deterministic state router using Pydantic structured JSON outputs.
* **Advanced RAG Pipeline:** Implements structural PDF data ingestion using `PyMuPDF` (`fitz`), automatically isolating bounding boxes to convert complex academic tables into clean Markdown before vector mapping.
* **Local Vector Storage Engine:** Powered by Meta's C++ optimized `FAISS` index paired with a serialized Python (`.pkl`) metadata repository for blistering-fast $O(N)$ local semantic alignment.
* **Centralized Configuration Matrix:** Managed via Facebook's **Hydra**, allowing granular adjustments to chunk dimensions, top-K search parameters, and model hyper-parameters straight from the CLI without editing the core engine.
* **Stateful Memory Persistence:** Tracks conversation trajectories across cyclic graph execution turns using an in-memory SQLite checkpointer with a non-destructive state reducer (`add_messages`).
