# ontology-rag-counselling-chatbot
Ontology-enhanced RAG counselling chatbot for undergraduate students, powered by a local LLM via Ollama.

from pathlib import Path

readme = r"""# Ontology-Enhanced RAG Counselling Chatbot

A locally hosted, privacy-focused **Retrieval-Augmented Generation (RAG) counselling support chatbot** for undergraduate students. It combines a curated knowledge base, an RDF/RDFS ontology, and a local language model to provide evidence-grounded preliminary guidance, resource recommendations, and safety-aware referrals.

> **Scope & Safety:** This application provides preliminary informational support only. It does not diagnose, provide therapy, or replace qualified human counsellors.

## Features

- **Local LLM Inference:** Uses [Ollama](https://ollama.com/) with `gemma3:4b`; no external LLM API is required.
- **Ontology-Enhanced Reasoning:** Uses RDFLib and a 118-triple ontology to classify concerns, expand queries, and support resource and referral routing.
- **Grounded RAG:** Retrieves relevant passages from six curated knowledge-base files using `all-MiniLM-L6-v2` dense embeddings, with TF-IDF cosine similarity fallback.
- **Evidence-Based Abstention:** Low-confidence or out-of-scope queries can be declined rather than answered with unsupported institutional information.
- **Crisis-Aware Routing:** Flags high-risk disclosures and presents referral guidance based on the configured crisis policy.
- **Transparent Responses:** Separates retrieved institutional guidance, AI-generated preliminary support, and safety/referral notices, with source details and runtime traces.

## Architecture

```mermaid
flowchart LR
    A[Student Query / Streamlit UI] --> B[Chatbot Orchestrator]
    B --> C[Ontology Engine / RDFLib]
    C --> D[RAG Retrieval / Curated Knowledge Base]
    D --> E{Evidence & Safety Gate}
    E -->|Sufficient Evidence| F[Local Ollama LLM]
    E -->|High Risk| G[Crisis Referral]
    E -->|Insufficient Evidence| H[Safe Abstention]
    F --> I[Structured Response]
    G --> I
    H --> I
```

## Tech Stack

- **Python** · **Streamlit**
- **Ollama** · **Gemma 3 (4B)**
- **Langauge Retrieval:** Sentence Transformers (`all-MiniLM-L6-v2`), TF-IDF, cosine similarity
- **Knowledge Representation:** RDF/RDFS/OWL concepts with RDFLib and Turtle
- **Evaluation:** Python test script and CSV-based results

## Repository Structure

```text
ontology-rag-counselling-chatbot/
├── data/                       # Curated counselling and support guidance
├── ontology/
│   └── counselling.ttl         # RDF ontology
├── results/
│   ├── evaluation_results.csv  # Per-test results
│   └── evaluation_summary.csv  # Evaluation metrics
├── src/
│   ├── counselling_bot.py      # Main orchestration and safety logic
│   ├── ontology_engine.py      # Ontology classification and routing
│   └── rag_pipeline.py         # Chunking and retrieval
├── app.py                      # Streamlit application
├── evaluate.py                 # Evaluation suite
├── requirements.txt            # Python dependencies
└── README.md
```

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/) installed
- `gemma3:4b` model downloaded
- Recommended: 16 GB RAM and 4 GB+ VRAM (CPU inference may also be possible)

## Installation

```bash
# Clone the repository
git clone https://github.com/tharusha0010/ontology-rag-counselling-chatbot.git
cd ontology-rag-counselling-chatbot

# Create a virtual environment
python -m venv .venv

# Activate on Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Download the local language model
ollama pull gemma3:4b
```

Ensure Ollama is running, then start the application:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (typically `http://localhost:8501`).

## Evaluation

The system was tested using **11 fictional undergraduate scenarios (Q01–Q11)** covering academic and wellbeing support, ambiguous queries, out-of-scope requests, and crisis-related disclosures.

| Metric | Result |
|---|---:|
| Test cases | 11 |
| Source-guard pass rate | 100% |
| Knowledge-base grounded coverage | 72.73% (8/11) |
| Abstention rate | 18.18% (2/11) |
| Crisis escalation | Triggered for Q08 |

Run the evaluation suite:

```bash
python evaluate.py
```

Detailed results are available in `results/evaluation_results.csv` and `results/evaluation_summary.csv`.

*These results reflect a small functional test suite and do not establish clinical effectiveness or guarantee detection of every crisis situation.*

## Privacy & Safety

- Retrieval, ontology processing, and LLM inference are designed to run locally.
- The evaluation suite uses fictional test scenarios, not real counselling records.
- Institutional and crisis-related guidance is grounded in the configured knowledge base.
- The chatbot is a preliminary support tool, not a substitute for professional care.



## Author

**H.A.T.S. Ariyarathna**  
BSc (Hons) in Computer Engineering  
General Sir John Kotelawala Defence University
"""


