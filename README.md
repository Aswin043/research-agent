
# Deep Research Agent

A multi-stage AI research agent built from scratch with Python, Google Gemini and Tavily. Designed to autonomously plan research, gather evidence, identify knowledge gaps and generate cited research reports.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=google)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Tavily](https://img.shields.io/badge/Tavily-Web_Search-blue)

## Features

- Structured research planning
- Parallel web research
- Iterative reflection and knowledge gap analysis
- Source tracking and deduplication
- Citation verification and report refinement
- Conversational Streamlit interface
- Expandable research activity and sources
- Downloadable research reports

## Architecture

```mermaid
flowchart TD
    A[Research Question] --> B[Planner]
    B --> C[Parallel Researchers]
    C --> D[Reflection]
    D -->|Knowledge Gaps| C
    D -->|Sufficient Evidence| E[Writer]
    E --> F[Verifier]
    F -->|Issues Found| E
    F -->|Complete| G[Research Report]
```

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application |
| Google Gemini | LLM and reasoning |
| Tavily | Web search |
| Pydantic | Structured outputs |
| Streamlit | Conversational UI |
| uv | Dependency management |

## Getting Started

### Installation

```bash
git clone https://github.com/Aswin043/research-agent.git
cd research-agent
uv sync
```

### Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key
TAVILY_API_KEY=your_api_key
LLM_MODEL=gemini-2.5-flash
```

### Run the Application

```bash
uv run streamlit run app.py
```

## Project Structure

```text
research-agent/
├── .streamlit/
│   └── config.toml
├── app.py
├── final_agent.py
├── research_agentv1.py
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
```

## Future Improvements

- Context-aware follow-up questions
- Persistent research history
- Retrieval-Augmented Generation (RAG)
- Research evaluation and benchmarking
- Prompt injection defences
---

Built to explore the fundamentals of agentic AI, research automation and evidence-grounded generation.
