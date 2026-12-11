# Deep Research Agent with Verified Citations

A research agent that takes a question and produces a short, cited markdown brief. Unlike a single-search summarizer, it plans, searches in parallel, notices its own gaps, and checks every citation against the text it actually retrieved.

Built from scratch in plain Python (no agent framework) on the Gemini API and Tavily search, to understand what sits under frameworks like LangGraph.

## What it does

**Input:** a research question, e.g. *"How are mid-size banks using AI agents in fraud operations?"*

**Output:** a 300-500 word markdown brief with numbered inline citations `[n]`, a sources list, and a "What we don't know" section.

| Stage | What happens |
|---|---|
| **Planner** | Splits the question into 3-5 sub-questions as structured output (Pydantic), including at least one that looks for counter-evidence |
| **Researchers** | One tool-calling agent loop per sub-question, run in parallel threads. Each searches the web and answers with citations |
| **Reflector** | Reviews all findings, decides whether important gaps remain, and proposes new sub-questions. Capped at 2 extra rounds |
| **Writer** | Merges findings into one brief using only the sources that were actually retrieved |
| **Citation Verifier** | Deterministic checks, then an LLM spot-check, then one rewrite if anything fails |

## Architecture

```mermaid
flowchart TD
    Q[Question] --> P[Planner<br/>3-5 sub-questions, structured output]
    P --> R[Researchers x N<br/>parallel agent loops + web search]
    R --> F[Reflector<br/>gaps found AND round < 2?]
    F -- yes: new sub-questions --> R
    F -- no --> W[Writer<br/>brief with numbered citations]
    W --> V[Citation Verifier<br/>deterministic checks + LLM spot-check]
    V -- issues found --> RW[Rewrite once]
    RW --> V2[Re-verify]
    V -- pass --> OUT[Final brief + sources]
    V2 --> OUT
```

### Design decisions

- **Code assigns source ids, the model never does.** Every URL returned by search is registered by code and given a number. The model can only reference ids that exist, so it cannot invent a source.
- **Prompts steer, code enforces.** The reflector is told not to repeat questions and to stay under a cap, but the code also dedupes and truncates, because a prompt is a request and not a guarantee.
- **Bounded loops everywhere.** The agent loop has a step cap, reflection has a round cap, and the verifier gets exactly one rewrite. Nothing can loop forever or burn through quota.
- **Failures degrade instead of crashing.** A failed researcher returns a placeholder (which the reflector can notice and re-request), a failed tool call is returned to the model as an error message, and transient API errors (429/5xx) are retried with exponential backoff.
- **Structured outputs between stages.** Pydantic models (`Plan`, `Reflection`, `Verdicts`) act as contracts between stages, so each step's output is validated data and not loose text.

### The citation verifier

1. **Deterministic checks (free, instant).** Every factual sentence must have a citation, every cited id must exist, and every number in a claim must appear in the cited source text. This catches invented statistics.
2. **LLM spot-check.** Up to 8 random claims are sent in one call, each with its cited source text. A strict fact-checker prompt (using only the shown text) says whether each is supported.
3. **One rewrite.** If anything fails, the writer fixes or deletes the offending claims, and the result is re-verified. Anything still failing is reported, not hidden.

## Project structure

```
ex6_pipeline.py   the full pipeline: search tool, agent loop, planner, researchers,
                  reflector, writer, citation verifier, and a CLI
app.py            Streamlit UI with live progress
eval.py           evaluation harness: baseline vs agent on 15 questions
```

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone <your-repo-url>
cd deep-research-agent
uv add google-genai tavily-python pydantic python-dotenv streamlit
```

Create a `.env` file (commit only a `.env.example`, never real keys):

```
GEMINI_API_KEY=...
TAVILY_API_KEY=...
LLM_MODEL=<a current Gemini model id>
```

- Get a Gemini key from [Google AI Studio](https://aistudio.google.com/) and a Tavily key at [tavily.com](https://tavily.com) (both have free tiers).
- Pick `LLM_MODEL` from Google's current model list. Model names change often, so check AI Studio if one is rejected.

## Usage

**Command line:**

```bash
uv run ex6_pipeline.py                # run on the default question
uv run ex6_pipeline.py --selftest     # test the verifier on a report with planted errors
```

**Streamlit UI:**

```bash
uv run streamlit run app.py
```

The UI streams progress as each stage finishes (plan, research rounds, reflection, writing, verification), then shows the brief, any unresolved verification issues, and the sources.

**Tuning** (constants at the top of `ex6_pipeline.py`):

| Constant | Default | Purpose |
|---|---|---|
| `MAX_WORKERS` | 3 | Parallel researchers. Lower to 2 if you hit rate limits on a free tier |
| `MAX_EXTRA_ROUNDS` | 2 | Maximum reflection rounds after the first research round |
| `MAX_NEW_PER_ROUND` | 3 | Maximum new sub-questions per reflection |
| `MAX_SPOT_CHECKS` | 8 | Claims the LLM fact-checks per verification |

## Evaluation

`eval.py` runs 15 research questions through two systems that share the same model, search tool and scoring:

- **Baseline:** one search, then one cited summary.
- **Agent:** the full pipeline above.

```bash
uv run eval.py --n 3     # try 3 questions first
uv run eval.py           # all 15 (resumable: results are saved after every run)
```

Metrics: claims per brief, uncited claims (%), fabricated citation ids, numbers not found in the cited source, unsupported claims in an LLM spot-check (%), distinct sources cited, coverage (LLM-judged, 1-5), and wall-clock seconds. The summary is written to `results.md`.

### Results

> Not yet run. Replace this section with the table from `results.md` after running `eval.py`.

| Metric | Baseline | Agent |
|---|---|---|
| claims per brief | TBD | TBD |
| uncited claims (%) | TBD | TBD |
| fabricated ids | TBD | TBD |
| numbers not in source | TBD | TBD |
| unsupported in spot-check (%) | TBD | TBD |
| distinct sources cited | TBD | TBD |
| coverage (1-5) | TBD | TBD |
| seconds | TBD | TBD |

## Limitations

- **The verifier only sees stored snippets** (first 1,500 characters of each search result), not full pages. A claim that is true on the full page but absent from the snippet can fail unfairly.
- **The LLM spot-check is a sample,** so a bad claim can slip through. An LLM checking an LLM is a strong filter, not proof.
- **The number check is a heuristic.** It can flag a number the source wrote differently (for example "30 percent" versus "30%").
- **The evaluation grades the agent with its own verifier,** so it is built to do well on those checks. A hand audit (opening cited URLs for a random sample of claims) is the fairer test.
- **The baseline is a stand-in** for a one-search agent, not the output of any specific third-party repo.
- **Free-tier API limits** can throttle parallel researchers. Expect occasional retries.
- **Only 15 evaluation questions,** so results should be read as "on these questions," not as general proof.

## Possible extensions

- Port the stages to LangGraph (nodes for each stage, a conditional edge for reflection, `Send()` for parallel fan-out).
- Fetch and chunk full pages so the verifier can check against more than a snippet.
- Add LangSmith tracing for per-node prompts, token counts, and latency.
- Hand-audit a sample of claims and report the supported rate alongside the automated metrics.
