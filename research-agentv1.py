import os
import re
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors
from pydantic import BaseModel
from tavily import TavilyClient

load_dotenv()
client = genai.Client()
tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
MODEL = os.environ["LLM_MODEL"]

MAX_WORKERS = 3         
MAX_EXTRA_ROUNDS = 2    
MAX_NEW_PER_ROUND = 3

SOURCES: dict[int, dict] = {}
_url_to_id: dict[str, int] = {}
_lock = threading.Lock()

def register(url: str, title: str, snippet: str) -> int:
    with _lock:
        if url not in _url_to_id:
            new_id = len(_url_to_id) + 1
            _url_to_id[url] = new_id
            SOURCES[new_id] = {"url": url, "title": title, "snippet": snippet}
        return _url_to_id[url]

def web_search(query: str) -> dict:
    """Search the web and return up to 4 results. Each result has an id,
    title, url and a content snippet. Use specific queries."""
    try:
        raw = tavily.search(query=query, max_results=4)
    except Exception as e:
        return {"error": f"search failed: {e}"}
    results = []
    for r in raw.get("results", []):
        snippet = r.get("content", "")[:500]
        sid = register(r["url"], r.get("title", ""), snippet)
        results.append({"id": sid, "title": r.get("title", ""),
                        "url": r["url"], "snippet": snippet})
    return {"results": results}

TOOLS = {"web_search": web_search}

AGENT_SYSTEM = """You are a research assistant.
- Use web_search to find information. Search more than once if needed.
- Answer ONLY from the search results. If they don't contain the answer, say so.
- Cite every factual claim with the result's id in square brackets, like [2].
- Never invent an id. Keep the answer under 200 words."""

agent_config = types.GenerateContentConfig(
    system_instruction=AGENT_SYSTEM,
    tools=list(TOOLS.values()),
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)

def call_llm(contents, config):
    """One LLM call with retry on rate-limit / server errors."""
    for attempt in range(4):
        try:
            return client.models.generate_content(
                model=MODEL, contents=contents, config=config)
        except errors.APIError as e:
            if e.code in (429, 500, 503, 504) and attempt < 3:
                wait = 2 ** (attempt + 1)
                print(f"  [error {e.code}, retrying in {wait}s]")
                time.sleep(wait)
            else:
                raise

def run_agent(question: str, max_steps: int = 6) -> str:
    contents = [types.Content(role="user", parts=[types.Part(text=question)])]
    for step in range(1, max_steps + 1):
        response = call_llm(contents, agent_config)
        if not response.function_calls:
            return response.text
        contents.append(response.candidates[0].content)
        parts = []
        for call in response.function_calls:
            print(f"  [{question[:40]}...] {call.name}({dict(call.args)})")
            try:
                result = TOOLS[call.name](**call.args)
            except Exception as e:
                result = {"error": str(e)}
            parts.append(types.Part.from_function_response(
                name=call.name, response={"result": result}))
        contents.append(types.Content(role="user", parts=parts))
    return "Stopped: hit the step limit."

class SubQuestion(BaseModel):
    question: str
    is_counter_evidence: bool

class Plan(BaseModel):
    sub_questions: list[SubQuestion]

class Reflection(BaseModel):
    reasoning: str
    has_gaps: bool
    new_sub_questions: list[SubQuestion]

def plan(question: str) -> Plan:
    prompt = (
        "Split this research question into 3 to 5 specific, non-overlapping "
        "sub-questions that together would fully answer it. At least one must "
        "look for counter-evidence (risks, failures, limitations, criticism) "
        "and be marked is_counter_evidence=true.\n\n"
        f"Question: {question}"
    )
    return call_llm(prompt, types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=Plan,
    )).parsed

def research(sub: SubQuestion) -> dict:
    try:
        answer = run_agent(
            f"Research this and answer in under 150 words with citations: "
            f"{sub.question}")
    except Exception as e:
        answer = f"(research failed: {e})"
    return {"question": sub.question, "counter": sub.is_counter_evidence,
            "answer": answer}

def research_all(subs: list[SubQuestion]) -> list[dict]:
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        return list(pool.map(research, subs))

def reflect(question: str, findings: list[dict], asked: list[str]) -> Reflection:
    findings_text = "\n\n".join(
        f"Q: {f['question']}\nA: {f['answer']}" for f in findings)
    asked_text = "\n".join(f"- {q}" for q in asked)
    prompt = f"""You are a critical research reviewer.

ORIGINAL QUESTION: {question}

SUB-QUESTIONS ALREADY ASKED:
{asked_text}

FINDINGS SO FAR:
{findings_text}

Decide whether important gaps remain that would make a final brief misleading
or incomplete. Consider:
- Does any part of the original question go unanswered?
- Did any researcher fail (marked "research failed") or find nothing?
- Are key claims backed by only one weak source?
- Is there counter-evidence (risks, failures, limitations)?

If gaps exist, set has_gaps=true and propose at most {MAX_NEW_PER_ROUND} NEW
sub-questions that do not repeat the ones already asked. Be strict: only flag
gaps that matter. If the findings are good enough, set has_gaps=false and
return an empty list."""
    return call_llm(prompt, types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=Reflection,
    )).parsed

def write(question: str, findings: list[dict]) -> str:
    findings_text = "\n\n".join(
        f"SUB-QUESTION: {f['question']}\nFINDINGS: {f['answer']}"
        for f in findings)
    sources_text = "\n".join(
        f"[{i}] {s['title']} ({s['url']})" for i, s in sorted(SOURCES.items()))
    prompt = f"""Write a research brief in markdown, 300-500 words, answering:
{question}

Use ONLY the findings below. Cite claims with source ids like [3], using
only ids from the source list. Do not invent ids. Include a short section
titled "What we don't know" listing gaps or weak evidence.

FINDINGS:
{findings_text}

SOURCE LIST:
{sources_text}"""
    return call_llm(prompt, types.GenerateContentConfig()).text

def check_citations(answer: str) -> None:
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    bad = cited - set(SOURCES)
    print("\nSOURCES USED:")
    for i in sorted(cited & set(SOURCES)):
        print(f"  [{i}] {SOURCES[i]['title']} - {SOURCES[i]['url']}")
    if bad:
        print(f"\n Fabricated citations (no such source): {sorted(bad)}")
    if not cited:
        print("\n No citations in the answer.")

if __name__ == "__main__":
    question = "How are mid-size banks using AI agents in fraud operations?"
    t0 = time.time()

    print("PLANNING...")
    p = plan(question)
    asked = [s.question for s in p.sub_questions]
    for q in asked:
        print(" -", q)

    print("\nROUND 0: researching...")
    findings = research_all(p.sub_questions)

    for round_no in range(1, MAX_EXTRA_ROUNDS + 1):
        print(f"\nREFLECTING (after round {round_no - 1})...")
        r = reflect(question, findings, asked)
        print("  reasoning:", r.reasoning)

        
        new = [s for s in r.new_sub_questions if s.question not in asked]
        new = new[:MAX_NEW_PER_ROUND]

        if not r.has_gaps or not new:
            print("  -> no more gaps, moving on")
            break

        print(f"  -> {len(new)} new sub-questions:")
        for s in new:
            print("     +", s.question)
        asked += [s.question for s in new]

        print(f"\nROUND {round_no}: researching...")
        findings += research_all(new)
    else:
        print("\n(round cap reached)")

    print("\nWRITING...")
    report = write(question, findings)
    print("\n" + report)
    check_citations(report)
    print(f"\nDone in {time.time() - t0:.0f}s with {len(SOURCES)} sources "
          f"and {len(findings)} sub-questions answered.")
