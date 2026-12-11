import os
import re
import sys
import time
import random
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
MAX_SPOT_CHECKS = 8
MIN_WORDS_FOR_CLAIM = 8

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


def reset_sources() -> None:
    with _lock:
        SOURCES.clear()
        _url_to_id.clear()


def web_search(query: str) -> dict:
    """Search the web and return up to 4 results. Each result has an id,
    title, url and a content snippet. Use specific queries."""
    try:
        raw = tavily.search(query=query, max_results=4)
    except Exception as e:
        return {"error": f"search failed: {e}"}
    results = []
    for r in raw.get("results", []):
        full = r.get("content", "")
        sid = register(r["url"], r.get("title", ""), full[:1500])
        results.append({"id": sid, "title": r.get("title", ""),
                        "url": r["url"], "snippet": full[:500]})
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


class ClaimVerdict(BaseModel):
    claim_number: int
    supported: bool
    reason: str


class Verdicts(BaseModel):
    verdicts: list[ClaimVerdict]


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


CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
NUM_RE = re.compile(r"\d[\d,]*\.?\d*%?")


def extract_claims(report: str) -> list[dict]:
    body = re.split(r"(?im)^#+\s*what we don.t know.*$", report)[0]
    claims = []
    for line in body.splitlines():
        line = line.strip().lstrip("-*• ").strip()
        if not line or line.startswith("#"):
            continue
        for sent in re.split(r"(?<=[.!?])\s+(?!\[)", line):
            ids = sorted({int(n)
                          for group in CITE_RE.findall(sent)
                          for n in re.split(r"\s*,\s*", group)})
            plain = CITE_RE.sub("", sent).strip()
            if len(plain.split()) >= MIN_WORDS_FOR_CLAIM:
                claims.append({"text": plain, "ids": ids})
    return claims


def deterministic_checks(claims: list[dict]) -> list[str]:
    issues = []
    for c in claims:
        short = c["text"][:80]
        if not c["ids"]:
            issues.append(f'UNCITED: "{short}..."')
            continue
        missing = [i for i in c["ids"] if i not in SOURCES]
        if missing:
            issues.append(f'FABRICATED ID {missing}: "{short}..."')
            continue
        source_text = " ".join(SOURCES[i]["snippet"] for i in c["ids"])
        for num in NUM_RE.findall(c["text"]):
            n = num.rstrip(".,")
            if n and n not in source_text:
                issues.append(
                    f'NUMBER "{n}" not found in cited source(s) {c["ids"]}: "{short}..."')
    return issues


def spot_check(claims: list[dict]) -> list[str]:
    checkable = [c for c in claims
                 if c["ids"] and all(i in SOURCES for i in c["ids"])]
    sample = random.sample(checkable, min(MAX_SPOT_CHECKS, len(checkable)))
    if not sample:
        return []

    blocks = []
    for n, c in enumerate(sample, 1):
        src = "\n".join(f"  [{i}] {SOURCES[i]['snippet']}" for i in c["ids"])
        blocks.append(f"CLAIM {n}: {c['text']}\nCITED SOURCE TEXT:\n{src}")

    prompt = ("You are a strict fact-checker. For each claim, decide whether the "
              "cited source text directly states it or clearly implies it. Use ONLY "
              "the source text shown, never outside knowledge. If the source is "
              "vague, off-topic, or says something different, supported=false. "
              "Return one verdict per claim.\n\n" + "\n\n".join(blocks))
    result = call_llm(prompt, types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=Verdicts)).parsed
    if result is None:
        print("  [spot-check output could not be parsed, skipping]")
        return []

    issues = []
    for v in result.verdicts:
        if not v.supported and 1 <= v.claim_number <= len(sample):
            issues.append(
                f'UNSUPPORTED: "{sample[v.claim_number - 1]["text"][:80]}..." ({v.reason})')
    return issues


def verify(report: str) -> list[str]:
    claims = extract_claims(report)
    return deterministic_checks(claims) + spot_check(claims)


def rewrite(question: str, report: str, issues: list[str]) -> str:
    sources_text = "\n".join(
        f"[{i}] {s['title']}: {s['snippet']}" for i, s in sorted(SOURCES.items()))
    issues_text = "\n".join(f"- {x}" for x in issues)
    prompt = f"""Fix this research brief. A fact-checker found these problems:
{issues_text}

Rules:
- For each problem, either correct the claim so the cited source really supports
  it, or delete the claim. Never add new facts that are not in the sources.
- Use only ids from the source list. Do not invent ids.
- Keep the markdown format and the "What we don't know" section.
- Return only the corrected brief.

QUESTION: {question}

BRIEF:
{report}

SOURCES:
{sources_text}"""
    return call_llm(prompt, types.GenerateContentConfig()).text


def verify_and_fix(question: str, report: str, on_event=print) -> tuple[str, list[str]]:
    issues = verify(report)
    on_event(f"First check: {len(issues)} issue(s)")
    for x in issues:
        on_event(f"  - {x}")
    if not issues:
        return report, []

    on_event("Rewriting once to fix them...")
    fixed = rewrite(question, report, issues)
    issues = verify(fixed)
    on_event(f"After rewrite: {len(issues)} issue(s)")
    for x in issues:
        on_event(f"  - {x}")
    return fixed, issues


def run_pipeline(question: str, on_event=print) -> tuple[str, list[str]]:
    reset_sources()
    t0 = time.time()

    on_event("Planning...")
    p = plan(question)
    if p is None:
        raise RuntimeError("Planner returned unparseable output; try again.")
    asked = [s.question for s in p.sub_questions]
    on_event("Plan:\n" + "\n".join(
        f"- {s.question}" + ("  (counter-evidence)" if s.is_counter_evidence else "")
        for s in p.sub_questions))

    on_event(f"Round 0: researching {len(asked)} sub-questions in parallel...")
    findings = research_all(p.sub_questions)

    for round_no in range(1, MAX_EXTRA_ROUNDS + 1):
        on_event(f"Reflecting (after round {round_no - 1})...")
        r = reflect(question, findings, asked)
        if r is None:
            on_event("Reflector output could not be parsed, moving on.")
            break
        on_event(f"Reflector: {r.reasoning}")

        new = [s for s in r.new_sub_questions if s.question not in asked]
        new = new[:MAX_NEW_PER_ROUND]

        if not r.has_gaps or not new:
            on_event("No more gaps, moving on.")
            break

        on_event(f"Round {round_no}: {len(new)} new sub-questions:\n" +
                 "\n".join(f"- {s.question}" for s in new))
        asked += [s.question for s in new]
        findings += research_all(new)
    else:
        on_event("Round cap reached.")

    on_event("Writing the brief...")
    report = write(question, findings)

    on_event("Verifying citations...")
    report, issues = verify_and_fix(question, report, on_event)

    on_event(f"Done in {time.time() - t0:.0f}s with {len(SOURCES)} sources "
             f"and {len(findings)} sub-questions answered.")
    return report, issues


def selftest() -> None:
    reset_sources()
    register("https://example.com/a", "Bank A case study",
             "Mid-size banks use AI agents to triage fraud alerts, cutting "
             "false positives by 30 percent in pilot programs.")
    test_report = """## Brief
Mid-size banks use AI agents to triage fraud alerts and reduce false positives in pilots [1].
These agents have cut total fraud losses by 85% across every regional bank in Europe [1].
Quantum computers now review every card transaction in real time around the world [7].
Regulators have already banned autonomous agents from approving any fraud case entirely.

## What we don't know
Long-term results are unclear."""
    print("Running verifier on a report with planted errors...\n")
    for x in verify(test_report):
        print(" -", x)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        q = "How are mid-size banks using AI agents in fraud operations?"
        report, issues = run_pipeline(q)
        print("\n" + report)
        if issues:
            print(f"\n⚠ {len(issues)} issue(s) still unresolved after one rewrite:")
            for x in issues:
                print("  -", x)
        else:
            print("\n✓ All checked claims passed verification.")
        print("\nSOURCES:")
        for i, s in sorted(SOURCES.items()):
            print(f"  [{i}] {s['title']} - {s['url']}")

