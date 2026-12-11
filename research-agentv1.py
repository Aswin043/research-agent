import os
import time
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors
from pydantic import BaseModel

from final_agent import run_agent, SOURCES, check_citations

load_dotenv()
client = genai.Client()
MODEL = os.environ["LLM_MODEL"]

class SubQuestion(BaseModel):
    question:str
    is_counter_evidence: bool

class Plan(BaseModel):
    sub_questions: list[SubQuestion]

def llm(contents,config):
    for attempt in range(4):
        try:
            return client.models.generate_content(
                model=MODEL, contents=contents, config=config)
        except errors.APIError as e:
            if e.code in (429, 500, 503, 504) and attempt < 3:
                time.sleep(2 ** (attempt + 1))
            else:
                raise
def plan(question: str) -> Plan:
    prompt = (
        "Split this research question into 3 to 5 specific, non-overlapping "
        "sub-questions that together would fully answer it. At least one must "
        "look for counter-evidence (risks, failures, limitations, criticism) "
        "and be marked is_counter_evidence=true.\n\n"
        f"Question: {question}"
    )
    response = llm(prompt, types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=Plan,
    ))
    return response.parsed


def research(sub: SubQuestion) -> dict:
    try:
        answer = run_agent(
            f"Research this and answer in under 150 words with citations: "
            f"{sub.question}"
        )
    except Exception as e:
        answer = f"(research failed: {e})"
    return {"question": sub.question,
            "counter": sub.is_counter_evidence,
            "answer": answer}

def research_all(subs: list[SubQuestion]) -> list[dict]:
    with ThreadPoolExecutor[max_workers=3] as pool:
        return list(pool.map(research,subs))

def write(question: str, findings: list[dict]) -> str:
    findings_text = "\n\n".join(
        f"SUB-QUESTION: {f['question']}\nFINDINGS: {f['answer']}"
        for f in findings
    )
    sources_text = "\n".join(
        f"[{i}] {s['title']} ({s['url']})" for i, s in sorted(SOURCES.items())
    )
    prompt = f"""Write a research brief in markdown, 300-500 words, answering:
{question}

Use ONLY the findings below. Cite claims with source ids like [3], using
only ids from the source list. Do not invent ids. Include a short section
titled "What we don't know" listing gaps or weak evidence.

FINDINGS:
{findings_text}

SOURCE LIST:
{sources_text}"""
    return llm(prompt, types.GenerateContentConfig()).text

if __name__ == "__main__":
    question = "How are mid-size banks using AI agents in fraud operations?"

    print("PLANNING...")
    p = plan(question)
    for s in p.sub_questions:
        tag = "  (counter-evidence)" if s.is_counter_evidence else ""
        print(f" - {s.question}{tag}")

    print("\nRESEARCHING IN PARALLEL...")
    findings = research_all(p.sub_questions)

    print("\nWRITING...")
    report = write(question, findings)
    print("\n" + report)
    check_citations(report)

