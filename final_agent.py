import os 
import re
import time
from dotenv import load_dotenv
from google import genai 
from google.genai import types 
from tavily import TavilyClient
import threading
_lock = threading.Lock()

load_dotenv()
client = genai.Client()
MODEL = os.environ["LLM_MODEL"]
tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

SOURCES: dict[int, dict] = {}     # id -> {"url", "title", "snippet"}
_url_to_id: dict[str, int] = {}


def register(url: str, title: str, snippet: str) -> int:
    with _lock:
        if url not in _url_to_id:
            new_id = len(_url_to_id) + 1
            _url_to_id[url] = new_id
            SOURCES[new_id] = {"url": url, "title": title, "snippet": snippet}
    return _url_to_id[url]

def web_search(query:str) -> dict:
    try:
        raw = tavily.search(query=query, max_results=4)
    except Exception as e:
        return {"error": f"search failed: {e}"}
    results = []
    for r in raw.get("results", []):
        snippet = r.get("content", "")[:500]          # keep context small
        sid = register(r["url"], r.get("title", ""), snippet)
        results.append({"id": sid, "title": r.get("title", ""),
                        "url": r["url"], "snippet": snippet})
    return {"results": results}

TOOLS = {"web_search":web_search}
SYSTEM =  """You are a research assistant.
- Use web_search to find information. Search more than once if needed.
- Answer ONLY from the search results. If they don't contain the answer, say so.
- Cite every factual claim with the result's id in square brackets, like [2].
- Never invent an id. Keep the answer under 200 words."""

config = types.GenerateContentConfig(
    system_instruction=SYSTEM,
    tools=list(TOOLS.values()),
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)

def call_llm(contents):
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
    raise RuntimeError("LLM kept failing")

def run_agent(question: str, max_steps: int = 6) -> str:
    contents = [types.Content(role="user", parts=[types.Part(text=question)])]
    for step in range(1, max_steps + 1):
        response = call_llm(contents)
        if not response.function_calls:
            return response.text
        contents.append(response.candidates[0].content)
        parts = []
        for call in response.function_calls:
            print(f"[step {step}] {call.name}({dict(call.args)})")
            try:
                result = TOOLS[call.name](**call.args)
            except Exception as e:
                result = {"error": str(e)}
            parts.append(types.Part.from_function_response(
                name=call.name, response={"result": result}))
        contents.append(types.Content(role="user", parts=parts))
    return "Stopped: hit the step limit."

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
    q = "What are the main ways banks use AI agents in fraud detection?"
    answer = run_agent(q)
    print("\nANSWER:\n", answer)
    check_citations(answer)

