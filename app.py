import threading
import time
from urllib.parse import urlsplit

import streamlit as st

st.set_page_config(page_title='Research Agent', layout='centered')

@st.cache_resource
def pipeline_lock():
    return threading.Lock()


def safe_url(url):
    try:
        p = urlsplit(url)
        return p.scheme in ('http', 'https') and bool(p.hostname)
    except (ValueError, TypeError):
        return False


def render_report(result, key):
    st.markdown(result['report'])
    sources = result['sources']
    with st.expander(f'Sources ({len(sources)})'):
        for i, source in sorted(sources.items()):
            st.text(f"[{i}] {source.get('title') or source.get('url', '')}")
            if safe_url(source.get('url')):
                st.link_button('Open source', source['url'])
            if source.get('snippet'):
                st.caption(source['snippet'])
    if result['issues']:
        with st.expander('Unresolved verification issues'):
            for issue in result['issues']:
                st.text(issue)
    st.caption('Citation checks are sampled and heuristic, not a guarantee of accuracy.')
    export = result['report'] + '\n\n## Retrieved sources\n' + '\n'.join(
        f"[{i}] {s.get('title', '')} - {s.get('url', '')}" for i, s in sorted(sources.items()))
    st.download_button('Download report', export, 'research-report.md', 'text/markdown', key=f'download-{key}')


def render_activity(result):
    with st.expander(f"Research completed in {result['elapsed']:.1f}s"):
        for event in result['events']:
            st.text(event)


if 'history' not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header('Research Agent')
    if st.button('New chat', use_container_width=True):
        st.session_state.history = []
        st.rerun()
    st.caption('Current session')
    for turn in st.session_state.history:
        st.text(turn['question'][:70])
    st.divider()
    st.caption('Gemini + Tavily')
    st.link_button('GitHub', 'https://github.com/Aswin043/research-agent')

if not st.session_state.history:
    st.title('What would you like to research?')
    st.caption('Ask a question to explore evidence and generate a cited report.')

for i, turn in enumerate(st.session_state.history):
    with st.chat_message('user'):
        st.markdown(turn['question'])
    with st.chat_message('assistant'):
        render_activity(turn)
        render_report(turn, i)

question = st.chat_input('Ask a research question')
if question and question.strip():
    question = question.strip()
    with st.chat_message('user'):
        st.markdown(question)
    with st.chat_message('assistant'):
        events = []
        with st.status('Researching...', expanded=False) as status:
            def on_event(message):
                events.append(str(message))
                status.text(str(message))
            try:
                with pipeline_lock():
                    from research_agentv1 import run_pipeline, SOURCES
                    started = time.perf_counter()
                    report, issues = run_pipeline(question, on_event)
                    sources = {i: dict(s) for i, s in SOURCES.items()}
                    elapsed = time.perf_counter() - started
                result = dict(question=question, report=report, issues=list(issues), sources=sources, elapsed=elapsed, events=events)
                status.update(label=f'Research completed in {elapsed:.1f}s', state='complete', expanded=False)
            except Exception as exc:
                status.update(label='Research failed', state='error', expanded=False)
                st.error(f'Research failed ({type(exc).__name__}). Check API configuration and quota, then retry.')
                st.stop()
        st.session_state.history.append(result)
        render_report(result, len(st.session_state.history)-1)
