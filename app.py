import streamlit as st
from research_agentv1 import run_pipeline, SOURCES

st.set_page_config(page_title="Deep Research Agent", page_icon="🔎", layout="wide")
st.title("🔎 Deep Research Agent")
st.caption("Plans, researches in parallel, reflects on gaps, and verifies every citation.")

question = st.text_input(
    "Research question",
    value="How are mid-size banks using AI agents in fraud operations?",
)

if st.button("Research", type="primary") and question.strip():
    status = st.status("Working...", expanded=True)

    def on_event(msg: str) -> None:
        status.write(msg)

    try:
        report, issues = run_pipeline(question.strip(), on_event)
    except Exception as e:
        status.update(label="Failed", state="error")
        st.error(f"Pipeline failed: {e}")
        st.stop()

    status.update(label="Done", state="complete", expanded=False)

    if issues:
        st.warning(f"{len(issues)} claim(s) still failed verification after one rewrite.")
        with st.expander("See unresolved issues"):
            for x in issues:
                st.write("-", x)
    else:
        st.success("All checked claims passed verification.")

    st.markdown(report)

    st.subheader("Sources")
    for i, s in sorted(SOURCES.items()):
        st.markdown(f"**[{i}]** [{s['title'] or s['url']}]({s['url']})")

