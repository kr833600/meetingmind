import os, io, json
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
try:
    if "GOOGLE_API_KEY" in st.secrets:
        os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except Exception:
    pass
import graph, memory_store

st.set_page_config(page_title="MeetingMind", page_icon="🧠", layout="wide")
st.title("🧠 MeetingMind – Meeting-to-Action Agent Team")
st.caption("7 cooperating agents (LangGraph): Supervisor, Cleaner, Decision, Action, Email, Verifier, Memory")

tab1, tab2, tab3 = st.tabs(["1. Analyse a meeting", "2. Ask past meetings", "3. About / Agents"])

with tab1:
    title = st.text_input("Meeting title", "Orion weekly sync")
    up = st.file_uploader("Upload transcript (.txt)", type=["txt"])
    text = up.read().decode("utf-8") if up else st.text_area("...or paste transcript", height=220)
    if st.button("Run agents", type="primary") and text.strip():
        with st.spinner("Agents are working..."):
            st.session_state["res"] = graph.run(text, title)
    res = st.session_state.get("res")
    if res:
        st.subheader("Agent activity log")
        st.code("\n".join(res["log"]))
        st.subheader("Summary")
        st.write(res["summary"])
        st.subheader("Verified decisions")
        st.dataframe(pd.DataFrame(res["decisions"]), use_container_width=True)
        st.subheader("Action items (human-in-the-loop: edit, then approve)")
        df = st.data_editor(pd.DataFrame(res["actions"]), num_rows="dynamic", use_container_width=True)
        if res["issues"]:
            st.warning("Verifier removed unsupported items:\n- " + "\n- ".join(res["issues"]))
        st.subheader("Draft follow-up emails")
        for e in res["emails"]:
            with st.expander(f"To: {e['to']} – {e['subject']}"):
                st.write(e["body"])
        if st.button("✅ Approve & export to Planner/Jira CSV"):
            os.makedirs("outbox", exist_ok=True)
            df.to_csv("outbox/planner_tasks.csv", index=False)
            st.success("Approved! Tasks exported. (Emails are saved as drafts only - no real sending.)")
            st.download_button("Download planner_tasks.csv", df.to_csv(index=False), "planner_tasks.csv")

with tab2:
    q = st.text_input("Ask something, e.g. 'When is the beta launch?'")
    if st.button("Search memory") and q:
        hits = memory_store.search(q)
        if not hits:
            st.info("No past meeting matches. Analyse a meeting first.")
        else:
            ctx = json.dumps(hits)[:6000]
            ans = graph.text_of(graph.llm().invoke(
                f"Answer ONLY using these past meeting records. If not found, say so.\nRecords: {ctx}\nQuestion: {q}"))
            st.write(ans)
            st.caption("Sources: " + ", ".join(f"{h['title']} ({h['date']})" for h in hits))

with tab3:
    st.markdown("""
**Supervisor** routes work · **Cleaner** fixes transcript · **Decision agent** finds decisions ·
**Action agent** finds owners and deadlines · **Email agent** drafts follow-ups ·
**Verifier** removes anything without evidence in the transcript · **Memory agent** stores meetings for search.
""")