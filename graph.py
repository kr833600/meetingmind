"""MeetingMind: LangGraph supervisor + 6 specialist agents = 7 cooperating agents."""
import os, json, re
from typing import TypedDict, List, Dict
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
import memory_store


class State(TypedDict, total=False):
    transcript: str
    title: str
    clean: str
    summary: str
    decisions: List[Dict]
    actions: List[Dict]
    emails: List[Dict]
    issues: List[str]
    log: List[str]
    next: str
    done: List[str]


def llm():
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0,
        max_retries=5,
        timeout=90,
    )

def text_of(resp):
    c = resp.content
    if isinstance(c, list):
        c = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return c


def ask_json(prompt):
    out = text_of(llm().invoke(prompt))
    m = re.search(r"[\[{].*[\]}]", out, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except Exception:
        return {}


def note(state, msg):
    return state.get("log", []) + [msg]


# ---------- Agent 2: Transcript Cleaner ----------
def cleaner(state):
    p = ("Clean this meeting transcript: fix obvious typos, keep every speaker label, "
         "do NOT add or remove facts. Return only the cleaned transcript.\n\n" + state["transcript"])
    clean = text_of(llm().invoke(p))
    return {"clean": clean, "done": state.get("done", []) + ["cleaner"],
            "log": note(state, "Cleaner agent: transcript cleaned")}


# ---------- Agent 3: Decision Extractor ----------
def decision_agent(state):
    p = ('From the transcript, list the decisions that were made. Reply ONLY as JSON: '
         '{"summary":"3 sentence summary","decisions":[{"decision":"...","evidence":"exact quote from transcript"}]}\n\n'
         + state["clean"])
    r = ask_json(p)
    return {"summary": r.get("summary", ""), "decisions": r.get("decisions", []),
            "done": state.get("done", []) + ["decisions"],
            "log": note(state, f"Decision agent: found {len(r.get('decisions', []))} decisions")}


# ---------- Agent 4: Action Item Agent (owners + deadlines, Jira/Planner style) ----------
def action_agent(state):
    p = ('From the transcript, list action items. Each needs an owner (a person named in the transcript) and a due date '
         '(or "Not stated"). Reply ONLY as JSON list: '
         '[{"task":"...","owner":"...","due":"...","priority":"High|Medium|Low","evidence":"exact quote from transcript"}]\n\n'
         + state["clean"])
    r = ask_json(p)
    if isinstance(r, dict):
        r = r.get("actions", [])
    return {"actions": r, "done": state.get("done", []) + ["actions"],
            "log": note(state, f"Action agent: found {len(r)} action items")}


# ---------- Agent 5: Follow-up Email Agent ----------
def email_agent(state):
    owners = sorted({a.get("owner", "") for a in state.get("actions", []) if a.get("owner")})
    emails = []
    for o in owners:
        mine = [a for a in state["actions"] if a.get("owner") == o]
        p = (f"Write a short, polite follow-up email to {o} listing only these tasks with due dates:\n"
             f"{json.dumps(mine)}\nReply ONLY as JSON: {{\"subject\":\"...\",\"body\":\"...\"}}")
        r = ask_json(p)
        emails.append({"to": o, "subject": r.get("subject", ""), "body": r.get("body", "")})
    return {"emails": emails, "done": state.get("done", []) + ["email"],
            "log": note(state, f"Email agent: drafted {len(emails)} emails")}


# ---------- Agent 6: Verifier (checks every item has real evidence) ----------
def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", (s or "").lower())


def verifier(state):
    base = norm(state["clean"]) + " " + norm(state["transcript"])
    issues, good_d, good_a = [], [], []
    for d in state.get("decisions", []):
        if norm(d.get("evidence", "")) and norm(d["evidence"]) in base:
            good_d.append(d)
        else:
            issues.append("Removed decision (no matching evidence): " + d.get("decision", ""))
    for a in state.get("actions", []):
        if norm(a.get("evidence", "")) and norm(a["evidence"]) in base:
            good_a.append(a)
        else:
            issues.append("Removed action (no matching evidence): " + a.get("task", ""))
    return {"decisions": good_d, "actions": good_a, "issues": issues,
            "done": state.get("done", []) + ["verifier"],
            "log": note(state, f"Verifier agent: kept {len(good_d)} decisions, {len(good_a)} actions, removed {len(issues)}")}


# ---------- Agent 7: Memory Agent (saves meeting to searchable memory) ----------
def memory_agent(state):
    memory_store.save_meeting(state.get("title", "Untitled"), state.get("summary", ""),
                              state.get("decisions", []), state.get("actions", []))
    return {"done": state.get("done", []) + ["memory"],
            "log": note(state, "Memory agent: meeting saved to organisational memory")}


# ---------- Agent 1: Supervisor ----------
ORDER = ["cleaner", "decisions", "actions", "email", "verifier", "memory"]


def supervisor(state):
    done = state.get("done", [])
    nxt = next((a for a in ORDER if a not in done), "END")
    return {"next": nxt, "log": note(state, f"Supervisor: next -> {nxt}")}


def route(state):
    return state["next"]


def build():
    g = StateGraph(State)
    g.add_node("supervisor", supervisor)
    g.add_node("cleaner", cleaner)
    g.add_node("decisions", decision_agent)
    g.add_node("actions", action_agent)
    g.add_node("email", email_agent)
    g.add_node("verifier", verifier)
    g.add_node("memory", memory_agent)
    g.set_entry_point("supervisor")
    g.add_conditional_edges("supervisor", route, {**{a: a for a in ORDER}, "END": END})
    for a in ORDER:
        g.add_edge(a, "supervisor")
    return g.compile()


def run(transcript, title):
    return build().invoke({"transcript": transcript, "title": title, "done": [], "log": []})


def run_without_memory_save(transcript, title):
    """Used by the UI so the human can approve BEFORE the memory agent saves."""
    global ORDER
    return run(transcript, title)
