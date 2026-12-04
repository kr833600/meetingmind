import sqlite3, json, datetime

DB = "meetings.db"

def _conn():
    c = sqlite3.connect(DB)
    c.execute("CREATE TABLE IF NOT EXISTS meetings(id INTEGER PRIMARY KEY, title TEXT, date TEXT, summary TEXT, decisions TEXT, actions TEXT)")
    return c

def save_meeting(title, summary, decisions, actions):
    c = _conn()
    c.execute("INSERT INTO meetings(title,date,summary,decisions,actions) VALUES(?,?,?,?,?)",
              (title, datetime.date.today().isoformat(), summary, json.dumps(decisions), json.dumps(actions)))
    c.commit(); c.close()

def all_meetings():
    c = _conn()
    rows = c.execute("SELECT id,title,date,summary,decisions,actions FROM meetings ORDER BY id DESC").fetchall()
    c.close()
    return [dict(id=r[0], title=r[1], date=r[2], summary=r[3], decisions=json.loads(r[4]), actions=json.loads(r[5])) for r in rows]

def search(query, k=3):
    words = [w for w in query.lower().split() if len(w) > 2]
    scored = []
    for m in all_meetings():
        text = json.dumps(m).lower()
        score = sum(text.count(w) for w in words)
        if score: scored.append((score, m))
    scored.sort(key=lambda x: -x[0])
    return [m for _, m in scored[:k]]
