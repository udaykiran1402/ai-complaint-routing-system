"""Shared grievance operations store. SQLite sandbox / PostgreSQL configured deployment."""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from src.config import OFFICERS
from src.triage.resolution import recommend_resolution
from src.triage.casebook import operational_priority

DEPARTMENTS = [o["name"] for o in OFFICERS]
AREAS = ["Demo Colony A", "Demo Colony B", "Demo Market Area"]
PERSONAS = {
    "Demo resident 1": ("Demo Resident A", "0000000001", "Sample House 01, Demo Street"),
    "Demo resident 2": ("Demo Resident B", "0000000002", "Sample House 02, Demo Street"),
    "Demo resident 3": ("Demo Resident C", "0000000003", "Sample House 03, Demo Street"),
    "Demo resident 4": ("Demo Resident D", "0000000004", "Sample House 04, Demo Street"),
}
STATUSES = ("Received", "Assigned", "In progress", "Resolved")
SCHEMA = [
    """CREATE TABLE IF NOT EXISTS complaints (
        id TEXT PRIMARY KEY, created TEXT NOT NULL, name TEXT NOT NULL, mobile TEXT NOT NULL,
        address TEXT NOT NULL, area TEXT NOT NULL, area_key TEXT NOT NULL,
        title TEXT NOT NULL, issue_key TEXT NOT NULL, description TEXT NOT NULL,
        department TEXT NOT NULL, priority TEXT NOT NULL, eta_days REAL NOT NULL,
        plan_json TEXT NOT NULL, status TEXT NOT NULL, source TEXT NOT NULL,
        token_hash TEXT NOT NULL, needs_review INTEGER NOT NULL, input_type TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS workers (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, skill TEXT NOT NULL,
        profile TEXT NOT NULL, active INTEGER NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS tasks (
        id TEXT PRIMARY KEY, complaint_id TEXT NOT NULL REFERENCES complaints(id),
        worker_id TEXT NOT NULL REFERENCES workers(id), assigned TEXT NOT NULL, due TEXT NOT NULL,
        started TEXT, completed TEXT, status TEXT NOT NULL, note TEXT NOT NULL,
        rework_count INTEGER NOT NULL DEFAULT 0
    )""",
    """CREATE UNIQUE INDEX IF NOT EXISTS one_active_task ON tasks(complaint_id)
        WHERE status IN ('Assigned', 'In progress')""",
    """CREATE TABLE IF NOT EXISTS feedback (
        task_id TEXT PRIMARY KEY REFERENCES tasks(id), stars INTEGER NOT NULL CHECK(stars BETWEEN 1 AND 5),
        created TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS activity (
        id TEXT PRIMARY KEY, complaint_id TEXT NOT NULL REFERENCES complaints(id),
        at TEXT NOT NULL, action TEXT NOT NULL, detail TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS complaint_match ON complaints(area_key, issue_key, created)",
    "CREATE INDEX IF NOT EXISTS worker_task ON tasks(worker_id, status)",
]

def now():
    return datetime.now(timezone.utc)

def iso(value=None):
    return (value or now()).isoformat(timespec="seconds")

def uid(prefix):
    return prefix + "-" + uuid4().hex[:16].upper()

def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def normalize_area(value):
    return " ".join(re.findall(r"\w+", value.casefold(), flags=re.UNICODE))

def validate_mobile(value):
    value = re.sub(r"[\s()-]", "", value)
    if not re.fullmatch(r"\+?\d{10,15}", value):
        raise ValueError("Enter a valid mobile number (10–15 digits, optional country code).")
    digits = value.lstrip("+")
    if len(digits) == 10 and not value.startswith("+"):
        return "+91" + digits
    return "+" + digits

def password_hash(password, salt=None):
    """Generate a manager hash locally; never put passwords in Git."""
    if len(password) < 12:
        raise ValueError("Manager password must be at least 12 characters.")
    salt = salt or secrets.token_hex(16)
    value = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600_000).hex()
    return f"pbkdf2_sha256$600000${salt}${value}"

def verify_password(password, expected):
    try:
        algorithm, rounds, salt, _ = expected.split("$")
        if algorithm != "pbkdf2_sha256" or rounds != "600000":
            return False
        return hmac.compare_digest(password_hash(password, salt), expected)
    except (ValueError, TypeError, AttributeError):
        return False

class Store:
    def __init__(self, *, demo=True, database_url=None, sqlite_path=None, seed=True):
        self.demo = demo
        self.dsn = database_url
        if demo:
            self.path = str(sqlite_path or Path(tempfile.gettempdir()) / "complaint-platform-v1.sqlite3")
        elif not (database_url and database_url.startswith(("postgresql://", "postgres://"))):
            raise RuntimeError("Private mode requires a PostgreSQL connection URL.")
        with self.connection() as db:
            for sql in SCHEMA:
                db.execute(sql)
        if demo and seed:
            self.seed_demo()

    @contextmanager
    def connection(self):
        if self.demo:
            conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("BEGIN IMMEDIATE")
        else:
            import psycopg
            from psycopg.rows import dict_row
            conn = psycopg.connect(self.dsn, row_factory=dict_row, connect_timeout=8, sslmode="require")
        class Query:
            def execute(_, sql, args=()):
                return conn.execute(sql if self.demo else sql.replace("?", "%s"), args)
        try:
            yield Query()
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _row(row):
        return dict(row) if row else None

    @staticmethod
    def _activity(db, complaint_id, action, detail=""):
        db.execute("INSERT INTO activity VALUES (?,?,?,?,?)", (uid("EV"), complaint_id, iso(), action, detail))

    def seed_demo(self):
        with self.connection() as db:
            for i, department in enumerate(DEPARTMENTS, 1):
                db.execute("""INSERT INTO workers VALUES (?,?,?,?,?) ON CONFLICT(id) DO NOTHING""",
                           (f"DEMO-W{i:02}", f"Demo Technician {i:02}", department, "Fictional skilled worker", 1))
            # Explicitly labelled fictional history, never presented as real submissions/rating evidence.
            specs = [
                ("Restore water supply", "Water Supply Officer", "Demo Colony A", 5, "Resolved"),
                ("Restore water supply", "Water Supply Officer", "Demo Colony A", 2, "Received"),
                ("Inspect and repair road damage", "Road Maintenance Officer", "Demo Colony A", 4, "Resolved"),
                ("Restore waste collection and cleanup", "Sanitation Officer", "Demo Colony B", 3, "Received"),
                ("Investigate the electricity service fault", "Electricity Officer", "Demo Colony A", 1, "Received"),
            ]
            for i, (title, dept, area, days, status) in enumerate(specs, 1):
                db.execute("""INSERT INTO complaints VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                              ON CONFLICT(id) DO NOTHING""",
                           (f"DEMO-REF-{i:02}", iso(now()-timedelta(days=days)), "Fictional Sample Resident",
                            f"000000100{i}", f"Sample address {i}, {area}", area, normalize_area(area),
                            title, title, title, dept, "Medium", 3.0, "[]", status, "Fictional seed",
                            digest(secrets.token_urlsafe(32)), 0, "Seeded sample"))

    def submit(self, prediction, input_type, *, name="", mobile="", address="", area="", persona=None):
        plan = recommend_resolution(prediction)
        priority, urgent_signals = operational_priority(prediction)
        known = plan["source"] == "Department + issue-specific rule"
        issue = plan["title"] if known else ""
        title = plan["title"] if known else "Manual review required"
        department = prediction["department"]
        if department not in DEPARTMENTS or priority not in ("Low", "Medium", "High"):
            raise ValueError("Invalid AI recommendation.")
        if self.demo:
            if persona not in PERSONAS or area not in AREAS:
                raise ValueError("Select a fictional resident and demo locality.")
            name, mobile, address = PERSONAS[persona]
            address += ", " + area
            # Do not save arbitrary user text, names, addresses, phone numbers or media in the public sandbox.
            description = title
            input_type = "Demo input"
        else:
            name, address, area = name.strip(), address.strip(), area.strip()
            mobile = validate_mobile(mobile)
            if not 2 <= len(name) <= 100 or not 5 <= len(address) <= 300 or not 2 <= len(area) <= 100:
                raise ValueError("Enter a name, full service address and locality.")
            description = prediction["text"][:3000]
        token = secrets.token_urlsafe(24)
        ticket = uid("CR")
        with self.connection() as db:
            if self.demo and db.execute("SELECT COUNT(*) AS n FROM complaints").fetchone()["n"] >= 500:
                raise ValueError("Public sandbox capacity reached; use a private deployment for more cases.")
            db.execute("""INSERT INTO complaints VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                       (ticket, iso(), name, mobile, address, area, normalize_area(area), title, issue,
                        description, department, priority, float(prediction["eta_days"]),
                        json.dumps(plan["steps"]), "Received", "Demo submission" if self.demo else "Submitted complaint",
                        digest(token), int(prediction["policy"]["needs_review"] or bool(urgent_signals)), input_type))
            self._activity(db, ticket, "Received", "AI recommendation prepared; awaiting manager review.")
        return ticket, token

    def _authorized(self, db, ticket, token):
        if not isinstance(token, str) or not 20 <= len(token) <= 100:
            return None
        row = db.execute("SELECT * FROM complaints WHERE id=?", (ticket.strip().upper(),)).fetchone()
        if row and hmac.compare_digest(row["token_hash"], digest(token)):
            return dict(row)
        return None

    @staticmethod
    def _public_matches(db, complaint):
        # Strict issue + locality match, exclude reports from the same mobile/contact.
        if not complaint["issue_key"]:
            return []
        return [dict(r) for r in db.execute("""SELECT id, created, area, title, status, source
            FROM complaints WHERE area_key=? AND issue_key=? AND mobile<>? AND id<>?
            ORDER BY created DESC LIMIT 25""",
            (complaint["area_key"], complaint["issue_key"], complaint["mobile"], complaint["id"])).fetchall()]

    def track(self, ticket, token):
        with self.connection() as db:
            case = self._authorized(db, ticket, token)
            if not case:
                return None
            task = self._row(db.execute("""SELECT t.*, w.name AS worker_name, w.skill, w.profile
                FROM tasks t JOIN workers w ON w.id=t.worker_id WHERE t.complaint_id=?
                ORDER BY CASE WHEN t.status IN ('Assigned','In progress') THEN 0 WHEN t.status='Completed' THEN 1 ELSE 2 END,
                t.assigned DESC, t.id DESC LIMIT 1""", (case["id"],)).fetchone())
            worker = None
            if task:
                worker = self._stats(db, task["worker_id"])
                task["rating"] = self._row(db.execute("SELECT stars FROM feedback WHERE task_id=?", (task["id"],)).fetchone())
                # Do not send manager notes or other customer records to the tracking view.
                task.pop("note", None)
            public = {key:case[key] for key in ("id","created","area","title","description","department","priority","eta_days","status","input_type","needs_review")}
            public["steps"] = json.loads(case["plan_json"])
            public["matches"] = self._public_matches(db, case)
            public["task"] = task
            public["worker_stats"] = worker
            return public

    def inbox(self):
        with self.connection() as db:
            return [dict(r) for r in db.execute("""SELECT id,created,name,mobile,address,area,title,description,
                department,priority,eta_days,status,source,needs_review,input_type,plan_json
                FROM complaints ORDER BY created DESC LIMIT 500""").fetchall()]

    def add_worker(self, name, skill, profile=""):
        if self.demo:
            raise ValueError("The public sandbox uses fixed fictional worker profiles.")
        name, profile = name.strip(), profile.strip()
        if not 2 <= len(name) <= 100 or skill not in DEPARTMENTS or len(profile) > 200:
            raise ValueError("Enter a worker display name, skill and short public role.")
        worker_id = uid("W")
        with self.connection() as db:
            db.execute("INSERT INTO workers VALUES (?,?,?,?,?)", (worker_id,name,skill,profile,1))
        return worker_id

    def workers(self):
        with self.connection() as db:
            workers = [dict(r) for r in db.execute("SELECT * FROM workers WHERE active=1 ORDER BY name").fetchall()]
            for w in workers:
                w.update(self._stats(db,w["id"]))
            return workers

    def _stats(self, db, worker_id):
        row = dict(db.execute("""SELECT COUNT(*) AS total,
            COALESCE(SUM(CASE WHEN t.status='Completed' THEN 1 ELSE 0 END),0) AS completed,
            COALESCE(SUM(CASE WHEN t.status='Completed' AND t.completed<=t.due THEN 1 ELSE 0 END),0) AS on_time,
            COALESCE(SUM(t.rework_count),0) AS reworks, COUNT(f.stars) AS ratings, AVG(f.stars) AS average
            FROM tasks t LEFT JOIN feedback f ON t.id=f.task_id WHERE t.worker_id=?""", (worker_id,)).fetchone())
        row["completion_rate"] = row["completed"]/row["total"] if row["total"] else None
        row["on_time_rate"] = row["on_time"]/row["completed"] if row["completed"] else None
        return row

    def assign(self, complaint_id, worker_id, hours):
        hours = int(hours)
        if not 1 <= hours <= 720:
            raise ValueError("Task deadline must be 1–720 hours.")
        with self.connection() as db:
            # Conditional status update serializes racing assignments (SQLite / PG).
            case = db.execute("SELECT * FROM complaints WHERE id=?", (complaint_id,)).fetchone()
            worker = db.execute("SELECT * FROM workers WHERE id=? AND active=1", (worker_id,)).fetchone()
            if not case or not worker or case["status"] != "Received":
                raise ValueError("Complaint is not awaiting assignment or worker is unavailable.")
            if case["source"] == "Fictional seed":
                raise ValueError("Seeded sample history is read-only.")
            if not case["needs_review"] and worker["skill"] != case["department"]:
                raise ValueError("Select a worker in the recommended department.")
            changed = db.execute("UPDATE complaints SET status='Assigned', department=? WHERE id=? AND status='Received'",
                                 (worker["skill"], complaint_id)).rowcount
            if changed != 1:
                raise ValueError("This complaint was already assigned.")
            task = uid("TASK")
            start = now()
            db.execute("INSERT INTO tasks VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (task, complaint_id, worker_id, iso(start), iso(start+timedelta(hours=hours)), None, None, "Assigned", "", 0))
            self._activity(db, complaint_id, "Assigned", task)
            return task

    def tasks(self):
        with self.connection() as db:
            return [dict(r) for r in db.execute("""SELECT t.*, w.name AS worker_name, w.skill, c.title, c.area,
                f.stars FROM tasks t JOIN workers w ON t.worker_id=w.id
                JOIN complaints c ON t.complaint_id=c.id LEFT JOIN feedback f ON t.id=f.task_id
                ORDER BY t.assigned DESC LIMIT 500""").fetchall()]

    def advance(self, task_id, action, note=""):
        with self.connection() as db:
            task = db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
            if not task:
                raise ValueError("Unknown task.")
            before = task["status"]
            note = note.strip()
            # The public sandbox stores fixed verification phrases, never arbitrary private text.
            if self.demo and action in ("Complete","Request rework","Cancel"):
                note = {"Complete":"Demo verification completed.", "Request rework":"Demo rework requested.", "Cancel":"Demo task cancelled."}[action]
            if action != "Start" and not note:
                raise ValueError("A verification or reason note is required.")
            if action == "Start" and before == "Assigned":
                target, case_status = "In progress", "In progress"
            elif action == "Complete" and before == "In progress":
                target, case_status = "Completed", "Resolved"
            elif action == "Request rework" and before == "In progress":
                target, case_status = "In progress", "In progress"
            elif action == "Cancel" and before in ("Assigned","In progress"):
                target, case_status = "Cancelled", "Received"
            else:
                raise ValueError("Action is not allowed for the current task status.")
            changed = db.execute("""UPDATE tasks SET status=?, started=?, completed=?, note=?,
                rework_count=rework_count+? WHERE id=? AND status=?""",
                (target, iso() if action == "Start" else task["started"], iso() if action == "Complete" else None,
                 note[:500], int(action=="Request rework"), task_id, before)).rowcount
            if changed != 1:
                raise ValueError("Task changed; refresh and try again.")
            db.execute("UPDATE complaints SET status=? WHERE id=?", (case_status, task["complaint_id"]))
            self._activity(db, task["complaint_id"], action, note[:500])

    def rate(self, ticket, token, stars):
        if type(stars) is not int or not 1 <= stars <= 5:
            raise ValueError("Choose a rating from 1 to 5.")
        with self.connection() as db:
            case = self._authorized(db, ticket, token)
            if not case or case["status"] != "Resolved":
                raise ValueError("Only the customer of a resolved complaint can rate its worker.")
            task = db.execute("SELECT id FROM tasks WHERE complaint_id=? AND status='Completed' ORDER BY completed DESC LIMIT 1", (case["id"],)).fetchone()
            if not task:
                raise ValueError("No completed worker task found.")
            changed = db.execute("INSERT INTO feedback VALUES (?,?,?) ON CONFLICT(task_id) DO NOTHING",
                                 (task["id"], stars, iso())).rowcount
            if changed != 1:
                raise ValueError("This task has already been rated.")
