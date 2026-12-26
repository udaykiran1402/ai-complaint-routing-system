"""Session-local case workflow with auditable transitions and SLA policy."""
from datetime import datetime, timedelta, timezone
from uuid import uuid4
import re
from copy import deepcopy

SLA_HOURS = {"High": 24, "Medium": 72, "Low": 168}
STATUSES = ("Needs review", "Assigned", "In progress", "Resolved")
# Explicit safety-oriented human-review signal, not an automated emergency service.
URGENT_PATTERN = re.compile(r"\b(?:sparking|fire|emergency|dangerous|electrocution|outbreak|collapsed|collapse|accident|health hazard|exposed wires)\b", re.I)

def now():
    return datetime.now(timezone.utc)

def iso(dt):
    return dt.isoformat(timespec="seconds")

def urgency_signals(text):
    return sorted({m.group(0).lower() for m in URGENT_PATTERN.finditer(text)})

def operational_priority(prediction):
    signals = urgency_signals(prediction["text"])
    return ("High" if signals else prediction["priority"]), signals

def create_case(prediction, duplicates=(), at=None, input_type="Text", related=()):
    at = at or now()
    priority, signals = operational_priority(prediction)
    reasons = list(prediction["policy"]["reasons"])
    if signals:
        reasons.append("Urgency terms require human review: " + ", ".join(signals))
    if duplicates:
        reasons.append("Possible duplicate in the current session")
    from src.triage.resolution import recommend_resolution
    status = "Needs review" if reasons or prediction["policy"]["needs_review"] else "Assigned"
    return {
        "id": "CR-" + uuid4().hex[:12].upper(),
        "text": prediction["text"], "input_type": input_type,
        "model": prediction["model"], "prediction": deepcopy(prediction),
        "department": prediction["department"] if status == "Assigned" else None,
        "priority": priority, "status": status,
        "created": iso(at), "due": iso(at + timedelta(hours=SLA_HOURS[priority])),
        "duplicates": list(duplicates), "related": list(related), "review_reasons": reasons,
        "resolution_plan": recommend_resolution(prediction), "resolution_note": None,
        "events": [{"at": iso(at), "action": "Created", "detail": status}],
        "resolved": None,
    }

def transition(case, action, *, department=None, note="", at=None):
    at = at or now()
    c = deepcopy(case)
    allowed = {
        "Needs review": {"Approve assignment", "Assign different department"},
        "Assigned": {"Start work", "Assign different department"},
        "In progress": {"Resolve", "Assign different department"},
        "Resolved": {"Reopen"},
    }
    if action not in allowed[c["status"]]:
        raise ValueError("Transition not permitted from current status.")
    if action in {"Approve assignment", "Assign different department"}:
        from src.triage.engine import DEPARTMENTS
        target = department or c["prediction"]["department"]
        if target not in DEPARTMENTS:
            raise ValueError("Select a valid department.")
        if action == "Assign different department" and not note.strip():
            raise ValueError("A reason is required for reassignment.")
        c["department"] = target
        c["status"] = "Assigned"
    elif action == "Start work":
        c["status"] = "In progress"
    elif action == "Resolve":
        if not note.strip():
            raise ValueError("A resolution note is required.")
        c["status"], c["resolved"] = "Resolved", iso(at)
        c["resolution_note"] = note.strip()
    elif action == "Reopen":
        if not note.strip():
            raise ValueError("A reopening reason is required.")
        c["status"], c["resolved"] = "In progress", None
        c["resolution_note"] = None
    c["events"].append({"at": iso(at), "action": action,
                        "detail": f"{c['status']} | {c['department'] or 'Unassigned'}" + (f" | {note.strip()}" if note.strip() else "")})
    return c

def sla_state(case, at=None):
    at = at or now()
    deadline = datetime.fromisoformat(case["due"])
    if case["status"] == "Resolved":
        return "Resolved late" if datetime.fromisoformat(case["resolved"]) > deadline else "Resolved on time"
    hours = (deadline - at).total_seconds() / 3600
    return "Overdue — escalate" if hours <= 0 else "Due soon" if hours <= 12 else "On track"

def metrics(cases, at=None):
    at = at or now()
    return {"total": len(cases),
            "review": sum(c["status"] == "Needs review" for c in cases),
            "active": sum(c["status"] in ("Assigned", "In progress") for c in cases),
            "resolved": sum(c["status"] == "Resolved" for c in cases),
            "overdue": sum(sla_state(c, at) == "Overdue — escalate" for c in cases)}


def related_case_details(matches, cases):
    """Join recorded session outcomes to ranked IDs, with no invented history."""
    by_id = {case["id"]: case for case in cases}
    rows = []
    for item in matches:
        case = by_id.get(item["case_id"])
        if case is None:
            continue
        days = None
        note = None
        if case["status"] == "Resolved" and case.get("resolved"):
            days = max(0.0, (datetime.fromisoformat(case["resolved"]) -
                             datetime.fromisoformat(case["created"])).total_seconds() / 86400)
            note = case.get("resolution_note")
        rows.append({"case_id": case["id"], "text": case["text"], "similarity": item["similarity"],
                     "department": case["department"] or "Unassigned",
                     "status": case["status"], "eta_days": case["prediction"]["eta_days"],
                     "actual_days": days, "resolution_note": note})
    return rows
