"""Public complaint tracking and manager operations; private contact data gated."""
import json
import os
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from src.triage.platform_store import AREAS, PERSONAS, DEPARTMENTS, Store, verify_password
from src.triage.metric_cards import render_metric_cards

def setting(name, default=""):
    val = os.getenv(name)
    if val is not None:
        return val
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return default

@st.cache_resource
def get_store(demo, dsn=""):
    return Store(demo=demo, database_url=dsn or None)

def configuration():
    mode = setting("COMPLAINT_PLATFORM_MODE", "demo").strip().lower()
    if mode not in ("demo", "private"):
        raise RuntimeError("Set COMPLAINT_PLATFORM_MODE to demo or private.")
    demo = mode == "demo"
    dsn = setting("COMPLAINT_DATABASE_URL", "")
    password = setting("COMPLAINT_MANAGER_PASSWORD_HASH", "")
    if not demo and (not dsn or not re.fullmatch(r"pbkdf2_sha256\$600000\$[0-9a-f]{32}\$[0-9a-f]{64}", password)):
        raise RuntimeError("Private mode needs PostgreSQL and the manager password hash. No personal data is accepted until setup is complete.")
    return get_store(demo, dsn if not demo else ""), demo, password

def display_date(value):
    if not value:
        return "—"
    return datetime.fromisoformat(value).astimezone(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y, %I:%M %p IST")

def percentage(value):
    return "—" if value is None else f"{100*value:.0f}%"

def rating_text(stats):
    return f"{stats['average']:.1f}/5 ({stats['ratings']} rating{'s' if stats['ratings'] != 1 else ''})" if stats and stats["ratings"] else "Not rated yet"

def manager_access(demo, expected):
    if demo:
        st.warning("Public sandbox manager: only fictional identities and AI issue labels are stored. Anyone can try these demo controls.")
        return True
    import time
    if (st.session_state.get("manager_authorized") == expected and
            time.monotonic() - st.session_state.get("manager_authenticated_at", 0) < 1800):
        if st.sidebar.button("Manager sign out"):
            st.session_state.pop("manager_authorized", None)
            st.session_state.pop("manager_authenticated_at", None)
            st.rerun()
        return True
    st.session_state.pop("manager_authorized", None)
    st.session_state.pop("manager_authenticated_at", None)
    st.title("Manager sign in")
    st.caption("Private contact details, work assignments and worker records are available only after authorization.")
    with st.form("manager_login", clear_on_submit=True):
        password = st.text_input("Manager password", type="password", max_chars=200)
        submit = st.form_submit_button("Sign in", type="primary")
    if submit:
        last = st.session_state.get("manager_attempt_at", 0)
        if time.monotonic() - last < 3:
            st.warning("Wait before retrying.")
            return False
        st.session_state.manager_attempt_at = time.monotonic()
        if verify_password(password, expected):
            st.session_state.manager_authorized = expected
            st.session_state.manager_authenticated_at = time.monotonic()
            st.rerun()
        st.error("Invalid credentials.")
    return False

def submission_form(store, demo, result, input_type):
    st.subheader("Submit complaint")
    st.caption("Send the AI-analyzed complaint to the manager and receive a private tracking code.")
    with st.form("submit_shared_complaint", clear_on_submit=True):
        if demo:
            st.info("Use a fictional resident. The public sandbox stores only the selected sample identity, locality and AI issue label, not the entered media or free text.")
            persona = st.selectbox("Fictional complainant", list(PERSONAS))
            area = st.selectbox("Affected locality", AREAS)
            st.caption("Fictional name, sample mobile and service address are linked to the selected resident; the manager can inspect them.")
            name = mobile = address = ""
        else:
            persona = None
            name = st.text_input("Full name", max_chars=100)
            mobile = st.text_input("Mobile number", max_chars=20)
            address = st.text_area("Full service address", max_chars=300)
            area = st.text_input("Locality / colony (shared area name, not exact house address)", max_chars=100)
            st.caption("Your name, phone, address and complaint are visible to the authorized manager. Only locality, issue label, submission date and status can appear in other users' matching results.")
        consent = st.checkbox("I understand how my complaint will be stored and displayed", value=False)
        submitted = st.form_submit_button("Submit complaint and get tracking code", type="primary", use_container_width=True)
    if not submitted:
        return None
    if not consent:
        st.warning("Confirm the information notice before submitting.")
        return None
    try:
        ticket, token = store.submit(result, input_type, name=name, mobile=mobile, address=address, area=area, persona=persona)
    except ValueError as exc:
        st.warning(str(exc))
        return None
    st.session_state.track_ticket = ticket
    st.session_state.track_secret = token
    return ticket

def show_tracking(store, ticket, token, *, show_secret=False):
    record = store.track(ticket, token)
    if not record:
        st.error("Tracking details do not match a complaint.")
        return
    if show_secret:
        st.success("Complaint received by the manager inbox. Save both values to reopen your private case.")
        st.markdown("**Complaint ID**")
        st.code(ticket, language=None)
        st.markdown("**Private tracking code**")
        st.code(token, language=None)
        st.caption("Keep the tracking code private. It is not recoverable from the manager inbox.")
    st.subheader("Complaint tracking")
    render_metric_cards([
        ("Status", record["status"]),
        ("Estimated resolution time", f"{record['eta_days']:.1f} days"),
        ("Priority", record["priority"]),
    ])
    st.write(f"**Issue:** {record['title']} · **Locality:** {record['area']}")
    st.caption("Submitted " + display_date(record["created"]) + " · " + record["department"])
    if record["needs_review"]:
        st.info("The AI recommendation requires manager review before assignment.")
    if record["steps"]:
        with st.expander("Recommended resolution plan", expanded=False):
            for step in record["steps"]:
                st.write("• " + step)
    st.subheader("Assigned worker")
    task = record["task"]
    if task and task["status"] != "Cancelled":
        stats = record["worker_stats"]
        st.markdown(f"**{task['worker_name']}**")
        st.write(task["skill"])
        st.caption(task["profile"])
        render_metric_cards([
            ("Customer rating", rating_text(stats)),
            ("Completed jobs", stats["completed"]),
            ("On-time completion", percentage(stats["on_time_rate"])),
        ])
        st.write(f"**Task status:** {task['status']}")
        st.caption(f"Assigned {display_date(task['assigned'])} · Target {display_date(task['due'])}")
        if task["completed"]:
            st.caption("Manager verified completion: " + display_date(task["completed"]))
            if task["rating"]:
                st.success(f"Your rating: {task['rating']['stars']}/5")
            else:
                with st.form("rate-" + ticket):
                    stars = st.slider("Rate the completed work", 1, 5, 5)
                    rate = st.form_submit_button("Submit rating")
                if rate:
                    try:
                        store.rate(ticket, token, stars)
                        st.rerun()
                    except ValueError as exc:
                        st.warning(str(exc))
    else:
        st.info("Awaiting manager assignment. The worker's name and performance will appear here once assigned.")
    st.subheader("Other people reporting the same issue")
    matches = record["matches"]
    if not matches:
        st.info("No matching report from a different contact in the same locality was found.")
    else:
        st.caption(f"{len(matches)} recent matching reports from different contacts (maximum 25). Same issue classification + locality; this does not prove a shared underlying fault. Other residents' identities and exact addresses are hidden.")
        st.dataframe(pd.DataFrame([{
            "Issue": r["title"], "Locality": r["area"], "Reported at": display_date(r["created"]),
            "Status": r["status"], "Record type": r["source"]
        } for r in matches]), hide_index=True, use_container_width=True)

def render_tracking_page(store):
    st.title("Track your complaint")
    st.caption("Access your own case with the ID and private tracking code provided at submission.")
    with st.form("track_complaint"):
        ticket = st.text_input("Complaint ID", value=st.session_state.get("track_ticket",""), max_chars=40)
        token = st.text_input("Private tracking code", value=st.session_state.get("track_secret",""), type="password", max_chars=100)
        track = st.form_submit_button("View complaint", type="primary")
    if track:
        st.session_state.track_ticket = ticket.strip().upper()
        st.session_state.track_secret = token
    if st.session_state.get("track_ticket") and st.session_state.get("track_secret"):
        show_tracking(store, st.session_state.track_ticket, st.session_state.track_secret)
        if st.button("Forget tracking details"):
            st.session_state.pop("track_ticket", None)
            st.session_state.pop("track_secret", None)
            st.rerun()

def render_inbox(store):
    st.title("Manager inbox")
    rows = store.inbox()
    if store.demo and not st.checkbox("Include read-only fictional history samples", value=False):
        rows = [row for row in rows if row["source"] != "Fictional seed"]
    render_metric_cards([
        (status, sum(r["status"] == status for r in rows))
        for status in ("Received", "Assigned", "In progress", "Resolved")
    ])
    status = st.selectbox("Complaint status", ["All","Received","Assigned","In progress","Resolved"])
    filtered = [r for r in rows if status == "All" or r["status"] == status]
    if not filtered:
        st.info("No complaints in this inbox.")
        return
    st.dataframe(pd.DataFrame([{"Complaint ID":r["id"],"Received":display_date(r["created"]),"Name":r["name"],
        "Locality":r["area"],"Issue":r["title"],"Priority":r["priority"],"Status":r["status"],"Source":r["source"]} for r in filtered]),
        hide_index=True,use_container_width=True)
    pick = st.selectbox("Open complaint", [r["id"] for r in filtered])
    case = next(r for r in filtered if r["id"] == pick)
    st.subheader("Complainant details")
    st.text(f"Name: {case['name']}\nMobile: {case['mobile']}\nFull address: {case['address']}\nLocality: {case['area']}")
    st.caption(f"Received: {display_date(case['created'])} · {case['source']}")
    st.subheader("Complaint and AI recommendation")
    st.text(case["description"])
    st.write(f"**Officer:** {case['department']} · **Priority:** {case['priority']} · **ETA:** {case['eta_days']:.1f} days")
    if case["needs_review"]:
        st.warning("AI flagged this case for manager review. Confirm the correct skilled department.")
    for step in json.loads(case["plan_json"]):
        st.write("• " + step)
    if case["source"] == "Fictional seed":
        st.caption("Read-only fictional history; not an actual citizen complaint.")
    elif case["status"] == "Received":
        st.info("Open Work assignment to assign a skilled worker for this complaint.")

def worker_summary(workers):
    return pd.DataFrame([{"Worker":w["name"],"Skill":w["skill"],"Assigned tasks":w["total"],
        "Completed":w["completed"],"Completion rate":percentage(w["completion_rate"]),
        "On-time rate":percentage(w["on_time_rate"]),"Rework requests":w["reworks"],"Customer rating":rating_text(w)} for w in workers])

def render_assignments(store):
    st.title("Work assignment")
    rows = [r for r in store.inbox() if r["status"] == "Received" and r["source"] != "Fictional seed"]
    workers = store.workers()
    st.subheader("Assign a skilled worker")
    if not rows:
        st.info("No new complaints awaiting assignment.")
    elif not workers:
        st.info("Add a skilled worker in Worker ratings first.")
    else:
        selected = st.selectbox("Unassigned complaint", [r["id"] for r in rows],
            format_func=lambda v: next(f"{r['id']} · {r['title']}" for r in rows if r["id"] == v))
        case = next(r for r in rows if r["id"] == selected)
        choices = [w for w in workers if w["skill"] == case["department"]] if not case["needs_review"] else workers
        st.caption(f"AI suggests {case['department']} · ETA {case['eta_days']:.1f} days")
        if case["needs_review"]:
            st.warning("Manual review required: confirm the worker's skill and choose the suitable department.")
        if not choices:
            st.info("No skilled worker in the recommended department; add one in Worker ratings.")
        else:
            with st.form("assign_task", clear_on_submit=True):
                worker = st.selectbox("Skilled worker", [w["id"] for w in choices],
                    format_func=lambda v: next(f"{w['name']} · {w['skill']} · {rating_text(w)}" for w in choices if w["id"] == v))
                hours = st.number_input("Target completion (hours)", min_value=1,max_value=720,value=max(1,min(720,round(case["eta_days"]*24))))
                confirmed = st.checkbox("I have reviewed the complaint and worker's skill")
                submit = st.form_submit_button("Assign task",type="primary")
            if submit:
                if not confirmed:
                    st.warning("Confirm the review before assigning.")
                else:
                    try:
                        store.assign(case["id"],worker,hours)
                        st.rerun()
                    except ValueError as exc:
                        st.warning(str(exc))
    st.subheader("Previous and current assignments")
    tasks = store.tasks()
    if not tasks:
        st.info("Task history will appear after assigning the first complaint.")
        return
    st.dataframe(pd.DataFrame([{"Task":t["id"],"Complaint":t["complaint_id"],"Issue":t["title"],"Worker":t["worker_name"],
        "Assigned":display_date(t["assigned"]),"Target":display_date(t["due"]),"Status":t["status"],
        "Completed":display_date(t["completed"]),"Customer rating":f"{t['stars']}/5" if t["stars"] else "—"} for t in tasks]),
        hide_index=True,use_container_width=True)
    pending = [t for t in tasks if t["status"] in ("Assigned","In progress")]
    if pending:
        tid = st.selectbox("Update work status", [t["id"] for t in pending])
        task = next(t for t in pending if t["id"] == tid)
        st.caption(f"{task['worker_name']} · {task['title']}")
        actions = ["Start","Cancel"] if task["status"] == "Assigned" else ["Complete","Request rework","Cancel"]
        with st.form("update_task-" + tid + "-" + task["status"], clear_on_submit=True):
            action = st.selectbox("Action", actions)
            if store.demo:
                st.caption("Sandbox uses fixed fictional verification notes.")
                note = "Demo task verification"
            else:
                note = st.text_area("Verification / reason note (manager only)",max_chars=500)
            confirm = st.checkbox("Confirm the selected action reflects the recorded work")
            submit = st.form_submit_button("Update task")
        if submit:
            if not confirm:
                st.warning("Confirm the work status before saving.")
            else:
                try:
                    store.advance(tid,action,note)
                    st.rerun()
                except ValueError as exc:
                    st.warning(str(exc))

def render_workers(store):
    st.title("Worker ratings and performance")
    st.caption("Ratings are from customers after completed assignments. Completion and on-time rates are calculated from recorded tasks; no artificial accuracy score or fabricated ratings.")
    if not store.demo:
        with st.expander("Register skilled worker"):
            with st.form("new_worker"):
                name = st.text_input("Worker display name",max_chars=100)
                skill = st.selectbox("Skill / department",DEPARTMENTS)
                profile = st.text_input("Customer-visible role or qualification",max_chars=200)
                submit = st.form_submit_button("Register worker")
            if submit:
                try:
                    store.add_worker(name,skill,profile)
                    st.rerun()
                except ValueError as exc:
                    st.warning(str(exc))
    workers = store.workers()
    if not workers:
        st.info("No registered workers yet.")
        return
    st.dataframe(worker_summary(workers),hide_index=True,use_container_width=True)
    pick = st.selectbox("Worker task history", [w["id"] for w in workers], format_func=lambda v: next(w["name"] for w in workers if w["id"] == v))
    w = next(w for w in workers if w["id"] == pick)
    render_metric_cards([
        ("Rating", rating_text(w)),
        ("Completed", w["completed"]),
        ("Completion rate", percentage(w["completion_rate"])),
        ("On-time completion", percentage(w["on_time_rate"])),
    ])
    history = [t for t in store.tasks() if t["worker_id"] == pick]
    if history:
        st.dataframe(pd.DataFrame([{"Task":t["id"],"Issue":t["title"],"Assigned":display_date(t["assigned"]),
            "Completed":display_date(t["completed"]),"Status":t["status"],"Rework":t["rework_count"],"Rating":t["stars"]} for t in history]),
            hide_index=True,use_container_width=True)
    else:
        st.info("No recorded task history for this worker yet.")
