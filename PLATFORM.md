# Shared grievance operations

## Public portfolio sandbox

The hosted public demo is a **fictional shared workspace**. The new complaint page continues to run text classification, written-image OCR, speech recognition, ETA regression and issue-specific recommended actions. After analysis select a fictional resident and broad demo locality to submit a case to a shared SQLite database. No arbitrary names, contact details, exact addresses, free-text complaint descriptions or raw media are persisted in this public shared workspace. The sandbox manager is deliberately open for portfolio testing; worker identities and resident details are fictional. Seeded history is explicitly labeled and read-only. Worker ratings start empty and come from completed demo tasks, not invented data. Demo submissions are separate from seeded history.

1. Submit a complaint and save the case ID and private tracking code. Other reports show only the issue label, broad locality, date/time and status; the matching policy is the same AI issue classification and locality, from a different contact. Same classification does not prove a shared cause.
2. Manager inbox: review the request, identity/contact/address and the AI recommendation.
3. Work assignment: choose a compatible worker, set a target, and confirm assignment.
4. Work status: record start, rework, cancellation or verified completion.
5. Track complaint: enter the case ID and tracking code to see status, assigned worker profile, rating and worker performance. Submit one 1–5 rating after the completed case.
6. Worker ratings: review assignment history, completion rate (completed / all assignments), on-time rate (on-time completions / completed), rework counts and mean of submitted ratings. No rating is shown until at least one customer submits feedback.

SQLite is shared across browser sessions on a single live host, not a durable multi-instance cloud database. Streamlit's public demo filesystem may be reset by hosting restarts/redeployments. Do not use it for personal information or actual service delivery.

## Private deployment configuration

The private mode accepts real complainant name, mobile number, full address, locality and complaint description, but it is intentionally **disabled by default**. It requires an authorized TLS PostgreSQL database and a private manager password hash, set using hosting secrets or environment variables. A production deployment must have appropriate access controls, privacy/retention policies, backups, monitoring and rate limiting. Treat this implementation as a prototype, not a security-audited official municipal service.

Install the lightweight demo requirements (including psycopg). Generate a manager password hash on your own computer, with hidden password input:

```bash
python -c "from getpass import getpass; from src.triage.platform_store import password_hash; print(password_hash(getpass('Manager password: ')))"
```

Use your hosting provider's **private** secrets configuration, never commit these values to Git or post them in chat:

```toml
COMPLAINT_PLATFORM_MODE = "private"
COMPLAINT_DATABASE_URL = "postgresql://USER:PASSWORD@HOST:5432/DATABASE"
COMPLAINT_MANAGER_PASSWORD_HASH = "PASTE_YOUR_GENERATED_HASH"
```

Use a dedicated database with authorized schema-creation privileges; the app initializes its tables. The connection requires TLS. The manager password must be at least twelve characters; use a unique strong password. A valid manager session expires after thirty minutes. Customer tracking codes are randomly generated, stored as hashes and never visible in the manager inbox. Customers can only see their own complaint and anonymized same-issue/locality reports. Real worker profiles are entered by an authorized manager; only the assigned worker's name, role, ratings and performance are shown to the customer. No worker phone number is exposed. Do not reuse the sandbox database in private mode.

The current test suite uses independent SQLite store connections to exercise multi-user behavior; the PostgreSQL configuration requires integration testing against your actual database before accepting real users. No real incident notification or dispatch is sent.

Run tests with `python -m unittest discover -s tests -v`.


## Separate private hosting entry point

Keep the existing public Streamlit app on the `streamlit-demo` branch with
`dashboard.py`. Create a separate app from the `private-deployment` branch
with main file `private_dashboard.py`. This entry point forces private mode
and refuses to accept personal information if database or manager configuration
is missing. Do not replace the public portfolio app's secrets.

### PostgreSQL integration test

Use a separate **disposable test database**, not the live grievance database.
The test creates synthetic residents, workers, assignments and ratings; it
does not delete existing records. Configure `COMPLAINT_TEST_DATABASE_URL`
as a private environment variable and run:

```bash
python -m unittest discover -s tests -p test_postgres_platform.py -v
```

The test checks TLS, independent connections, cross-user complaint matching,
contact-data filtering, tracking authorization, assignment, task transitions,
rating integrity and persistence on reconnect. Without the test URL it skips.
Delete the disposable database after verification. The real database and
hosted manager login must still be verified independently before real use.
