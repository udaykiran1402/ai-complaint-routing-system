"""Opt-in real PostgreSQL integration test. Use ONLY an empty disposable TLS database."""
import os
import unittest
from uuid import uuid4

from src.triage.platform_store import Store

DSN = os.getenv("COMPLAINT_TEST_DATABASE_URL")
WATER = {
    "text": "Water supply has been disrupted for three days.",
    "department": "Water Supply Officer",
    "priority": "High",
    "eta_days": 2.0,
    "policy": {"needs_review": False, "reasons": []},
}

@unittest.skipUnless(DSN, "Set COMPLAINT_TEST_DATABASE_URL to a disposable TLS PostgreSQL database")
class PostgreSQLIntegrationTests(unittest.TestCase):
    def test_persistent_private_complaint_lifecycle(self):
        # Unique locality per run; only synthetic test records. No production data is deleted.
        area = "Fictional Test Colony " + uuid4().hex
        a = Store(demo=False, database_url=DSN)
        b = Store(demo=False, database_url=DSN)
        with a.connection() as db:
            self.assertTrue(db.execute(
                "SELECT ssl FROM pg_stat_ssl WHERE pid=pg_backend_pid()"
            ).fetchone()["ssl"])
        first, first_key = a.submit(
            WATER, "Text", name="Fictional Test Resident A",
            mobile="0000000001", address="Fictional Test House A", area=area,
        )
        second, second_key = b.submit(
            WATER, "Audio", name="Fictional Test Resident B",
            mobile="0000000002", address="Fictional Test House B", area=area,
        )
        case = b.track(second, second_key)
        self.assertIn(first, [m["id"] for m in case["matches"]])
        self.assertIn(second, [m["id"] for m in a.track(first, first_key)["matches"]])
        for match in case["matches"]:
            self.assertEqual(set(match), {"id","created","area","title","status","source"})
        self.assertIsNone(a.track(second, first_key))
        self.assertIsNone(a.track(second, "x" * 32))
        row = next(c for c in b.inbox() if c["id"] == first)
        self.assertEqual(row["name"], "Fictional Test Resident A")
        self.assertEqual(row["mobile"], "+910000000001")
        self.assertEqual(row["address"], "Fictional Test House A")
        self.assertNotIn("token_hash", row)
        worker = b.add_worker("Fictional Test Technician", "Water Supply Officer", "Test role")
        task = b.assign(first, worker, 48)
        self.assertEqual(a.track(first, first_key)["task"]["worker_name"], "Fictional Test Technician")
        self.assertEqual(a.track(first, first_key)["status"], "Assigned")
        with self.assertRaises(ValueError):
            a.assign(first, worker, 48)
        b.advance(task, "Start")
        b.advance(task, "Request rework", "Synthetic test rework")
        b.advance(task, "Complete", "Synthetic test verification")
        a.rate(first, first_key, 4)
        with self.assertRaises(ValueError):
            a.rate(first, first_key, 5)
        # A completely new store connection observes the committed state.
        reopened = Store(demo=False, database_url=DSN)
        final = reopened.track(first, first_key)
        self.assertEqual(final["status"], "Resolved")
        self.assertEqual(final["worker_stats"]["average"], 4)
        self.assertEqual(final["worker_stats"]["completed"], 1)
        self.assertEqual(final["worker_stats"]["reworks"], 1)
        self.assertEqual(final["worker_stats"]["on_time_rate"], 1)
        self.assertNotIn("note", final["task"])
        self.assertEqual(final["task"]["rating"]["stars"], 4)

if __name__ == "__main__":
    unittest.main()
