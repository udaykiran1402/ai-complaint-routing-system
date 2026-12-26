import tempfile
import unittest
from pathlib import Path
from src.triage.platform_store import Store, password_hash, verify_password

WATER = {
    "text":"Water supply has been disrupted for three days. An arbitrary private detail must not be stored.",
    "department":"Water Supply Officer","priority":"High","eta_days":2.0,
    "policy":{"needs_review":False,"reasons":[]}
}
ROAD = {"text":"Large potholes on the road", "department":"Road Maintenance Officer",
        "priority":"Medium","eta_days":3.0,"policy":{"needs_review":False,"reasons":[]}}

class PlatformTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        path = Path(self.temp.name)/"shared.sqlite3"
        self.a = Store(sqlite_path=path,seed=False)
        self.b = Store(sqlite_path=path,seed=False)
        self.a.seed_demo()

    def tearDown(self):
        self.temp.cleanup()

    def submit(self, store, persona, area="Demo Colony A", prediction=WATER):
        return store.submit(prediction,"Text",persona=persona,area=area,name="Actual private name",
                            mobile="9999999999",address="Private address")

    def test_cross_user_same_issue_and_area(self):
        first, code = self.submit(self.a, "Demo resident 1")
        second, code2 = self.submit(self.b, "Demo resident 2")
        same, _ = self.submit(self.b, "Demo resident 1")
        other_area, _ = self.submit(self.b, "Demo resident 3",area="Demo Colony B")
        other_issue, _ = self.submit(self.b, "Demo resident 3",prediction=ROAD)
        record = self.b.track(second,code2)
        ids = [r["id"] for r in record["matches"]]
        self.assertIn(first,ids)
        self.assertIn(same,ids)
        self.assertNotIn(second,ids)
        self.assertNotIn(other_area,ids)
        self.assertNotIn(other_issue,ids)
        self.assertNotIn(same,[r["id"] for r in self.a.track(first,code)["matches"]])
        self.assertNotIn("mobile",record["matches"][0])
        self.assertNotIn("name",record["matches"][0])
        self.assertNotIn("address",record["matches"][0])
        self.assertTrue(record["matches"][0]["created"])

    def test_contact_privacy_and_tracking(self):
        ticket, code = self.submit(self.a,"Demo resident 1")
        self.assertIsNone(self.b.track(ticket,"wrong"))
        self.assertIsNone(self.b.track(ticket, "x"*32))
        row=next(c for c in self.b.inbox() if c["id"]==ticket)
        self.assertEqual(row["name"],"Demo Resident A")
        self.assertEqual(row["mobile"],"0000000001")
        self.assertIn("Sample House",row["address"])
        self.assertNotIn("private detail",row["description"])
        self.assertNotIn("token_hash",row)
        self.assertEqual(self.b.track(ticket,code)["status"],"Received")

    def test_manager_assignment_progress_and_verified_rating(self):
        ticket, code = self.submit(self.a,"Demo resident 1")
        with self.assertRaises(ValueError):
            self.b.assign(ticket,"DEMO-W03",72)
        task=self.b.assign(ticket,"DEMO-W01",48)
        with self.assertRaises(ValueError):
            self.a.assign(ticket,"DEMO-W01",48)
        record=self.a.track(ticket,code)
        self.assertEqual(record["task"]["worker_name"],"Demo Technician 01")
        self.assertEqual(record["status"],"Assigned")
        self.assertIsNone(record["worker_stats"]["average"])
        with self.assertRaises(ValueError):
            self.a.rate(ticket,code,5)
        self.b.advance(task,"Start")
        self.b.advance(task,"Request rework","Not complete")
        self.b.advance(task,"Complete","Verified")
        self.assertEqual(self.a.track(ticket,code)["status"],"Resolved")
        self.a.rate(ticket,code,4)
        with self.assertRaises(ValueError):
            self.a.rate(ticket,code,5)
        worker=self.b.track(ticket,code)["worker_stats"]
        self.assertEqual(worker["average"],4)
        self.assertEqual(worker["ratings"],1)
        self.assertEqual(worker["completed"],1)
        self.assertEqual(worker["reworks"],1)
        self.assertEqual(worker["completion_rate"],1)
        self.assertEqual(worker["on_time_rate"],1)
        self.assertEqual(self.b.tasks()[0]["stars"],4)

    def test_cancel_reassignment(self):
        ticket, code = self.submit(self.a,"Demo resident 1")
        first = self.a.assign(ticket,"DEMO-W01",48)
        self.b.advance(first,"Cancel","Reassign")
        self.assertEqual(self.b.track(ticket,code)["status"],"Received")
        second = self.b.assign(ticket,"DEMO-W01",24)
        self.assertEqual(self.a.track(ticket,code)["task"]["id"],second)
        self.assertEqual(len([t for t in self.a.tasks() if t["complaint_id"]==ticket]),2)

    def test_manager_password(self):
        hashed=password_hash("a-long-test-passphrase")
        self.assertTrue(verify_password("a-long-test-passphrase",hashed))
        self.assertFalse(verify_password("different-test-password",hashed))
        self.assertFalse(verify_password("a-long-test-passphrase","bad"))

if __name__=="__main__":
    unittest.main()
