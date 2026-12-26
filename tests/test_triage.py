import unittest
from datetime import datetime, timedelta, timezone
from src.triage.engine import SparseTriageEngine, group_dataset, routing_policy
from src.triage.casebook import create_case, transition, sla_state, operational_priority, metrics

class TriageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = SparseTriageEngine()

    def test_group_split(self):
        splits = group_dataset()
        groups = [{r["group"] for r in splits[k]} for k in ("train", "validation", "test")]
        for i in range(3):
            for j in range(i):
                self.assertFalse(groups[i] & groups[j])
        for i in range(3):
            self.assertEqual(len({r["officer_id"] for r in list(splits.values())[i]}), 8)

    def test_real_model_routing(self):
        for text, label in [
            ("Water supply has been disrupted in our residential colony for three days.", "Water Supply Officer"),
            ("There are large potholes on Gandhi Road and the asphalt is damaged.", "Road Maintenance Officer"),
            ("Garbage has not been collected for three days in our residential colony.", "Sanitation Officer"),
            ("The transformer is sparking near the market and there are exposed wires.", "Electricity Officer"),
        ]:
            with self.subTest(text=text):
                result = self.engine.predict(text)
                self.assertEqual(result["department"], label)
                self.assertEqual(len(result["candidates"]), 3)
                self.assertGreaterEqual(result["eta_days"], .5)
                self.assertTrue(result["similar"])

    def test_unknown_review(self):
        result = self.engine.predict("My mobile phone cannot connect to the internet and the app keeps crashing.")
        self.assertTrue(result["policy"]["needs_review"])
        self.assertEqual(create_case(result)["status"], "Needs review")

    def test_urgency_policy(self):
        result = self.engine.predict("The transformer is sparking near the market and there are exposed wires.")
        self.assertEqual(operational_priority(result)[0], "High")
        self.assertEqual(create_case(result)["status"], "Needs review")

    def test_duplicate_detection(self):
        result = self.engine.predict("Water supply has been disrupted in our residential colony for three days.")
        case = create_case(result)
        dup = self.engine.find_duplicates(result["text"], [case])
        self.assertEqual(dup[0]["case_id"], case["id"])
        self.assertAlmostEqual(dup[0]["similarity"], 1)
        self.assertEqual(create_case(result, dup)["status"], "Needs review")

    def test_workflow_and_sla(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        result = self.engine.predict("The transformer is sparking near the market and there are exposed wires.")
        case = create_case(result, at=start)
        self.assertEqual(sla_state(case, start + timedelta(hours=25)), "Overdue — escalate")
        with self.assertRaises(ValueError):
            transition(case, "Resolve")
        case = transition(case, "Approve assignment", at=start)
        case = transition(case, "Start work", at=start)
        with self.assertRaises(ValueError):
            transition(case, "Resolve", at=start)
        case = transition(case, "Resolve", note="Crew inspected and resolved synthetic issue.", at=start+timedelta(hours=2))
        self.assertEqual(sla_state(case, start+timedelta(hours=25)), "Resolved on time")
        self.assertEqual(len(case["events"]), 4)
        self.assertEqual(metrics([case])["resolved"], 1)

    def test_reassignment_requires_note(self):
        result = self.engine.predict("Water supply has been disrupted in our residential colony for three days.")
        case = create_case(result)
        with self.assertRaises(ValueError):
            transition(case, "Assign different department", department="Sanitation Officer")

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.engine.predict("hi")
        self.assertTrue(routing_policy([.4,.38,.22], .9)["needs_review"])
        self.assertFalse(routing_policy([.9,.06,.04], .9)["needs_review"])

if __name__ == "__main__":
    unittest.main()
