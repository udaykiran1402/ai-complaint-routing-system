import unittest
from datetime import datetime, timedelta, timezone
from src.triage.engine import SparseTriageEngine, group_dataset, routing_policy
from src.triage.casebook import create_case, transition, sla_state, operational_priority, metrics, related_case_details
from src.triage.resolution import recommend_resolution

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

    def test_issue_specific_solution(self):
        water = self.engine.predict("Water supply has been disrupted in our residential colony for three days.")
        road = self.engine.predict("There are large potholes on Gandhi Road and the asphalt is damaged.")
        garbage = self.engine.predict("Garbage has not been collected for three days in our residential colony.")
        power = self.engine.predict("The transformer is sparking near the market and there are exposed wires.")
        self.assertEqual(recommend_resolution(water)["title"], "Restore water supply")
        self.assertEqual(recommend_resolution(road)["title"], "Inspect and repair road damage")
        self.assertEqual(recommend_resolution(garbage)["title"], "Restore waste collection and cleanup")
        self.assertEqual(recommend_resolution(power)["title"], "Escalate an electrical safety hazard")
        unknown = self.engine.predict("My mobile phone cannot connect to the internet and the app keeps crashing.")
        self.assertEqual(recommend_resolution(unknown)["title"], "Manual triage required")
        for result in [water, road, garbage, power]:
            for reference in result["similar"]:
                self.assertGreaterEqual(reference["eta_days"], .5)
                self.assertEqual(reference["source"], "Synthetic reference")

    def test_previous_complaint_history(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        water = self.engine.predict("Water supply has been disrupted in our residential colony for three days.")
        road = self.engine.predict("There are large potholes on Gandhi Road and the asphalt is damaged.")
        past = create_case(water, at=start)
        if past["status"] == "Needs review":
            past = transition(past, "Approve assignment", at=start)
        past = transition(past, "Start work", at=start)
        past = transition(past, "Resolve", note="Verified water flow after pipe repair.", at=start + timedelta(hours=36))
        other = create_case(road, at=start)
        result = self.engine.predict("Water supply has been disrupted in our neighborhood for three days.")
        matches = self.engine.find_related(result["text"], [past, other])
        history = related_case_details(matches, [past, other])
        self.assertEqual(history[0]["case_id"], past["id"])
        self.assertEqual(history[0]["status"], "Resolved")
        self.assertEqual(history[0]["actual_days"], 1.5)
        self.assertEqual(history[0]["resolution_note"], "Verified water flow after pipe repair.")
        self.assertNotIn(other["id"], [r["case_id"] for r in history])
        self.assertIsNone(related_case_details([{"case_id": other["id"], "similarity": 1.0}], [other])[0]["actual_days"])
        self.assertEqual(related_case_details([], []), [])

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.engine.predict("hi")
        self.assertTrue(routing_policy([.4,.38,.22], .9)["needs_review"])
        self.assertFalse(routing_policy([.9,.06,.04], .9)["needs_review"])

if __name__ == "__main__":
    unittest.main()

