"""Reproducible CPU triage baseline; no external inference service."""
from random import Random
import re
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity

from scripts.generate_data import COMPLAINT_TEMPLATES, generate_complaint
from src.config import OFFICERS

DEPARTMENTS = [o["name"] for o in OFFICERS]
PRIORITIES = ["Low", "Medium", "High"]
MAX_TEXT = 3000
MODEL_ID = "sparse-triage-v1"
# Demonstration thresholds, not calibrated production policy.
MIN_SCORE = 0.45
MIN_MARGIN = 0.10
MIN_SIMILARITY = 0.20
DUPLICATE_SCORE = 0.80

# Additional authored synthetic patterns to diversify the original generator.
# These are not actual citizen records.
EXTRA_TEMPLATES = {
    0: [
        "The drinking water pipeline is leaking near {location}",
        "Tap water is muddy and smells bad in {location}",
        "Municipal water connection has stopped in {location}",
        "The water tank is overflowing on {location}",
        "Water meter is damaged at {location}",
        "The neighborhood is receiving irregular water delivery for {duration}",
        "Low tap water pressure makes filling buckets difficult at {location}",
        "Drinking water has been contaminated near {location}",
        "Water valve needs maintenance on {location}",
        "A burst pipe is wasting drinking water in {location}",
        "Households have no running water in {location} for {duration}",
        "The public water pump is not working at {location}",
    ],
    1: [
        "A power cable has fallen near {location} - emergency",
        "Electricity keeps switching off at {location} for {duration}",
        "The electrical transformer is making a sparking sound near {location}",
        "Streetlight bulbs have stopped working at {location}",
        "Residents report fluctuating voltage in {location}",
        "The electricity supply is interrupted in {location}",
        "Electric meter is faulty and needs repair at {location}",
        "Exposed electric wires on a pole at {location} are dangerous",
        "Frequent power cuts are disrupting businesses at {location}",
        "The neighborhood has been without electricity for {duration}",
        "An electrical junction box is damaged near {location}",
        "Request for electricity line maintenance in {location}",
    ],
    2: [
        "The road has a deep pothole near {location}",
        "Drivers face damaged asphalt on {location}",
        "The sidewalk is cracked and uneven along {location}",
        "Road repair is required for the broken surface at {location}",
        "The street intersection has dangerous potholes causing accidents",
        "A damaged pedestrian crossing needs maintenance near {location}",
        "Street pavement is crumbling and unsafe at {location}",
        "The road is flooded and traffic cannot pass near {location}",
        "A speed breaker is damaged at {location}",
        "The lane is full of holes in {location}",
        "Resurface the worn road near {location}",
        "Road markings have faded and need repainting at {location}",
    ],
    3: [
        "Waste disposal bins are overflowing at {location}",
        "The garbage truck has not picked up household rubbish for {duration}",
        "Sewage drain is blocked and leaking into the street at {location}",
        "Residents complain about foul smelling rubbish near {location}",
        "Street cleaning has been neglected in {location}",
        "Uncollected solid waste is piling up near {location}",
        "Public dustbins need cleaning and replacement at {location}",
        "The sewer line is blocked at {location}",
        "An open drainage channel is causing a health hazard at {location}",
        "Litter is accumulating in the lane at {location}",
        "Illegal dumping of garbage near {location}",
        "Sanitation workers have missed waste collection for {duration}",
    ],
    4: [
        "A building extension has no construction permit at {location}",
        "Cracks in a dangerous structure at {location} need urgent inspection",
        "The owner has added unauthorized floors near {location}",
        "Request a building code inspection for illegal construction at {location}",
        "A wall of the building looks unstable and unsafe at {location}",
        "Construction activity is violating approved building plans",
        "The property has an unapproved structural modification at {location}",
        "A building is being constructed without permission near {location}",
        "The residential structure is damaged and may need inspection",
        "A contractor is ignoring construction safety permits at {location}",
        "Please inspect unauthorized building work near {location}",
        "Building renovation seems to violate the municipal permit",
    ],
    5: [
        "A loud speaker plays music late every night at {location}",
        "Residents cannot sleep because of excessive noise near {location}",
        "Construction equipment makes loud noise at midnight in {location}",
        "The factory creates continuous noise pollution in {location}",
        "Amplified music from a venue disturbs the neighborhood",
        "Repeated vehicle honking is causing noise disturbance at {location}",
        "The event loudspeakers exceed acceptable sound levels at {location}",
        "Nighttime noise from machinery continues for {duration}",
        "A noisy generator is disturbing residents near {location}",
        "Request investigation of loud music from a nearby party",
        "The noise level from commercial speakers is too high at {location}",
        "Continuous loud construction sound is disturbing families",
    ],
    6: [
        "Mosquitoes are breeding in stagnant water near {location}",
        "A food stall is serving contaminated food in {location}",
        "Residents report symptoms of a disease outbreak in {location}",
        "The clinic surroundings are unhygienic at {location}",
        "A public health inspection is needed for unsafe food handling",
        "There is a suspected food poisoning incident near {location}",
        "Mosquito infestation has worsened in {location} for {duration}",
        "Unhygienic food preparation practices pose a health hazard",
        "A medical clinic has unsanitary conditions at {location}",
        "Public toilet hygiene needs urgent attention at {location}",
        "Several residents report illness after eating food near {location}",
        "Please investigate disease prevention and pest control near {location}",
    ],
    7: [
        "The children playground has a broken swing at {location}",
        "Grass and shrubs in the public garden need trimming at {location}",
        "Broken park benches require maintenance in {location}",
        "The recreation ground is neglected and needs cleaning at {location}",
        "Trees in the municipal park need pruning near {location}",
        "The walking path inside the garden is damaged at {location}",
        "The playground slide is unsafe and needs urgent repair",
        "Garden irrigation equipment is not working at {location}",
        "Public park fencing is broken near {location}",
        "The recreational park needs new waste bins and maintenance",
        "Vandalized equipment in the community playground at {location}",
        "The park's jogging track and benches need repair at {location}",
    ],
}

def clean(text):
    text = " ".join(str(text).split())
    if not 12 <= len(text) <= MAX_TEXT or len(text.split()) < 2:
        raise ValueError("Enter a complaint of 12–3,000 characters with at least two words.")
    return text

def group_dataset(seed=42, variants=24):
    """Split by complete template before generating any examples.

    Each category contributes two held-out validation and test templates, so
    formatting variants of the same template never occur across splits.
    """
    rng = Random(seed)
    splits = {k: [] for k in ("train", "validation", "test")}
    for officer, originals in COMPLAINT_TEMPLATES.items():
        templates = originals + EXTRA_TEMPLATES[officer]
        ids = list(range(len(templates)))
        rng.shuffle(ids)
        for pos, tid in enumerate(ids):
            split = "test" if pos < 2 else "validation" if pos < 4 else "train"
            for _ in range(variants):
                row = generate_complaint(officer, template=templates[tid], rng=rng)
                row["group"] = f"{officer}:{tid}"
                row["case_id"] = f"SYN-{officer}-{tid}-{len(splits[split])+1:04}"
                splits[split].append(row)
    return splits

def routing_policy(scores, similarity, *, min_score=MIN_SCORE, min_margin=MIN_MARGIN, min_similarity=MIN_SIMILARITY):
    scores = np.sort(np.asarray(scores, dtype=float))[::-1]
    top = float(scores[0])
    margin = top - float(scores[1]) if len(scores) > 1 else top
    reasons = []
    if top < min_score:
        reasons.append("Low top routing score")
    if margin < min_margin:
        reasons.append("Competing departments have similar scores")
    if similarity < min_similarity:
        reasons.append("Weak match to the synthetic reference corpus")
    return {"needs_review": bool(reasons), "reasons": reasons, "margin": float(margin)}

class SparseTriageEngine:
    """Word + character TF-IDF, linear classifiers, regression and cosine retrieval."""
    model_id = MODEL_ID
    mode = "Lightweight text ML"
    similarity_kind = "TF-IDF cosine"

    def __init__(self):
        self.splits = group_dataset()
        self.train = self.splits["train"]
        self.vectorizer = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=10000)),
        ], transformer_weights={"word": 1.0, "char": 0.7})
        self.x_train = normalize(self.vectorizer.fit_transform([r["text"] for r in self.train]))
        self.router = LogisticRegression(max_iter=500, class_weight="balanced", C=9, random_state=42)
        self.priority = LogisticRegression(max_iter=500, class_weight="balanced", C=5, random_state=42)
        self.eta = Ridge(alpha=0.5, solver="lsqr")
        self.router.fit(self.x_train, [r["officer_id"] for r in self.train])
        self.priority.fit(self.x_train, [r["priority"] for r in self.train])
        self.eta.fit(self.x_train, [r["eta_days"] for r in self.train])
        self.thresholds = self.select_thresholds()
        self.metrics = self.evaluate()

    def transform(self, texts):
        return normalize(self.vectorizer.transform(texts))

    def select_thresholds(self):
        # Choose a routing gate using only held-out validation templates.
        # Objective: greatest validation coverage at >=95% selective accuracy;
        # otherwise maximize selective accuracy among gates with >=20% coverage.
        rows = self.splits["validation"]
        x = self.transform([r["text"] for r in rows])
        y = np.array([r["officer_id"] for r in rows])
        prob = self.router.predict_proba(x)
        pred = self.router.predict(x)
        top = prob.max(axis=1)
        margin = np.sort(prob, axis=1)[:, -1] - np.sort(prob, axis=1)[:, -2]
        sim = cosine_similarity(x, self.x_train).max(axis=1)
        options = []
        for score in (0.45, 0.55, 0.65, 0.75, 0.85):
            for gap in (0.10, 0.20, 0.30):
                for similarity in (0.20, 0.30, 0.40):
                    keep = (top >= score) & (margin >= gap) & (sim >= similarity)
                    coverage = float(keep.mean())
                    if coverage < 0.20:
                        continue
                    accuracy = float((pred[keep] == y[keep]).mean())
                    options.append((accuracy, coverage, score, gap, similarity))
        passing = [x for x in options if x[0] >= 0.95]
        if passing:
            selected = max(passing, key=lambda x: (x[1], x[0]))
        elif options:
            selected = max(options, key=lambda x: (x[0], x[1]))
        else:
            return {"min_score": MIN_SCORE, "min_margin": MIN_MARGIN, "min_similarity": MIN_SIMILARITY}
        return dict(zip(("min_score", "min_margin", "min_similarity"), selected[2:]))

    def evaluate(self):
        metrics = {}
        for name in ("validation", "test"):
            rows = self.splits[name]
            x = self.transform([r["text"] for r in rows])
            y = np.array([r["officer_id"] for r in rows])
            yp = np.array([r["priority"] for r in rows])
            eta = np.array([r["eta_days"] for r in rows])
            predicted = self.router.predict(x)
            probabilities = self.router.predict_proba(x)
            sims = cosine_similarity(x, self.x_train).max(axis=1)
            accepted = np.array([not routing_policy(p, s, **self.thresholds)["needs_review"] for p,s in zip(probabilities,sims)])
            metrics[name] = {
                "samples": len(rows),
                "templates": len({r["group"] for r in rows}),
                "route_accuracy": float(accuracy_score(y, predicted)),
                "route_macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
                "priority_macro_f1": float(f1_score(yp, self.priority.predict(x), average="macro", zero_division=0)),
                "eta_mae_days": float(mean_absolute_error(eta, np.maximum(0.5, self.eta.predict(x)))),
                "auto_route_coverage": float(accepted.mean()),
                "accepted_accuracy": float(accuracy_score(y[accepted], predicted[accepted])) if accepted.any() else None,
                "confusion_matrix": confusion_matrix(y, predicted, labels=list(range(len(DEPARTMENTS)))).tolist(),
            }
        metrics["gate_thresholds"] = self.thresholds
        metrics["training_samples"] = len(self.train)
        metrics["training_templates"] = len({r["group"] for r in self.train})
        return metrics

    def predict(self, text):
        started = perf_counter()
        text = clean(text)
        x = self.transform([text])
        rp = self.router.predict_proba(x)[0]
        pp = self.priority.predict_proba(x)[0]
        candidates = sorted(zip(self.router.classes_, rp), key=lambda z: -z[1])
        route = int(candidates[0][0])
        priority = int(self.priority.classes_[int(np.argmax(pp))])
        similarities = cosine_similarity(x, self.x_train)[0]
        order = np.argsort(-similarities, kind="stable")
        seen = set()
        matches = []
        for i in order:
            item = self.train[int(i)]
            if item["group"] in seen:
                continue
            seen.add(item["group"])
            matches.append({"case_id": item["case_id"], "text": item["text"],
                            "department": DEPARTMENTS[item["officer_id"]], "similarity": float(similarities[i]),
                            "eta_days": float(item["eta_days"]), "status": item.get("status"), "source": "Synthetic reference"})
            if len(matches) == 3:
                break
        # Local linear contributions, not LLM-generated explanations.
        names = self.vectorizer.get_feature_names_out()
        coef = self.router.coef_[list(self.router.classes_).index(route)]
        row = x.tocsr()
        contributions = [(str(names[j]).split("__", 1)[1], float(v * coef[j]))
                         for j,v in zip(row.indices, row.data)
                         if str(names[j]).startswith("word__") and v * coef[j] > 0]
        contributions.sort(key=lambda z: -z[1])
        return {
            "text": text, "model": self.model_id, "department": DEPARTMENTS[route],
            "route_score": float(candidates[0][1]),
            "candidates": [{"department": DEPARTMENTS[int(i)], "score": float(p)} for i,p in candidates[:3]],
            "priority": PRIORITIES[priority], "priority_score": float(np.max(pp)),
            "eta_days": round(float(np.clip(self.eta.predict(x)[0], 0.5, 15)), 1),
            "similar": matches, "similarity_kind": self.similarity_kind,
            "terms": [t for t,_ in contributions[:6]],
            "policy": routing_policy(rp, float(similarities.max()), **self.thresholds),
            "latency_ms": round((perf_counter() - started) * 1000, 1),
        }

    def find_related(self, text, cases, *, min_similarity=0.30, limit=3):
        if not cases:
            return []
        q = self.transform([clean(text)])
        matrix = self.transform([c["text"] for c in cases])
        scores = cosine_similarity(q, matrix)[0]
        return [{"case_id": cases[i]["id"], "similarity": float(scores[i])}
                for i in np.argsort(-scores) if scores[i] >= min_similarity][:limit]


    def find_duplicates(self, text, cases):
        return self.find_related(text, cases, min_similarity=DUPLICATE_SCORE)
