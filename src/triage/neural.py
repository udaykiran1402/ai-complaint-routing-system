"""Optional offline neural mode using original trained pipeline artifacts."""
from pathlib import Path
from time import perf_counter
import tempfile
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (OFFICER_ROUTER_PATH, PRIORITY_CLASSIFIER_PATH,
                        ETA_REGRESSOR_PATH, FAISS_INDEX_PATH, COMPLAINT_METADATA_PATH,
                        EMBEDDER_PATH)
from src.triage.engine import clean, DEPARTMENTS, PRIORITIES, routing_policy, DUPLICATE_SCORE

class NeuralTriageEngine:
    model_id = "original-minilm-faiss"
    mode = "Original neural pipeline (local)"
    similarity_kind = "MiniLM cosine"

    def __init__(self):
        paths = [OFFICER_ROUTER_PATH, PRIORITY_CLASSIFIER_PATH, ETA_REGRESSOR_PATH,
                 FAISS_INDEX_PATH, COMPLAINT_METADATA_PATH]
        if any(not p.is_file() for p in paths) or not any((EMBEDDER_PATH / n).is_file() for n in ("model.safetensors", "pytorch_model.bin")):
            raise RuntimeError("Original trained artifacts missing. Follow the full local setup instructions.")
        from src.inference.pipeline import ComplaintRoutingPipeline
        self.pipe = ComplaintRoutingPipeline()

    def transcribe(self, data, filename, input_type):
        if not data or len(data) > 20 * 1024 * 1024:
            raise ValueError("Use a nonempty recording under 20 MB.")
        suffix = Path(filename).suffix.lower()
        allowed = {"Audio": {".wav", ".mp3", ".m4a", ".ogg", ".flac"}, "Video": {".mp4", ".mov", ".webm"}}
        if suffix not in allowed.get(input_type, set()):
            raise ValueError("Unsupported recording type.")
        with tempfile.TemporaryDirectory() as folder:
            recording = Path(folder) / ("complaint" + suffix)
            recording.write_bytes(data)
            transcript = self.pipe.process_audio(str(recording)) if input_type == "Audio" else self.pipe.process_video(str(recording))
        return clean(transcript)

    def predict(self, text):
        start = perf_counter()
        text = clean(text)
        processed = self.pipe.process_text(text)
        if not processed:
            raise ValueError("No text remained after preprocessing.")
        emb = self.pipe.embedder.embed(processed)
        route_scores = self.pipe.officer_router.predict_proba(emb)[0]
        priority_scores = self.pipe.priority_classifier.predict_proba(emb)[0]
        ranked = sorted(zip(self.pipe.officer_router.model.classes_, route_scores), key=lambda x: -x[1])
        route = int(ranked[0][0])
        priority = int(self.pipe.priority_classifier.model.classes_[int(np.argmax(priority_scores))])
        eta = float(self.pipe.eta_predictor.predict(emb)[0])
        rows = self.pipe.similarity_search.search(emb, k=3)
        similar = [{"case_id": str(r.get("complaint_id", "")), "text": r.get("text", ""),
                    "department": DEPARTMENTS[int(r["officer_id"])], "similarity": float(r["similarity_score"]),
                    "eta_days": r.get("eta_days"), "status": r.get("status"), "source": "Reference corpus"}
                   for r in rows if "officer_id" in r]
        sim = max((r["similarity"] for r in similar), default=0.0)
        # These gates are conservative illustrative defaults, not fitted for the neural model.
        policy = routing_policy(route_scores, sim, min_score=0.65, min_margin=0.15, min_similarity=0.35)
        return {"text": text, "model": self.model_id, "department": DEPARTMENTS[route],
                "route_score": float(ranked[0][1]),
                "candidates": [{"department": DEPARTMENTS[int(i)], "score": float(p)} for i,p in ranked[:3]],
                "priority": PRIORITIES[priority], "priority_score": float(np.max(priority_scores)),
                "eta_days": round(max(0.5, eta), 1), "similar": similar,
                "similarity_kind": self.similarity_kind, "terms": [], "policy": policy,
                "latency_ms": round((perf_counter()-start)*1000,1)}

    def find_related(self, text, cases, *, min_similarity=0.45, limit=3):
        if not cases:
            return []
        matrix = self.pipe.embedder.embed([self.pipe.process_text(clean(text))]
                                         + [self.pipe.process_text(c["text"]) for c in cases])
        scores = cosine_similarity(matrix[:1], matrix[1:])[0]
        return [{"case_id": cases[i]["id"], "similarity": float(scores[i])}
                for i in np.argsort(-scores) if scores[i] >= min_similarity][:limit]

    def find_duplicates(self, text, cases):
        return self.find_related(text, cases, min_similarity=DUPLICATE_SCORE)
