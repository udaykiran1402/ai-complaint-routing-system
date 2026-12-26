"""Print reproducible grouped synthetic-data evaluation as JSON."""
import json
from src.triage.engine import SparseTriageEngine

if __name__ == "__main__":
    print(json.dumps(SparseTriageEngine().metrics, indent=2))
