"""Final frozen B-line grading; no author samples or catalogue answers required."""
import json
from functools import lru_cache
from pathlib import Path
import expert_agent

@lru_cache(maxsize=1)
def parameters():
    path=Path(expert_agent.__file__).parent/"models/hybrid_b/final_rating_20261201.json"
    return json.loads(path.read_text(encoding="utf-8"))
