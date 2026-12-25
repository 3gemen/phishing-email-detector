import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from phishing_detector.data import load_all  # noqa: E402
from phishing_detector.export import export_model  # noqa: E402
from phishing_detector.model import build_model  # noqa: E402

df = load_all(ROOT / "data")
model = build_model().fit(df["text"], df["label"])

(ROOT / "results").mkdir(exist_ok=True)
export_model(model, ROOT / "results" / "phishing-model.json")

# 50 emails to check that the website gives the same scores (not in the repo, real emails)
sample = df.sample(50, random_state=0)
pairs = [{"text": t, "score": s} for t, s in zip(sample["text"], model.predict_proba(sample["text"])[:, 1])]
(ROOT / "data" / "parity.json").write_text(json.dumps(pairs))
print("Wrote results/phishing-model.json")
