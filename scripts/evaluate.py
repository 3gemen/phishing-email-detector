import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from phishing_detector import evaluate  # noqa: E402
from phishing_detector.data import load_all  # noqa: E402

df = load_all(ROOT / "data")

easy = evaluate.random_split_scores(df)
print("Random split:", {k: round(v, 3) for k, v in easy.items()})

probability = evaluate.held_out_probabilities(df)
honest = evaluate.leave_one_source_out(df, probability=probability)
print("\nLeave one source out:")
print(honest.round(3).to_string(index=False))

guess = evaluate.source_guess_accuracy(df)
print(f"\nThe source of a normal email can be guessed {guess:.1%} of the time")

suspicious = df["label"] == 1
answers = {}
for name, rows in {"phishing (Nazario)": df["source"] == "Nazario", "normal emails": ~suspicious}.items():
    p = probability[rows]
    answers[name] = {
        "suspicious": (p >= 0.7).mean(), "not_sure": ((p > 0.3) & (p < 0.7)).mean(), "normal": (p <= 0.3).mean()
    }
    print(f"Answer on the website for {name}:", {k: round(v, 3) for k, v in answers[name].items()})

print("\nMost confident mistakes:")
wrong = df.assign(p=probability)
missed = wrong[suspicious & (df["source"] == "Nazario")].nsmallest(8, "p")
alarms = wrong[~suspicious].nlargest(8, "p")
for title, rows in (("MISSED PHISHING", missed), ("FALSE ALARM", alarms)):
    for row in rows.itertuples():
        print(f"\n[{title}] {row.source} {row.p:.2f}: {row.text[:350]}")

results = ROOT / "results"
results.mkdir(exist_ok=True)
by_source = {
    row.pop("source"): {k: None if v != v else round(v, 4) for k, v in row.items()}
    for row in honest.to_dict("records")
}
(results / "metrics.json").write_text(json.dumps({
    "emails": len(df),
    "random_split": {k: round(v, 4) for k, v in easy.items()},
    "unseen_source": by_source,
    "source_guess_accuracy": round(guess, 4),
    "website_answers": {n: {k: round(v, 4) for k, v in a.items()} for n, a in answers.items()},
}, indent=2) + "\n")
