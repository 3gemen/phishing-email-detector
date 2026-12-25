import json
from pathlib import Path


def export_model(model, path: Path) -> None:
    vectorizer, classifier = model[0], model[1]
    words = {
        word: [round(float(vectorizer.idf_[i]), 4), round(float(classifier.coef_[0][i]), 4)]
        for word, i in sorted(vectorizer.vocabulary_.items())
    }
    data = {"version": 1, "intercept": round(float(classifier.intercept_[0]), 6), "words": words}
    Path(path).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
