import gzip
import json
import math

import pandas as pd
import pytest

from phishing_detector.data import SOURCES
from phishing_detector.evaluate import held_out_split, leave_one_source_out, source_guess_accuracy
from phishing_detector.export import export_model
from phishing_detector.model import build_model
from phishing_detector.text import words_and_pairs

BAD = "please verify your account now or it will be suspended click urltoken number{}"
GOOD = "the meeting notes from monday are attached see you at lunch number{}"


@pytest.fixture
def emails():
    rows = []
    for source in SOURCES:
        only_bad = source in ("Nazario", "Nigerian_Fraud")
        for i in range(30):
            label = 1 if only_bad else i % 2
            letters = "".join(chr(97 + int(d)) for d in str(i)) + source.lower().replace("_", "").replace("08", "")
            rows.append((source, label, (BAD if label else GOOD).format(letters)))
    return pd.DataFrame(rows, columns=["source", "label", "text"])


def test_model_separates_obvious_emails(emails):
    model = build_model(min_emails=2).fit(emails["text"], emails["label"])
    suspicious, normal = model.predict_proba(["verify your account click urltoken", "meeting notes attached see you"])[:, 1]
    assert suspicious > 0.7
    assert normal < 0.3


def test_held_out_source_never_appears_in_training(emails):
    for source in SOURCES:
        train, test = held_out_split(emails, source)
        assert source not in set(train["source"])
        assert set(test["source"]) == {source}
        assert not set(train["text"]) & set(test["text"])


def test_sources_with_one_label_only_get_recall(emails):
    result = leave_one_source_out(emails, min_emails=2).set_index("source")
    assert list(result.index) == SOURCES
    assert math.isnan(result.loc["Nazario", "f1"])
    assert math.isnan(result.loc["Nazario", "false_alarm_rate"])
    assert result.loc["Nazario", "recall"] == 1.0
    assert result.loc["Enron", "f1"] == 1.0


def test_source_guess_accuracy_is_a_share(emails):
    assert 0 <= source_guess_accuracy(emails, min_emails=2) <= 1


def score_like_the_website(exported, text):
    # same calculation as the TypeScript version
    counts = {}
    for term in words_and_pairs(text):
        if term in exported["words"]:
            counts[term] = counts.get(term, 0) + 1
    values = {t: (1 + math.log(n)) * exported["words"][t][0] for t, n in counts.items()}
    length = math.sqrt(sum(v * v for v in values.values())) or 1
    total = exported["intercept"] + sum(v / length * exported["words"][t][1] for t, v in values.items())
    return 1 / (1 + math.exp(-total))


def test_exported_model_gives_the_same_score(emails, tmp_path):
    model = build_model(min_emails=2).fit(emails["text"], emails["label"])
    path = tmp_path / "model.json"
    export_model(model, path)
    exported = json.loads(path.read_text())
    for text in list(emails["text"][:20]) + ["", "zzz unknown", "verify verify verify meeting"]:
        expected = model.predict_proba([text])[0, 1]
        assert score_like_the_website(exported, text) == pytest.approx(expected, abs=0.001)
    assert len(gzip.compress(path.read_bytes())) < 1_000_000
