import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from phishing_detector.data import SOURCES
from phishing_detector.model import build_model


def scores(label: pd.Series, probability) -> dict:
    guess = probability >= 0.5
    suspicious, normal = guess[label == 1], guess[label == 0]
    both = len(suspicious) > 0 and len(normal) > 0
    return {
        "f1": f1_score(label, guess) if both else float("nan"),
        "recall": suspicious.mean() if len(suspicious) else float("nan"),
        "false_alarm_rate": normal.mean() if len(normal) else float("nan"),
    }


def random_split_scores(df: pd.DataFrame, min_emails: int = 20) -> dict:
    train, test = train_test_split(df, test_size=0.2, random_state=0, stratify=df["label"])
    model = build_model(min_emails).fit(train["text"], train["label"])
    return scores(test["label"], model.predict_proba(test["text"])[:, 1])


def held_out_split(df: pd.DataFrame, source: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return df[df["source"] != source], df[df["source"] == source]


def held_out_probabilities(df: pd.DataFrame, min_emails: int = 20) -> pd.Series:
    # every source is scored by a model trained on the other five
    result = pd.Series(index=df.index, dtype=float)
    for source in SOURCES:
        train, test = held_out_split(df, source)
        model = build_model(min_emails).fit(train["text"], train["label"])
        result[test.index] = model.predict_proba(test["text"])[:, 1]
    return result


def leave_one_source_out(df: pd.DataFrame, min_emails: int = 20, probability=None) -> pd.DataFrame:
    if probability is None:
        probability = held_out_probabilities(df, min_emails)
    rows = []
    for source in SOURCES:
        rows_here = df["source"] == source
        rows.append({"source": source, **scores(df.loc[rows_here, "label"], probability[rows_here])})
    return pd.DataFrame(rows)


def source_guess_accuracy(df: pd.DataFrame, min_emails: int = 20) -> float:
    # can the model tell which source a normal email is from? high = it can cheat
    normal = df[df["label"] == 0]
    train, test = train_test_split(normal, test_size=0.2, random_state=0, stratify=normal["source"])
    return build_model(min_emails).fit(train["text"], train["source"]).score(test["text"], test["source"])
