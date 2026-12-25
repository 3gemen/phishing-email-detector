from email.errors import HeaderParseError
from email.header import decode_header
from pathlib import Path

import pandas as pd

from phishing_detector.text import clean_text

# not using Nazario_5 and Nigerian_5, they contain emails from the other files
SOURCES = ["CEAS_08", "Enron", "SpamAssasin", "Ling", "Nigerian_Fraud", "Nazario"]


def decode_subject(subject: str) -> str:
    # some subjects look like =?utf-8?B?SGVsbG8=?=
    if "=?" not in subject:
        return subject
    try:
        parts = decode_header(subject)
        return "".join(
            part.decode(charset or "ascii", errors="replace") if isinstance(part, bytes) else part
            for part, charset in parts
        )
    except (HeaderParseError, LookupError, ValueError):
        return subject


def load_source(folder: Path, name: str) -> pd.DataFrame:
    path = Path(folder) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing. See data/README.md for the download link.")

    raw = pd.read_csv(path, usecols=["subject", "body", "label"])
    labels = pd.to_numeric(raw["label"], errors="coerce")
    if not labels.isin([0, 1]).all():
        raise ValueError(f"{name}: every label must be 0 (normal) or 1 (suspicious)")

    subject = raw["subject"].fillna("").astype(str).map(decode_subject)
    text = subject + " " + raw["body"].fillna("").astype(str)
    return pd.DataFrame({"source": name, "label": labels.astype(int), "text": text.map(clean_text)})


def load_all(folder: Path) -> pd.DataFrame:
    df = pd.concat([load_source(folder, name) for name in SOURCES], ignore_index=True)
    df = df[df["text"] != ""]
    # same email with both labels
    df = df[df.groupby("text")["label"].transform("nunique") == 1]
    return df.drop_duplicates("text").reset_index(drop=True)
