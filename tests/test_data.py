import pandas as pd
import pytest

from phishing_detector.data import SOURCES, load_all


def write_sources(folder, **rows):
    for name in SOURCES:
        data = rows.get(name) or [(f"hello {name}", "see you at lunch", 0)]
        pd.DataFrame(data, columns=["subject", "body", "label"]).to_csv(folder / f"{name}.csv", index=False)


def test_loads_every_source_with_the_same_columns(tmp_path):
    write_sources(tmp_path)
    df = load_all(tmp_path)
    assert list(df.columns) == ["source", "label", "text"]
    assert set(df["source"]) == set(SOURCES)


def test_joins_subject_and_body(tmp_path):
    write_sources(tmp_path, Ling=[("Big News", "Read this", 0)])
    df = load_all(tmp_path)
    assert df.loc[df["source"] == "Ling", "text"].item() == "big news read this"


def test_missing_subject_is_fine_but_empty_email_is_dropped(tmp_path):
    write_sources(tmp_path, Ling=[(None, "only a body", 1), (None, None, 1)])
    df = load_all(tmp_path)
    assert df.loc[df["source"] == "Ling", "text"].tolist() == ["only a body"]


def test_same_email_is_kept_only_once_across_sources(tmp_path):
    same = ("Win", "claim your prize", 1)
    write_sources(tmp_path, Ling=[same, same], Enron=[same])
    assert (load_all(tmp_path)["text"] == "win claim your prize").sum() == 1


def test_email_with_conflicting_labels_is_dropped(tmp_path):
    write_sources(tmp_path, Ling=[("Win", "claim", 1)], Enron=[("Win", "claim", 0)])
    assert "win claim" not in load_all(tmp_path)["text"].tolist()


def test_unknown_label_is_an_error(tmp_path):
    write_sources(tmp_path, Ling=[("a", "b", 5)])
    with pytest.raises(ValueError, match="Ling"):
        load_all(tmp_path)


def test_missing_file_is_named(tmp_path):
    write_sources(tmp_path)
    (tmp_path / "Nazario.csv").unlink()
    with pytest.raises(FileNotFoundError, match="Nazario.csv"):
        load_all(tmp_path)


def test_encoded_subject_is_decoded(tmp_path):
    write_sources(tmp_path, Ling=[("=?utf-8?B?SGVsbG8=?=", "friend", 0)])
    df = load_all(tmp_path)
    assert df.loc[df["source"] == "Ling", "text"].item() == "hello friend"
