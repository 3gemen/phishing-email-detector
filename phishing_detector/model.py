from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from phishing_detector.text import words_and_pairs

MAX_TERMS = 20_000


def build_model(min_emails: int = 20) -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(
            analyzer=words_and_pairs, min_df=min_emails, max_features=MAX_TERMS, sublinear_tf=True
        ),
        # weight > 0 suspicious, < 0 normal
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
