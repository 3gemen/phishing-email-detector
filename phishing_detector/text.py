# the website does the same steps in TypeScript, if you change something here change it there too

import re

STYLE_OR_SCRIPT = re.compile(r"<(style|script)\b.*?</\1>", re.DOTALL)
URL = re.compile(r"(?:https?://|www\.)[^\s<>\"']+")
EMAIL = re.compile(r"[a-z0-9_.+-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)+")
HTML_TAG = re.compile(r"</?[a-z!][^>]*>")
NUMBER = re.compile(r"[0-9]+(?:[.,][0-9]+)*")
WORD = re.compile(r"[a-z]{2,}")
MAX_WORDS = 1000

ENTITIES = {"&nbsp;": " ", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'", "&amp;": "&"}


def clean_text(text: str) -> str:
    text = text.lower()
    text = STYLE_OR_SCRIPT.sub(" ", text)
    # keep the info that there is a link, but not which link
    text = URL.sub(" urltoken ", text)
    text = EMAIL.sub(" emailtoken ", text)
    text = HTML_TAG.sub(" ", text)
    for entity, character in ENTITIES.items():
        text = text.replace(entity, character)
    text = NUMBER.sub(" numtoken ", text)
    return " ".join(text.split())


def words_and_pairs(text: str) -> list[str]:
    # one email in the data has over 1 million words, so there is a limit
    words = WORD.findall(text)[:MAX_WORDS]
    pairs = [f"{first} {second}" for first, second in zip(words, words[1:])]
    return words + pairs
