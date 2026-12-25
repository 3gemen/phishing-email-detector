import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from phishing_detector.data import SOURCES, load_all, load_source  # noqa: E402

folder = ROOT / "data"

print(f"{'source':<16}{'emails':>8}{'normal':>8}{'suspicious':>12}")
total = 0
for name in SOURCES:
    df = load_source(folder, name)
    total += len(df)
    print(f"{name:<16}{len(df):>8}{(df.label == 0).sum():>8}{(df.label == 1).sum():>12}")

clean = load_all(folder)
print(f"\n{total} emails, {len(clean)} left after removing empty, repeated and conflicting ones")
print(clean.groupby("source")["label"].agg(emails="size", suspicious="sum").reindex(SOURCES))
