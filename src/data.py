import html
import re
from collections import Counter
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parents[1] / "data"
SEP = " > "


def clean_text(s):
    """Fix scraping artefacts: HTML codes (even double-encoded), literal '\\r\\n', stray backslashes, extra spaces."""
    s = str(s)
    for _ in range(5):                      # '&amp;amp;amp;' needs several passes
        unescaped = html.unescape(s)
        if unescaped == s:
            break
        s = unescaped
    s = s.replace("\\r", " ").replace("\\n", " ").replace("\\", " ")
    return re.sub(r"\s+", " ", s).strip()


def load_training():
    df = pd.read_excel(DATA / "Training.xlsx")
    df["Post"] = df["Post"].map(clean_text)
    return df.drop_duplicates()


def load_process():
    """Keeps the original 'Post' (for the output file) and adds a cleaned 'text' column (for the model)."""
    df = pd.read_excel(DATA / "Process.xlsx")[["Post"]].drop_duplicates()
    df["text"] = df["Post"].map(clean_text)
    return df.reset_index(drop=True)

def build_taxonomy(df):
    return {l1: sorted(g["Level 2"].unique()) for l1, g in df.groupby("Level 1")}

def to_post_level(df):
    """One row per post, with its labels as a sorted list of 'L1 > L2' strings."""
    df = df.assign(label=df["Level 1"] + SEP + df["Level 2"])
    return (df.groupby("Post", sort=False)["label"]
              .agg(lambda s: sorted(set(s))).reset_index(name="labels"))

def split(posts, test_size=0.25, seed=42, min_count=3):
    """Split by post. Posts carrying very rare labels always stay in train."""
    counts = Counter(l for labs in posts.labels for l in labs)
    rare = posts.labels.apply(lambda labs: any(counts[l] < min_count for l in labs))
    tr, va = train_test_split(posts[~rare], test_size=test_size, random_state=seed)
    return (pd.concat([tr, posts[rare]]).reset_index(drop=True),
            va.reset_index(drop=True))