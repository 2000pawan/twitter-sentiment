"""Text preprocessing for tweets.

Steps: lowercase -> strip URLs / @mentions / HTML entities -> keep hashtag words
-> remove special characters & digits -> tokenize -> remove stop words
(keeping negations such as "not"/"no", which carry sentiment).
"""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Negations flip sentiment ("not good"), so we must not treat them as stop words.
NEGATIONS = {"no", "not", "nor", "never", "none", "nothing", "cannot", "without"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATIONS

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HTML_RE = re.compile(r"&\w+;")
NON_ALPHA_RE = re.compile(r"[^a-z\s']")
CONTRACTION_RE = re.compile(r"n't\b")


def clean_text(text: str) -> str:
    """Lowercase and remove URLs, mentions, hashtags' '#', punctuation, digits."""
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = text.replace("#", " ")
    text = CONTRACTION_RE.sub(" not", text)  # "didn't" -> "did not"
    text = NON_ALPHA_RE.sub(" ", text)
    text = text.replace("'", "")
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Whitespace tokenization on already-cleaned text."""
    return text.split()


def preprocess(text: str) -> str:
    """Full pipeline: clean -> tokenize -> drop stop words / 1-char tokens -> rejoin."""
    tokens = [t for t in tokenize(clean_text(text)) if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)


if __name__ == "__main__":
    demo = "@united I didn't get my bag!!! 3 hours late :( https://t.co/abc #worstflight"
    print(preprocess(demo))
