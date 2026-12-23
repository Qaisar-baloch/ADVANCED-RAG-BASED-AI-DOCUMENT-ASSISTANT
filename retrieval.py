"""Rank the entire local corpus so exact hits survive semantic pruning."""
import re
from urllib.parse import urlsplit


def drive_link(url):
    parsed = urlsplit(url)
    return parsed.scheme == "https" and parsed.netloc == "drive.google.com" and (
        parsed.path.startswith(("/file/d/", "/drive/folders/", "/drive/u/")) or
        parsed.path in ("/open", "/uc"))


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "i", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "was", "what", "when", "where", "which", "who",
    "why", "with", "you", "your", "about", "does", "do", "can",
}


def important_words(text):
    """Return simple keywords from a question."""
    words = re.findall(r"\b\w{2,}\b", text.lower())
    return [word for word in words if word not in STOP_WORDS]


def keyword_score(question, chunk_text):
    """Score a chunk by the fraction of question keywords it contains."""
    keywords = set(important_words(question))

    if not keywords:
        return 0.0

    chunk_words = set(re.findall(r"\b\w{2,}\b", chunk_text.lower()))
    matches = keywords.intersection(chunk_words)

    return len(matches) / len(keywords)



def rank(question, chunks, semantic, limit):
    rows = []
    for i, chunk in enumerate(chunks):
        keyword = keyword_score(question, chunk["text"])
        vector = semantic.get(i, 0.0)
        if keyword == 0 and vector <= 0:
            continue
        score = 0.7 * vector + 0.3 * keyword if semantic else keyword
        rows.append(dict(chunk=chunk, semantic_score=vector,
                         keyword_score=keyword, hybrid_score=score))
    return sorted(rows, key=lambda row: -row["hybrid_score"])[:limit]
