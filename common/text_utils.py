import re


def count_words(text: str) -> int:
    """Count word-like tokens in a Unicode text."""
    return len(re.findall(r"\b\w+\b", text, flags=re.UNICODE))


def truncate_to_words(text: str, max_words: int = 10500) -> str:
    """Truncate text approximately to max_words while preserving readable text."""
    words = re.findall(r"\S+", text)
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])