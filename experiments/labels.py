"""Parse BDD class names from plain text and tagged model answers."""

import re

CLASSES = ("car", "pedestrian", "bicycle", "motorcycle", "bus", "truck")


def category(text):
    import string

    a = text.lower().strip(string.whitespace + string.punctuation).split()
    return a[0] if a and a[0] in CLASSES else "other"


def historic_glm(text):
    clean = re.sub(r"<[^<>]*>", " ", text).lower()
    words = re.sub(r"[^a-z0-9\s]", " ", clean).split()
    return words[0] if words and words[0] in CLASSES else "other"
