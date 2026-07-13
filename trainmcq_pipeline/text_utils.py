TITLE_STOPWORDS = {"the", "of", "and", "for", "in", "on", "at", "de", "la"}
PHRASE_STRIP_CHARS = " .,:;!?\"'"
TITLE_STRIP_CHARS = "'\"?()[]{}.,"
GENERIC_CONCEPTS = {
    "thing", "things", "way", "ways", "aspect", "aspects", "type", "types",
    "kind", "kinds", "part", "parts", "area", "areas", "object", "objects",
    "concept", "concepts", "one", "damage", "mind", "years", "views", "survivors",
    "people", "group", "others", "human history", "history of technology", "natural history",
}


def is_title_like_name(text, normalize_space):
    words = [word.strip(TITLE_STRIP_CHARS) for word in normalize_space(text).split()]
    content = [word for word in words if word and word.casefold() not in TITLE_STOPWORDS]
    if not content:
        return False
    return all(word[:1].isupper() or word.isupper() for word in content)
