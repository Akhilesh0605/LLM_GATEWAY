"""Case-aware verification with a small inventory of typed paraphrases."""

import re

from app.cache_verification import arithmetic, eligible


_DEFINITION = re.compile(
    r"(?i:what (?:is|are) (?:an? |the )?|define |explain |tell me about )"
    r"(?P<subject>.+)"
)
_FORMS = (
    ("bold", re.compile(r"(?i:how (?:do|can) i )"
                        r"(?:make (?P<object>.+?) bold|bold (?P<other>.+?))"
                        r"(?: in (?P<context>.+))?")),
    ("shorten", re.compile(r"(?i:(?:can you )?make this (?P<kind>sentence|paragraph|text) shorter|"
                           r"shorten this (?P<other>sentence|paragraph|text)): (?P<payload>.+)")),
    ("summary", re.compile(r"(?:(?i:summarize this in )(?P<language>[A-Z][a-z]+)|"
                           r"(?i:give an? )(?P<other>[A-Z][a-z]+)(?i: summary of this))"
                           r": (?P<payload>.+)")),
    ("exclude", re.compile(r"(?i:exclude )(?P<object>.+) from (?P<scope>.+)|"
                           r"(?i:leave )(?P<other>.+) out of (?P<place>.+)")),
    ("difference", re.compile(r"(?i:what is the difference between )(?P<left>.+) and (?P<right>.+)|"
                              r"(?i:how do )(?P<first>.+) and (?P<second>.+) differ")),
    ("larger", re.compile(r"(?i:which is larger, )(?P<left>.+) or (?P<right>.+)")),
)
_PROSE = re.compile(r"[A-Za-z\s?,.!'\-]+")
_SIMPLE_SLOT = re.compile(r"[A-Za-z]+(?: [A-Za-z]+){0,5}")
_CONTROL = re.compile(r"\b(?:not|no|never|without|only|except|and|or|from|to|then|than)\b", re.I)
# Fold only grammar words. Acronyms, names, units and identifier-like tokens
# retain their original spelling, even when they also occur in plain prose.
_OPENER = re.compile(r"^(How|What|Which|Where|When|Why|Can|Could|Should|Do|Does|Did|"
                     r"Is|Are|Please|The|This)(?= [a-zA-Z])")


def _simple_slot(text):
    return bool(_SIMPLE_SLOT.fullmatch(text)) and not _CONTROL.search(text)


def _intent(text):
    # Keep payloads byte-for-byte, including trailing punctuation.
    text = text.strip()
    for name, pattern in _FORMS:
        match = pattern.fullmatch(text if name in {"summary", "shorten"} else text.rstrip("?."))
        if not match:
            continue
        slots = match.groupdict()
        if name == "shorten":
            return name, (slots["kind"] or slots["other"]).lower(), slots["payload"]
        if name == "summary":
            # A title-cased language name is part of the typed form.
            return name, slots["language"] or slots["other"], slots["payload"]
        if name == "bold":
            # Retain qualifiers and their order inside the formatting target.
            target = slots["object"] or slots["other"]
            context = slots["context"]
            if _simple_slot(target) and (context is None or _simple_slot(context)):
                return name, target, context
        elif name == "exclude":
            target = slots["object"] or slots["other"]
            scope = slots["scope"] or slots["place"]
            if _simple_slot(target) and _simple_slot(scope):
                return name, target, scope
        else:
            first = slots["left"] or slots["first"]
            second = slots["right"] or slots["second"]
            if _simple_slot(first) and _simple_slot(second):
                return name, tuple(sorted((first, second)))
    return None


def verify(left, right):
    if left == right:
        return True
    if max(len(left), len(right)) > 1024:
        return False
    a, b = arithmetic(left), arithmetic(right)
    if a is not None or b is not None:
        return a is not None and a == b
    a, b = _intent(left), _intent(right)
    if a is not None or b is not None:
        return a is not None and a == b
    if not all(_PROSE.fullmatch(text) and eligible(text) for text in (left, right)):
        return False
    # A definition wrapper can be omitted only for a short, explicit subject.
    a, b = (_DEFINITION.fullmatch(text.strip().rstrip("?.").strip()) for text in (left, right))
    if a and b and all(_simple_slot(m["subject"]) for m in (a, b)):
        return a["subject"] == b["subject"]
    # Keep punctuation within the sentence, including flags and dotted names.
    def prose_key(text):
        text = _OPENER.sub(lambda match: match[0].lower(), text.strip())
        return " ".join(text.split())

    return prose_key(left) == prose_key(right)
