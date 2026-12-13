"""Deterministic household command translations; a miss is not a partial translation."""

import re
import unicodedata
from typing import Optional

# Keep punctuation that could change the meaning (e.g. a question or a second clause).
_MARKS = re.compile("[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_VERBS = {
    form: verb for verb, forms in {
        "go": "לך לכי תלך תלכי גש גשי תיגש תיגשי",
        "move": "זוז זוזי תזוז תזוזי",
        "advance": "התקדם התקדמי תתקדם תתקדמי",
        "drive": "סע סעי תיסע תסע תסעי",
        "navigate": "נווט נווטי תנווט תנווטי",
        "return": "חזור חזרי תחזור תחזרי",
        "turn": "פנה פני תפנה תפני",
        "stop": "עצור עצרי תעצור תעצרי",
        "wait": "חכה חכי תחכה תחכי המתן המתיני תמתין תמתיני",
        "open": "פתח פתחי תפתח תפתחי",
        "close": "סגור סגרי תסגור תסגרי",
        "bring": "הבא הביאי תביא תביאי",
        "take": "קח קחי תיקח תיקחי",
        "find": "מצא מצאי תמצא תמצאי",
        "turn on": "הדלק הדליקי תדליק תדליקי",
        "turn off": "כבה כבי תכבה תכבי",
    }.items() for form in forms.split()
}
_DIRECTIONS = {
    "ימינה": "right", "שמאלה": "left", "קדימה": "forward", "ישר": "straight ahead",
    "אחורה": "backward", "לאחור": "backward", "הביתה": "home", "לכאן": "here",
}
_NOUNS = {
    "ספה": "a sofa", "כיסא": "a chair", "כסא": "a chair", "שולחן": "a table",
    "מיטה": "a bed", "ארון": "a cabinet", "חלון": "a window", "דלת": "a door",
    "אור": "a light", "מנורה": "a lamp", "מפתח": "a key", "ספר": "a book",
    "מים": "water", "כוס": "a cup", "כוס מים": "a glass of water",
    "בקבוק": "a bottle", "בקבוק מים": "a bottle of water", "שלט": "a remote control",
    "סלון": "a living room", "מטבח": "a kitchen", "מסדרון": "a hallway",
    "חדר": "a room", "חדר שינה": "a bedroom", "חדר השינה": "a bedroom",
    "חדר עבודה": "a study", "חדר העבודה": "a study", "שירותים": "a bathroom",
    "מרפסת": "a balcony", "כניסה": "an entrance", "משרד": "an office",
    "בסיס": "a base", "תחנת טעינה": "a charging station", "תחנת הטעינה": "a charging station",
    "עמדת טעינה": "a charging station", "עמדת הטעינה": "a charging station",
}
_FIXED = {
    "בוא הנה": "come here", "בואי הנה": "come here", "בוא לכאן": "come here",
    "בוא אליי": "come to me", "בואי אליי": "come to me", "הסתובב": "turn around",
    "תסתובב": "turn around", "תסתובבי": "turn around",
    "תפעיל טיימר לחמש דקות": "start a timer for five minutes",
    "תפעיל תיימר לחמש דקות": "start a timer for five minutes",
}

_QUESTIONS = {"מה": "What?", "מה קורה": "What's up?", "מה נשמע": "How are you?",
              "מה שלומך": "How are you?", "איך קוראים לך": "What's your name?"}
_GREETINGS = {"היי": "Hi", "הי": "Hi", "שלום": "Hello"}
_NAMES = {"נדב": "Nadav", "דנה": "Dana", "מיכל": "Michal", "דוד": "David", "נועה": "Noa"}
_INTRO = re.compile(r"(?:(היי|הי|שלום)\.? )?(?:שמי|קוראים לי|השם שלי) ([א-ת]+)(?:\.? (.+))?")
_NUMBERS = {he: en for en, forms in (
    ("zero", "0 אפס"), ("one", "1 אחד אחת"), ("two", "2 שניים שנים שתיים שתים"),
    ("three", "3 שלוש שלושה"), ("four", "4 ארבע ארבעה"), ("five", "5 חמש חמישה"),
    ("six", "6 שש שישה"), ("seven", "7 שבע שבעה"), ("eight", "8 שמונה"),
    ("nine", "9 תשע תשעה"), ("ten", "10 עשר עשרה"),
) for he in forms.split()}


def _numeric_text(text):
    # Whisper may render counting with hyphens. Other numeric strings (times, dates,
    # decimals, IDs) need no translation; preserve their original digits and separators.
    if not re.fullmatch(r"[+-]?[0-9][0-9\s,.:/–‑!?-]*", text):
        return None
    parts = re.split(r"[-–‑,\s]+", text.rstrip(".!?"))
    if len(parts) >= 3 and all(p in _NUMBERS for p in parts):
        steps = {int(b) - int(a) for a, b in zip(parts, parts[1:])}
        if steps in ({1}, {-1}):
            return ", ".join(_NUMBERS[p] for p in parts).capitalize() + ("?" if text.endswith("?") else ".")
    return text


def _conversation(text):
    phrase = text[:-1].rstrip() if text.endswith("?") else text
    if phrase in _QUESTIONS:
        return _QUESTIONS[phrase]
    if phrase in _GREETINGS:
        return _GREETINGS[phrase] + ("?" if text.endswith("?") else ".")
    intro = _INTRO.fullmatch(phrase)
    if intro:
        greeting, name, question = intro.groups()
        if name in _NAMES and (not question or question in _QUESTIONS):
            lead = f"{_GREETINGS[greeting]}, my" if greeting else "My"
            return f"{lead} name is {_NAMES[name]}." + (" " + _QUESTIONS[question] if question else "")
    words = phrase.split()
    if words and all(w in _NUMBERS for w in words):
        return ", ".join(_NUMBERS[w] for w in words).capitalize() + ("?" if text.endswith("?") else ".")
    return None


def _noun(text, definite=False):
    if text.startswith("ה") and text[1:] in _NOUNS:
        text, definite = text[1:], True
    name = _NOUNS.get(text)
    if name and (definite or " ה" in text):  # Includes definite construct nouns, e.g. bedroom.
        return "the " + (name.split(" ", 1)[1] if name.startswith(("a ", "an ")) else name)
    return name


def _place(text):
    for prefix, preposition in (("אל ", "to"), ("ל", "to"), ("מ", "from"), ("ב", "in")):
        if text.startswith(prefix):
            # Attached bet/lamed can include the definite article in unpointed Hebrew.
            name = _noun(text[len(prefix):], definite=prefix in ("ל", "ב"))
            if name:
                return f"{preposition} {name}"
    return None


def _predicate(verb, rest):
    if verb in ("go", "move", "advance", "drive", "navigate", "return", "turn"):
        if not rest:
            return verb
        if rest in _DIRECTIONS:
            return f"{verb} {_DIRECTIONS[rest]}"
        place = _place(rest)
        if place and place.startswith("to "):
            return f"{verb} {place}"
    elif verb in ("wait", "stop"):
        if not rest or rest in ("פה", "כאן"):
            return verb + (" here" if rest else "")
    else:
        recipient = " me" if verb == "bring" and rest.startswith("לי ") else ""
        obj = rest[len("לי "):] if recipient else rest
        marked = obj.startswith("את ")
        name = _noun(obj[len("את "):] if marked else obj, definite=marked)
        if name:
            return f"{verb}{recipient} {name}"
    return None


def _clause(text):
    if text in _FIXED:
        return _FIXED[text]
    form, _, rest = text.partition(" ")
    verb = _VERBS.get(form)
    if not verb:
        return None
    if result := _predicate(verb, rest):
        return result
    # Split off one location only if BOTH the entire head and tail are understood.
    words = rest.split()
    for i in range(len(words)):
        place = _place(" ".join(words[i:]))
        if place and (head := _predicate(verb, " ".join(words[:i]))):
            return f"{head} {place}"
    return None


def command_english(text: str) -> Optional[str]:
    """Return canonical English, an empty string for silence, or None for a miss."""
    text = _MARKS.sub("", unicodedata.normalize("NFKC", text)).replace("־", " ").strip()
    if text[:1] and text[0] in "+-0123456789":
        numeric = _numeric_text(text)
        if numeric is not None:
            return numeric
    text = " ".join(text.replace(",", " ").split()).rstrip(".!").rstrip()
    if not text:
        return ""
    if len(text) > 256:  # Bound grammar work; longer prose belongs to the text model.
        return None
    polite = text.startswith("בבקשה ") or text.endswith(" בבקשה")
    if text.startswith("בבקשה "):
        text = text[len("בבקשה "):]
    if text.endswith(" בבקשה"):
        text = text[:-len(" בבקשה")]
    parts = []
    for clause in text.split(" ואז "):
        negative = clause.startswith("אל ")
        english = _clause(clause[len("אל "):] if negative else clause)
        if english is None:
            # Never translate just a recognizable fragment of a longer utterance.
            return _conversation(text) if not polite else None
        parts.append(("do not " if negative else "") + english)
    result = ("please " if polite else "") + " and then ".join(parts)
    return result.capitalize() + "."
