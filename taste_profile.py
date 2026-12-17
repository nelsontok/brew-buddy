"""Brew Buddy: the taste profile and drink matching (the facts the AI works from).

The customer's answers are kept in a "taste profile" (a dict of slots such as temp, milk, sweet).
Each turn, Python tells the AI what is already known, which topics are still to ask, and which
menu drinks match best (profile_matches scores every drink in menu.json). The AI holds the
conversation; these functions keep it grounded in the real menu. The keyword rules here are a
safety net that double-checks what the AI understood.
"""

import re

NON_COFFEE = "non-coffee"

# Answer written by the "I already know what I want" button.
KNOWS_WHAT_THEY_WANT = "I already know what I want"

# The questions, in the order they are asked. "options" are the answer buttons: label -> value.
QUESTIONS = [
    {"key": "temp", "topic": "hot or iced",
     "ask": "Would you like something hot or iced?",
     "options": {"Hot": "Hot", "Iced": "Iced"}},
    {"key": "coffee", "topic": "coffee or no coffee",
     "ask": "Are you after a coffee, or something without coffee, like tea or chocolate?",
     "options": {"Coffee": "yes", "No coffee": "no"}},
    {"key": "strength", "topic": "how strong / bitter",
     "ask": "How much coffee taste do you like: a strong, slightly bitter kick, a balanced cup, "
            "or something gentle and mild?",
     "options": {"Strong & bold": "bold", "Balanced": "balanced", "Gentle & mild": "mild"},
     "only_if": {"coffee": "yes"}},
    {"key": "acidity", "topic": "bright or smooth (acidity)",
     "ask": "Do you enjoy a bright, slightly tangy taste, a bit like fruit or citrus? "
            "Or do you prefer smooth and mellow?",
     "options": {"Bright & tangy": "bright", "Smooth & mellow": "smooth", "Not sure": "any"},
     "only_if": {"coffee": "yes"}},
    {"key": "milk", "topic": "milk",
     "ask": "Do you like it creamy with milk, or without milk?",
     "options": {"Creamy with milk": "milk", "No milk": "black", "Dairy-free milk": "plant"}},
    {"key": "sweet", "topic": "sweetness",
     "ask": "How sweet do you like your drinks?",
     "options": {"Not sweet": "none", "A little sweet": "little", "Sweet treat": "sweet"}},
    {"key": "flavour", "topic": "favourite flavour",
     "ask": "Last one: is there a flavour you love?",
     "options": {"Chocolate": "chocolatey", "Caramel / vanilla": "dessert", "Nutty": "nutty",
                 "Fruity": "fruity", "Spiced": "spiced", "No preference": "any"}},
]
QUESTION_BY_KEY = {q["key"]: q for q in QUESTIONS}

# How each answer is described back to the customer and to the model.
VALUE_WORDS = {
    "temp": {"Hot": "hot", "Iced": "iced"},
    "coffee": {"yes": "a coffee", "no": "no coffee"},
    "strength": {"bold": "strong and bold", "balanced": "balanced strength", "mild": "gentle and mild"},
    "acidity": {"bright": "bright and tangy", "smooth": "smooth and mellow", "any": "no preference on acidity"},
    "milk": {"milk": "creamy with milk", "black": "no milk", "plant": "dairy-free milk"},
    "sweet": {"none": "not sweet", "little": "a little sweet", "sweet": "sweet"},
    "flavour": {"chocolatey": "chocolate", "dessert": "caramel or vanilla", "nutty": "nutty",
                "fruity": "fruity", "spiced": "spiced", "any": "no favourite flavour"},
}

# Everyday words -> slot values. Checked in order; negative phrases come first.
ANSWER_RULES = {
    "temp": [
        (r"\b(iced|icy|cold|chilled|cool|frozen|refreshing|heat|heatwave|sweaty|sweating|scorching)\b"
         r"|\bice\b(?! cream)|\bhot (day|today|weather|outside)\b|\bit'?s (so |really )?hot\b", "Iced"),
        (r"\b(hot|warm|warming)\b", "Hot"),
    ],
    "coffee": [
        (r"\b(no|not|without|(don'?t|do not|not)\s+(really\s+|much\s+|actually\s+|even\s+)?(want|like|drink|into|a fan of))"
         r"\s+(a\s+|any\s+|much\s+)?(coffee|caffeine)\b|\bnon-?coffee\b|\bno caffeine\b|\bnot a coffee (person|fan|drinker)\b",
         "no"),
        (r"\b(tea|matcha|chai)\b", "no"),
        (r"\b(coffee|espresso|caffeine)\b", "yes"),
    ],
    "strength": [
        (r"\b(not|no|less|isn'?t|don'?t like|don'?t want)\s+(too\s+|very\s+|so\s+|it\s+)?(strong|bitter|bold|intense)\b", "mild"),
        (r"\b(strong|stronger|strongest|bold|bolder|bitter|intense|kick|powerful|more coffee (taste|flavou?r)|"
         r"wake me up|extra shot|dark roast|energy|energi[sz]e|boost|"
         r"tired|sleepy|exhausted|shattered|knackered|drained|didn'?t sleep|no sleep|barely slept|long night|"
         r"fight the day|start (my|the) day|get (me )?going|pick[- ]me[- ]up|caffeine hit)\b",
         "bold"),
        (r"\bbalanced\b", "balanced"),
        (r"\b(mild|gentle|light|weak|soft)\b(?! roast)", "mild"),
    ],
    "acidity": [
        (r"\b(not|no|less|don'?t like)\s+(too\s+)?(sour\w*|acid\w*|tang\w*|bright)\b|\blow[- ]acid", "smooth"),
        (r"\b(bright|tang\w*|fruity|fruit|citrus|acid\w*|sour\w*|zesty|berry|light roast)\b", "bright"),
        (r"\b(smooth|mellow|round)\b", "smooth"),
    ],
    "milk": [
        (r"\b(oat|soy|almond|dairy|lactose|vegan|plant)\b|can'?t (drink|have) (normal |cow'?s? )?milk", "plant"),
        (r"\b(no|non|not|without|zero|skip( the)?|hold( the)?|don'?t (like|want)( any)?)[- ]?(milk|milky|creamy|cream)\b"
         r"|\bblack\b|\bmilk[- ]?free\b", "black"),
        (r"\b(milk|milky|creamy|latte|with milk|white coffee|white)\b", "milk"),  # "white coffee" = with milk
    ],
    "sweet": [
        (r"\b(not|no|un|zero|without)\s*-?\s*(sweet|sugar)|\bunsweetened\b|\bsugar[- ]?free\b|\bkosong\b"
         r"|\b(cut|skip|hold|leave out|drop)( out)?( the| any)? (sugar|sweet\w*)\b", "none"),
        (r"\b(a (little|bit)|slightly|lightly|bit of|less)\s+(sweet|sugar)|\blittle sweet\b|\bnot too sweet\b", "little"),
        (r"\b(sweet|sugar|sugary|treat|dessert)\b", "sweet"),
    ],
    "flavour": [
        (r"\b(chocolate|choc|cocoa|mocha|chocolatey)\b", "chocolatey"),
        (r"\b(caramel|vanilla|toffee|dessert)\b", "dessert"),
        (r"\b(nut|nuts|nutty|hazelnut)\b", "nutty"),
        (r"\b(fruit|fruity|berry|berries|citrus|orange|peach|raspberry)\b", "fruity"),
        (r"\b(spice|spiced|spicy|cinnamon|chai|ginger)\b", "spiced"),
        (r"\b(no preference|no favourite|nothing special|plain|classic)\b", "any"),
    ],
}
# Short answers that only make sense as a reply to the question being asked
# ("a little" to "how sweet?", "nothing" to "favourite flavour?").
PENDING_RULES = {
    "temp": [(r"\b(cool|chill)\b", "Iced")],
    "strength": [(r"\b(medium|normal|regular|in between|middle|average)\b", "balanced")],
    "milk": [(r"^\s*(yes|yeah|yep|sure|please)\b", "milk"), (r"^\s*(no|nope|nah|none)\b", "black")],
    "sweet": [(r"\b(very|extra|really|super|lots)\b", "sweet"),
              (r"\b(a little|a bit|slightly|little|bit|medium|normal|half)\b", "little"),
              (r"^\s*(no|none|nope|nah|zero)\b", "none")],
    "flavour": [(r"\b(nothing|none|no|nope|nah|not really)\b", "any")],
}
# Words that answer "whatever is easiest" to the question being asked.
ANY_ANSWER = r"\b(any|anything|whatever|not sure|unsure|don'?t (know|mind)|no preference|either|surprise me|idk|dunno|you (choose|pick)|up to you|no idea)\b"
YES = r"^\s*(yes|yeah|yep|sure|ok|okay|y)\b"
NO = r"^\s*(no|nope|nah|n)\b"
# "something chocolatey instead" replaces earlier flavour answers.
CHANGE_OF_MIND = r"\b(instead|actually|rather|changed my mind|something else|different)\b"


def _clean(text: str) -> str:
    """Lowercase a message and normalise curly apostrophes."""
    return " " + text.lower().replace("’", "'") + " "


NEGATION = r"\b(no|not|non|never|without|avoid|cannot|can'?t|unable|allergic|allergy|intolerant|hate|dislike|" \
           r"don'?t|doesn'?t|isn'?t|won'?t|nothing)\b"


def _negated(lowered: str, match: re.Match) -> bool:
    """True if a keyword is negated in its own part of the sentence ("i can't have any NUTS").

    Rules that are themselves negative ("no milk", "not too sweet") contain the negation in the
    match, so they still count. The look-back stops at a comma or "but/and/or/maybe", so in
    "no sugar, but chocolate please" the word chocolate is not negated.
    """
    if re.search(NEGATION, match.group(0)):
        return False
    before = re.split(r"[,.;!?]|\b(?:but|and|or|maybe|though|also|so)\b", lowered[:match.start()])[-1]
    return bool(re.search(NEGATION, " ".join(before.split()[-6:])))


def parse_message(text: str, pending: str | None = None) -> dict:
    """Read every slot value a message contains (e.g. "iced and not too sweet" -> temp + sweet)."""
    found = {}
    stripped = text.strip()
    # A tapped answer button matches its label exactly.
    if pending:
        for label, value in QUESTION_BY_KEY[pending]["options"].items():
            if stripped.lower() == label.lower():
                return {pending: value}
    lowered = _clean(text)
    for key, rules in ANSWER_RULES.items():
        for pattern, value in rules:
            # Use the first match that isn't negated: "no nuts" must not mean "likes nutty".
            if any(not _negated(lowered, m) for m in re.finditer(pattern, lowered)):
                found[key] = value
                break
    # "fruity" answers the flavour question too, and "tea"/"no coffee" means caffeine-free.
    if found.get("flavour") == "fruity" and "acidity" not in found:
        found["acidity"] = "bright"
    if pending and pending not in found:
        for pattern, value in PENDING_RULES.get(pending, []):
            if re.search(pattern, lowered):
                found[pending] = value
                break
    if pending and pending not in found:
        if re.search(ANY_ANSWER, lowered):
            found[pending] = "any" if pending in ("acidity", "flavour") else _default_for(pending)
        elif pending == "coffee" and re.search(YES, lowered):
            found["coffee"] = "yes"
        elif pending == "coffee" and re.search(NO, lowered):
            found["coffee"] = "no"
    return found


def _default_for(key: str) -> str:
    """A sensible answer when the customer has no preference for this question."""
    return {"temp": "Iced", "coffee": "yes", "strength": "balanced", "milk": "milk", "sweet": "little"}.get(key, "any")


def update_profile(profile: dict, text: str, pending: str | None = None) -> dict:
    """Read a message with the keyword rules and add its answers to the profile (the backup path)."""
    return apply_answers(profile, parse_message(text, pending), text)


def apply_answers(profile: dict, found: dict, text: str = "") -> dict:
    """Add answers (from the AI's understanding step or the keyword rules); return the slots that changed."""
    found = {k: v for k, v in found.items() if k in QUESTION_BY_KEY and v not in (None, "", "unknown")}
    before = dict(profile)
    if found.get("flavour") and re.search(CHANGE_OF_MIND, _clean(text)):
        profile.pop("acidity", None)  # a new flavour replaces an earlier "bright & fruity" wish
    profile.update(found)
    if profile.get("coffee") == "no":
        # Coffee strength and acidity don't apply to tea or chocolate, so don't keep them.
        for key in ("strength", "acidity"):
            profile.pop(key, None)
            found.pop(key, None)
    return {k: v for k, v in found.items() if before.get(k) != v}


def next_question(profile: dict) -> dict | None:
    """Return the first question the customer hasn't answered (skipping ones that don't apply)."""
    for q in QUESTIONS:
        if q["key"] in profile:
            continue
        condition = q.get("only_if", {})
        if any(profile.get(k) not in (None, v) for k, v in condition.items()):
            continue  # e.g. no strength question for someone who doesn't want coffee
        return q
    return None


def remaining_questions(profile: dict) -> list[dict]:
    """All questions not answered yet, in order (skipping ones that won't apply, e.g. coffee strength for tea)."""
    pretend, remaining = dict(profile), []
    while (q := next_question(pretend)):
        remaining.append(q)
        pretend[q["key"]] = list(q["options"].values())[0]
    return remaining


def describe(slots: dict) -> str:
    """Write slots as plain words, e.g. 'iced, a coffee, a little sweet'."""
    return ", ".join(VALUE_WORDS[k][v] for k, v in slots.items() if v in VALUE_WORDS.get(k, {}))


# Flavour tag a taste answer is looking for (acidity "bright" means the drink should taste fruity/tangy).
WANTED_TAG = {("acidity", "bright"): "fruity", ("flavour", "chocolatey"): "chocolatey",
              ("flavour", "dessert"): "dessert", ("flavour", "nutty"): "nutty",
              ("flavour", "fruity"): "fruity", ("flavour", "spiced"): "spiced"}
# A topping that can add a flavour no coffee has on its own.
FLAVOUR_EXTRAS = {"spiced": "Cinnamon"}


def drinks_with(tag: str, menu: dict, profile: dict | None = None) -> list[dict]:
    """Menu drinks whose own taste has this flavour tag, optionally only those that fit hot/iced and coffee."""
    profile = profile or {}
    found = []
    for d in menu["drinks"]:
        if tag not in d["flavours"]:
            continue
        if profile.get("temp") and profile["temp"] not in d["temps"]:
            continue
        if profile.get("coffee") == "yes" and d["category"] == NON_COFFEE:
            continue
        if profile.get("coffee") == "no" and d["category"] != NON_COFFEE:
            continue
        found.append(d)
    return found


def profile_gaps(profile: dict, picks: list[dict], menu: dict) -> list[str]:
    """Say honestly when a wished-for flavour isn't really in any of the picks (e.g. a spiced coffee)."""
    notes = []
    for (key, value), tag in WANTED_TAG.items():
        if profile.get(key) != value:
            continue
        if any(tag in next(d for d in menu["drinks"] if d["name"] == p["name"])["flavours"] for p in picks):
            continue
        kind = "coffee" if profile.get("coffee") == "yes" else "drink"
        word = VALUE_WORDS[key][value]
        note = f"We don't have a {word} {kind} that also fits everything else"
        elsewhere = [d["name"] for d in drinks_with(tag, menu)]
        extra = FLAVOUR_EXTRAS.get(tag)
        if extra and profile.get("coffee") == "yes":
            note += f", but you can add {extra.lower()} on top of any of these"
        elif elsewhere:
            note += f" (our {word} drinks are: {', '.join(elsewhere)})"
        notes.append(note + ".")
    return notes


def profile_matches(profile: dict, menu: dict, limit: int = 5, min_known: int = 2) -> list[dict]:
    """Score every menu drink against the taste profile and return the best few (empty if too little is known)."""
    taste_keys = ("coffee", "strength", "acidity", "milk", "sweet", "flavour")
    if sum(1 for k in taste_keys if k in profile) < min_known:
        return []  # not enough to go on yet: keep asking questions

    want, avoid = {}, set()
    strength, acidity = profile.get("strength"), profile.get("acidity")
    milk, sweet, flavour = profile.get("milk"), profile.get("sweet"), profile.get("flavour")
    if strength == "bold":
        want["bold"] = 2
    elif strength == "mild":
        want["mild"] = 2
    if acidity == "bright":
        want["fruity"] = 2
    elif acidity == "smooth":
        want["smooth"] = 1
        avoid.add("fruity")
    if milk in ("milk", "plant"):
        want["creamy"] = 1
    if sweet == "sweet":
        want["sweet"], want["dessert"] = 2, 1
    elif sweet == "little":
        want["sweet"] = 1
    elif sweet == "none":
        avoid |= {"sweet", "dessert"}
    if flavour and flavour != "any":
        want[flavour] = 3
        avoid.discard(flavour)

    temp = profile.get("temp")
    matches = []
    for drink in menu["drinks"]:
        if temp and temp not in drink["temps"]:
            continue
        if profile.get("coffee") == "no" and drink["category"] != NON_COFFEE:
            continue
        if profile.get("coffee") == "yes" and drink["category"] == NON_COFFEE:
            continue
        if milk == "plant" and drink.get("dairy_fixed"):
            continue
        flavours = set(drink["flavours"])
        if drink["strength"] <= 2:
            flavours.add("mild")
        score = sum(w for tag, w in want.items() if tag in flavours)
        score -= 2 * len(avoid & flavours)
        if strength == "bold":
            score += 1 if drink["strength"] >= 3 else -1
        if strength == "mild" and drink["strength"] >= 4:
            score -= 3
        if strength == "balanced" and drink["strength"] in (2, 3):
            score += 1
        if milk == "black" and drink["has_milk"]:
            score -= 3
        if milk in ("milk", "plant") and not drink["has_milk"]:
            score -= 1
        # A syrup can add a missing flavour to a coffee (e.g. Raspberry makes a Latte fruity),
        # but never one that brings in something the customer wants to avoid.
        syrup, syrup_adds, missing = None, [], {t for t in want if t not in flavours}
        syrup_wants = set(want)
        if flavour != "fruity":
            missing.discard("fruity")  # "bright" comes from the beans (light roast), not from a fruit syrup
            syrup_wants.discard("fruity")
        if missing and drink["category"] != NON_COFFEE and drink["name"] != "Espresso":
            usable = [(name, set(tags)) for name, tags in menu["syrups"].items() if not set(tags) & avoid]
            if usable:
                name, tags = max(usable, key=lambda s: (sum(want.get(t, 0) for t in missing & s[1]), len(syrup_wants & s[1])))
                if missing & tags:
                    syrup, syrup_adds = name, sorted(missing & tags)
                    score += 0.5 * sum(want[t] for t in missing & tags)
                    flavours |= tags
        if score <= 0:
            continue
        matches.append({
            "name": drink["name"],
            "temp": temp if temp else drink["temps"][0],
            "syrup": syrup,
            "syrup_adds": syrup_adds,
            "matched": [t for t in want if t in flavours],
            "taste": drink["taste"],
            "score": score,
        })
    matches.sort(key=lambda m: m["score"], reverse=True)
    return matches[:limit]
