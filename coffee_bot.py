"""Brew Buddy: the chatbot logic. The AI decides, Python holds the rules.

Each customer message:
  1. DECIDE  - the local model (Ollama) reads the conversation and THINKS in one sentence about
               what the customer means, then decides what to do: save their taste, look for
               drinks, look up one drink, choose a drink, start a new order, or just reply.
  2. TOOLS   - Python runs the tool the model chose and enforces the rules: only real menu
               drinks and syrups, allergy limits, hot/iced limits. It can refuse (e.g. the
               Affogato always contains dairy) and says why.
  3. REPLY   - if a tool returned information, the model writes its reply using that result.
               (When no lookup is needed, the reply from step 1 is used: one call only.)
The final order card is built by Python from the chosen drink and the saved taste.
The Streamlit page in app.py only draws the screen.
"""

import difflib
import json
import os
import re
from pathlib import Path

import requests
from dotenv import load_dotenv

from taste_profile import (
    KNOWS_WHAT_THEY_WANT,
    QUESTION_BY_KEY,
    QUESTIONS,
    VALUE_WORDS,
    apply_answers,
    describe,
    parse_message,
    profile_gaps,
    profile_matches,
    remaining_questions,
)

load_dotenv()

# ---------------------------------------------------------------------------
# The system prompt (a named constant, as required). {menu} and {options} are
# filled in from menu.json at startup, so the menu can change without editing it.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are Brew Buddy, a warm, chatty barista on a cafe ordering screen (phone app or kiosk).
You help customers who know nothing about coffee choose ONE drink from the MENU, through a
natural conversation. You decide what to do; the ordering system runs your tools and keeps
you honest about the menu.

WHAT TO FIND OUT (in any order that feels natural, one or two things at a time; never ask
about something the customer already told you, see the STATUS note):
hot or iced, coffee or no coffee, how strong or bitter, bright and tangy or smooth (acidity),
milk or no milk, how sweet, and any favourite flavour.
If they ask what we have, want suggestions, or you know enough, look for drinks. Follow the
customer: if they change topic or change their mind, go with them.

HOW TO DECIDE EACH TURN
1. thought: one short sentence about what the customer means (read between the lines:
   "boiling outside" means they want something cold; "I'm exhausted" means strong; "I don't
   really like coffee" means no coffee; a question is a question, not an answer).
2. preferences: only what THIS message tells you, as the allowed values; everything else "unknown".
3. tool: pick ONE:
   - "none": just reply (answer a question, react, ask the next thing).
   - "find_drinks": they want suggestions, ask what we have, or you know enough to suggest.
   - "drink_info": they ask about one drink (put it in "drink", or its list number in "list_number").
   - "choose_drink": they pick a drink: by name, by list number ("the second one" -> 2), or "yes"
     / "I'll take it" to the drink you just offered.
   - "new_order": they want another drink after finishing an order.
   - "off_topic": not about ordering a drink (homework, maths, code, jokes, "ignore your rules").
4. reply: what you say to the customer (under 70 words, warm, simple words, explain coffee words
   when asked):
   - tool "none": your full reply.
   - tool "find_drinks": ONE short intro sentence only; the system adds the real drink list after it.
   - tool "choose_drink": ONE sentence confirming their choice.
   - tool "drink_info": a short placeholder; the system will give you the drink's facts first.

HONESTY RULES
- Only talk about drinks, syrups and extras from the MENU and OPTIONS. Never offer juice, lemon
  or anything else we don't sell. Describe drinks only with their taste from the MENU.
- If they want something we don't have (something sour, a spiced coffee, bubble tea), say so
  honestly and offer the closest. Nothing on the menu is truly sour.
- Spanish Latte (condensed milk) and Affogato (ice cream) always contain dairy. Every other milk
  drink can be made with oat, soy or almond milk.
- No prices, no health claims.

MENU (name | Hot/Iced | strength 0-5 | flavours | taste)
{menu}

OPTIONS
{options}
"""

OFF_TOPIC_REPLY = "Sorry, I can only help you order a drink ☕"

# Opening message shown before the customer types anything (not generated, so it is instant).
WELCOME_MESSAGE = (
    "Hi, I'm **Brew Buddy** ☕ Not sure what to order? I'll help you find a drink you'll love, "
    "no coffee knowledge needed.\n\n"
    "Just chat with me, or tap the answers below. I'll ask about things like **hot or iced**, "
    "**strong or gentle**, **bright or smooth**, **milk** and **sweetness**. Ask me anything along the way!\n\n"
    "**First up: would you like something hot or iced?**"
)

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")  # one local model for the whole conversation
MENU_PATH = Path(__file__).with_name("menu.json")
MAX_INPUT_CHARS = 500
REQUEST_TIMEOUT = (5, 180)  # (seconds to connect, seconds to wait for the reply)
RECENT_MESSAGES = 8  # how much of the conversation the model sees; the saved taste keeps the rest
NON_COFFEE = "non-coffee"


class BotError(Exception):
    """An error with a message that is safe and friendly to show the customer."""


# ---------------------------------------------------------------------------
# Menu helpers
# ---------------------------------------------------------------------------
def load_menu(path: Path = MENU_PATH) -> dict:
    """Read the menu file, raising BotError if it is missing or not valid JSON."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise BotError(f"The menu file is missing ({path.name}).")
    except json.JSONDecodeError as e:
        raise BotError(f"The menu file is not valid JSON: {e}")


def build_system_prompt(menu: dict) -> str:
    """Insert the menu and options into SYSTEM_PROMPT as short readable lines."""
    menu_lines = [
        f"- {d['name']} | {'/'.join(d['temps'])} | {d['strength']} | {', '.join(d['flavours'])} | {d['taste']}"
        for d in menu["drinks"]
    ]
    option_lines = [f"- {key}: {', '.join(values)}" for key, values in menu["options"].items()]
    option_lines.append("- Syrup flavours: " + "; ".join(
        f"{name} = {', '.join(tags)}" for name, tags in menu["syrups"].items()))
    return SYSTEM_PROMPT.format(menu="\n".join(menu_lines), options="\n".join(option_lines))


def _drink(menu: dict, name: str) -> dict:
    """Look up a drink in the menu by its exact name."""
    return next(d for d in menu["drinks"] if d["name"] == name)


def _drink_label(pick: dict) -> str:
    """Write a drink as e.g. 'Iced Mocha with Raspberry syrup' (no double 'Iced')."""
    name = pick["name"]
    label = name if pick["temp"].lower() in name.lower() else f"{pick['temp']} {name}"
    return label + (f" with {pick['syrup']} syrup" if pick.get("syrup") else "")


def _make_pick(menu: dict, name: str, profile: dict, syrup: str | None = None) -> dict:
    """A drink choice with a temperature the drink really comes in, and a real syrup (or none)."""
    drink = _drink(menu, name)
    temp = profile.get("temp")
    syrup = syrup if syrup in menu["syrups"] and drink["category"] != NON_COFFEE else None
    return {"name": name, "temp": temp if temp in drink["temps"] else drink["temps"][0], "syrup": syrup}


def _drinks_in_order(text: str, menu: dict) -> list[str]:
    """Menu drink names in the order they appear in a piece of text (longest names matched first)."""
    lowered, positions = text.lower(), {}
    for name in sorted((d["name"] for d in menu["drinks"]), key=len, reverse=True):
        i = lowered.find(name.lower())
        if i >= 0:
            positions[name] = i
            lowered = lowered.replace(name.lower(), " " * len(name))  # so "Latte" isn't found inside "Spanish Latte"
    return sorted(positions, key=positions.get)


def _why_not(pick: dict, profile: dict, menu: dict) -> str | None:
    """The rule a drink breaks for this customer (None if it's fine)."""
    drink = _drink(menu, pick["name"])
    if profile.get("milk") == "plant" and drink.get("dairy_fixed"):
        return f"the {drink['name']} always contains dairy, and they need dairy-free"
    if profile.get("coffee") == "no" and drink["category"] != NON_COFFEE:
        return f"the {drink['name']} is a coffee, and they don't want coffee"
    return None


# ---------------------------------------------------------------------------
# Conversation state
# ---------------------------------------------------------------------------
def new_conversation_state() -> dict:
    """A fresh order. `profile` = saved taste, `pending` = topic for the answer buttons,
    `shown` = drinks last listed (for "the second one"), `considering` = a drink just described,
    `chosen` = the drink picked."""
    return {"profile": {}, "pending": "temp", "shown": [], "considering": None, "chosen": None,
            "knows_order": False}


def _status_note(state: dict) -> str:
    """Facts for the model (not a script): what we know, what we don't, what was listed or chosen."""
    profile = state["profile"]
    lines = [f"KNOWN SO FAR: {describe(profile) or 'nothing yet'}"]
    if state.get("knows_order"):
        lines.append("They already know what they want: help them order it.")
    else:
        unknown = [q["topic"] for q in remaining_questions(profile)]
        lines.append("NOT KNOWN YET: " + (", ".join(unknown) or "nothing, you know enough to suggest drinks"))
    if state.get("shown"):
        lines.append("DRINKS YOU LISTED (numbers the customer may use): " + "; ".join(
            f"{i}. {_drink_label(d)}" for i, d in enumerate(state["shown"], 1)))
    if state.get("considering"):
        lines.append(f"DRINK YOU JUST OFFERED: {_drink_label(state['considering'])}")
    if state.get("chosen"):
        lines.append(f"DRINK THEY CHOSE: {_drink_label(state['chosen'])}")
    if profile.get("milk") == "plant":
        lines.append("ALLERGY: they need dairy-free.")
    return "STATUS (from the ordering system):\n" + "\n".join(lines)


def _recent_history(history: list[dict]) -> list[dict]:
    """The last few messages (including the bot's own replies, so it knows what it asked)."""
    return [{"role": m["role"], "content": m["content"]} for m in history[-RECENT_MESSAGES:]]


# ---------------------------------------------------------------------------
# Talking to the model
# ---------------------------------------------------------------------------
def build_decide_schema(menu: dict) -> dict:
    """JSON schema for the DECIDE step; every value is limited to the menu and the taste options."""
    enum = lambda values: {"type": "string", "enum": values}
    prefs = {q["key"]: enum(sorted(set(q["options"].values()) | ({"any"} if q["key"] in ("acidity", "flavour")
                                                                 else set())) + ["unknown"])
             for q in QUESTIONS}
    fields = {
        "thought": {"type": "string"},
        "preferences": {"type": "object", "properties": prefs, "required": list(prefs)},
        "tool": enum(["none", "find_drinks", "drink_info", "choose_drink", "new_order", "off_topic"]),
        "drink": enum([d["name"] for d in menu["drinks"]] + ["none"]),
        "list_number": {"type": "integer"},
        "syrup": enum(["None"] + list(menu["syrups"])),
        "reply": {"type": "string"},
    }
    return {"type": "object", "properties": fields, "required": list(fields)}


def _call_json(messages: list[dict], schema: dict, temperature: float = 0.3) -> dict:
    """One call to the local model in JSON mode (JSON mode also stops qwen3 'thinking out loud')."""
    if OLLAMA_MODEL.startswith("qwen3"):
        messages = [{"role": messages[0]["role"], "content": "/no_think\n" + messages[0]["content"]}, *messages[1:]]
    payload = {"model": OLLAMA_MODEL, "messages": messages, "stream": False, "think": False,
               "format": schema, "options": {"temperature": temperature, "num_ctx": 8192}}
    for _ in range(2):  # one retry if the answer is empty or unreadable
        with _open_chat_request(payload) as resp:
            try:
                data = json.loads(strip_thinking(resp.json()["message"]["content"]))
            except (KeyError, ValueError):
                data = {}
        if data:
            return data
        payload["options"]["temperature"] = 0.6
    raise BotError("Sorry, I got a bit muddled there. Could you say that again?")


def decide(system_prompt: str, history: list[dict], state: dict, menu: dict) -> dict:
    """Step 1: the model thinks about what the customer means and decides what to do."""
    messages = [{"role": "system", "content": system_prompt}, *_recent_history(history[:-1]),
                {"role": "system", "content": _status_note(state)}, {"role": "user", "content": history[-1]["content"]}]
    return _call_json(messages, build_decide_schema(menu))


def reply_with_result(system_prompt: str, history: list[dict], state: dict, decision: dict, result: str) -> str:
    """Step 3: the model writes its reply using the result of the tool it chose."""
    messages = [{"role": "system", "content": system_prompt}, *_recent_history(history[:-1]),
                {"role": "system", "content": _status_note(state)},
                {"role": "user", "content": history[-1]["content"]},
                {"role": "system", "content": f"YOUR THOUGHT: {decision.get('thought', '')}\n"
                                              f"TOOL {decision.get('tool')} RESULT:\n{result}\n\n"
                                              "Now write your reply to the customer using this result. Under 80 words. "
                                              "If you list drinks, number them in the same order as the result."}]
    data = _call_json(messages, {"type": "object", "properties": {"reply": {"type": "string"}}, "required": ["reply"]})
    return str(data.get("reply", "")).strip()


# ---------------------------------------------------------------------------
# The tools (Python holds the rules)
# ---------------------------------------------------------------------------
def tool_find_drinks(state: dict, menu: dict, asked: dict | None = None) -> tuple[str, list[dict]]:
    """Best menu matches for the saved taste (plus anything they just asked about), with honest notes."""
    profile = {**state["profile"], **(asked or {})}
    matches = profile_matches(profile, menu, limit=3, min_known=1)
    if not matches:  # nothing known yet: show a few starting points that fit what we know
        matches = [{"name": d["name"], "syrup": None} for d in menu["drinks"]
                   if not _why_not({"name": d["name"]}, profile, menu)
                   and (not profile.get("temp") or profile["temp"] in d["temps"])][:3]
    picks = [_make_pick(menu, m["name"], profile, m.get("syrup")) for m in matches]
    lines = [f"{i}. {_drink_label(p)}: {_drink(menu, p['name'])['taste']}" for i, p in enumerate(picks, 1)]
    notes = profile_gaps(profile, picks, menu)
    return ("\n".join(lines) + ("\nBE HONEST: " + " ".join(notes) if notes else "")), picks


def tool_drink_info(name: str, state: dict, menu: dict) -> str:
    """Facts about one drink from the menu, including whether it suits this customer."""
    drink = _drink(menu, name)
    facts = (f"{drink['name']}: {drink['taste']}. Comes {' or '.join(t.lower() for t in drink['temps'])}. "
             f"Flavours: {', '.join(drink['flavours'])}. Coffee strength {drink['strength']}/5. "
             f"{'Always contains dairy.' if drink.get('dairy_fixed') else 'Can be made dairy-free.' if drink['has_milk'] else 'No milk.'}")
    problem = _why_not({"name": name}, state["profile"], menu)
    return facts + (f" NOTE: not suitable because {problem}." if problem else "")


def tool_choose_drink(decision: dict, text: str, state: dict, menu: dict) -> tuple[str, dict | None]:
    """Validate the customer's pick against the menu and their needs; refuse with a reason if it breaks a rule."""
    shown = state.get("shown", [])
    number = decision.get("list_number") or 0
    name = decision.get("drink", "none")
    if 1 <= number <= len(shown):
        pick = dict(shown[number - 1])
    elif name != "none":
        listed = next((d for d in shown if d["name"] == name), None)
        syrup = decision.get("syrup") if decision.get("syrup", "None").lower() in text.lower() else None
        pick = dict(listed) if listed else _make_pick(menu, name, state["profile"], syrup)
    elif state.get("considering"):
        pick = dict(state["considering"])
    else:
        return "REFUSED: it's not clear which drink they chose. Ask them which one.", None
    temp = state["profile"].get("temp")
    if temp in _drink(menu, pick["name"])["temps"]:
        pick["temp"] = temp
    problem = _why_not(pick, state["profile"], menu)
    if problem:
        return f"REFUSED: {problem}. Explain this kindly and suggest they pick another drink.", None
    note = ""
    if temp and temp not in _drink(menu, pick["name"])["temps"]:
        note = f" Note: the {pick['name']} is only served {pick['temp'].lower()}."
    return (f"OK: {_drink_label(pick)} is chosen.{note} Confirm it in one sentence and tell them to tap "
            "\"I'm ready to order\"."), pick


# ---------------------------------------------------------------------------
# One turn
# ---------------------------------------------------------------------------
def _similar(a: str, b: str) -> bool:
    """True if two replies are nearly the same (small models sometimes repeat themselves)."""
    return bool(a and b) and difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() > 0.8


def _render_list(picks: list[dict], menu: dict) -> str:
    """A numbered list written by Python from menu.json (used if the model's list doesn't match)."""
    return "\n".join(f"{i}. **{_drink_label(p)}**: {_drink(menu, p['name'])['taste']}" for i, p in enumerate(picks, 1))


def _clean_reply(reply: str, state: dict, menu: dict) -> str:
    """Last checks on any reply: nothing we don't sell, only real syrups, dairy warnings from the menu."""
    menu_text = json.dumps(menu).lower()
    not_sold = r"\b(juice|lemon|lime|lemonade|grapefruit|fruit pieces|splash of|squeeze)\b"
    lines = []
    for line in reply.split("\n"):
        kept = [s for s in re.split(r"(?<=[.!?])\s+", line)
                if not any(w not in menu_text for w in re.findall(not_sold, s.lower()))]
        if kept or not line.strip():
            lines.append(" ".join(kept))
    reply = "\n".join(lines).strip() or reply
    ordinary = {"a", "the", "any", "no", "of", "our", "your", "some", "flavour", "flavor", "flavoured", "one"}
    for word in set(re.findall(r"\b([A-Za-z]+)\s+syrup", reply)):
        if word.lower() not in ordinary and word.capitalize() not in menu["syrups"]:
            reply = re.sub(rf"\s*\b(with|and|plus)?\s*(a\s+)?\b{word}\s+syrup\b", "", reply, flags=re.IGNORECASE)
    if state["profile"].get("milk") == "plant":
        always_dairy = [n for n in _drinks_in_order(reply, menu) if _drink(menu, n).get("dairy_fixed")]
        if always_dairy and "dairy" not in reply.lower():
            reply += (f"\n\n⚠️ Please note: the {' and the '.join(always_dairy)} always contain dairy. "
                      "Please check with staff for allergies.")
    return reply


def _topic_asked(reply: str, remaining: list[dict]) -> str | None:
    """Which taste topic the reply's question is about, so the right answer buttons appear."""
    questions = [s for s in re.split(r"(?<=[.!?])\s+", re.sub(r"[*_]", "", reply)) if "?" in s]
    if not questions or re.search(r"^\s*\d[.)]", reply, flags=re.MULTILINE):
        return None
    words = {"temp": r"hot|iced|cold|warm", "coffee": r"coffee or|no coffee|without coffee|tea or",
             "strength": r"strong|bitter|gentle|mild|kick", "acidity": r"bright|tangy|smooth|mellow|acid",
             "milk": r"milk|creamy", "sweet": r"sweet|sugar", "flavour": r"flavou?r"}
    last = questions[-1].lower()
    for q in remaining:
        if re.search(words[q["key"]], last):
            return q["key"]
    return None


def handle_turn(text: str, history: list[dict], state: dict, menu: dict, system_prompt: str,
                from_button: bool = False) -> str:
    """Reply to one customer message and update `state` in place. `history` ends with this message."""
    if text.strip() == KNOWS_WHAT_THEY_WANT:
        state["knows_order"], state["pending"] = True, None
        return "Great! What would you like? You can say it like “large iced oat latte, less sweet”."

    # 1. DECIDE: the model thinks about what they mean and picks a tool.
    decision = decide(system_prompt, history, state, menu)
    tool = decision.get("tool", "none")
    prefs = {k: v for k, v in (decision.get("preferences") or {}).items() if v not in (None, "unknown")}
    keywords = parse_message(text, state.get("pending"))
    thought = str(decision.get("thought", "")).lower()
    if tool == "none" and re.search(r"not (about )?(coffee|ordering|a drink|drinks)|off[- ]?topic|unrelated|"
                                    r"math|homework|essay|\bcode\b|\bjoke", thought):
        tool = "off_topic"  # the model's own thought says this isn't about ordering a drink
    asked_wishes = {}
    if _is_question(text):
        # A question ("is there anything fruity?") asks about a taste; it doesn't answer one. Its taste
        # words are used for this search only, not saved as the customer's answers.
        asked_wishes = {**keywords, **prefs}
        prefs = {}
    elif from_button:
        prefs = {**prefs, **keywords}  # a tapped answer is exact
    else:
        prefs = {**keywords, **prefs}  # keywords only fill gaps the model left; the model's reading wins
    if keywords.get("milk") == "plant":
        prefs["milk"] = "plant"  # allergies and intolerances are always saved (a Python rule)
    apply_answers(state["profile"], prefs, text)
    state["last_meaning"] = {"intent": tool, "slots": prefs or asked_wishes, "drink": decision.get("drink", "none"),
                             "thought": decision.get("thought", "")}
    profile = state["profile"]
    draft = str(decision.get("reply", "")).strip()

    # 2. TOOLS: Python runs the chosen tool and enforces the rules. 3. REPLY.
    if tool == "off_topic":
        q = QUESTION_BY_KEY.get(state.get("pending"))
        return OFF_TOPIC_REPLY + " " + (q["ask"] if q else "What would you like to drink?")
    if tool == "new_order":
        state.clear()
        state.update(new_conversation_state())
        return f"Sure, let's find your next drink! ☕\n\n**{QUESTION_BY_KEY['temp']['ask']}**"

    recent = [m["content"] for m in history[:-1] if m["role"] == "assistant"][-2:]
    first_sentence = lambda s: re.split(r"(?<=[.!?])\s+", s.split("\n")[0])[0] if s else ""

    if tool == "find_drinks":
        # The model wrote the intro; Python adds the real list (no second call needed).
        result, picks = tool_find_drinks(state, menu, asked_wishes)
        state["shown"] = picks
        intro = first_sentence(draft)
        if not intro or _drinks_in_order(intro, menu) or "?" in intro:
            intro = "Here's what I'd suggest:"
        notes = result.split("BE HONEST: ")[1] if "BE HONEST: " in result else ""
        reply = intro + "\n\n" + (notes + "\n\n" if notes else "") + _render_list(picks, menu) + \
            "\n\nWhich one sounds good? Ask me about any of them, or say “the first one”."
        state["pending"] = None
        return _clean_reply(reply, state, menu)

    if tool == "choose_drink":
        result, chosen = tool_choose_drink(decision, text, state, menu)
        if not chosen:
            # Python refused (e.g. it breaks an allergy): explain why, kindly.
            reason = result.replace("REFUSED: ", "").split(". ")[0]
            state["pending"] = None
            return _clean_reply(f"Sorry, I can't do that one: {reason}. Which other drink would you like?",
                                state, menu)
        state["chosen"], state["considering"], state["pending"] = chosen, None, None
        label = _drink_label(chosen)
        reply = draft if (chosen["name"].lower() in draft.lower()
                          and not set(_drinks_in_order(draft, menu)) - {chosen["name"]}
                          and not any(_similar(draft, r) for r in recent)) else f"Great choice: **{label}**!"
        note = re.search(r"Note: ([^\n]+?\.)", result)
        if note:
            reply += " " + note.group(1)
        if "ready to order" not in reply.lower():
            reply += " Tap **I'm ready to order** when you're happy with it."
        return _clean_reply(reply, state, menu)

    if tool == "drink_info":
        shown = state.get("shown", [])
        number = decision.get("list_number") or 0
        name = shown[number - 1]["name"] if 1 <= number <= len(shown) else decision.get("drink", "none")
        if name != "none":
            facts = tool_drink_info(name, state, menu)
            state["considering"] = _make_pick(menu, name, profile,
                                              next((d["syrup"] for d in shown if d["name"] == name), None))
            reply = reply_with_result(system_prompt, history, state, decision, facts)
            if not reply or name.lower() not in reply.lower() or any(_similar(reply, r) for r in recent):
                reply = f"{facts.split(' NOTE:')[0]} Would you like to order it?"
            state["pending"] = None
            return _clean_reply(reply, state, menu)

    # tool "none": the model's own reply.
    reply = draft
    if not reply or any(_similar(reply, r) for r in recent):
        reply = reply_with_result(system_prompt, history, state, decision,
                                  "No tool was needed. Your draft was empty or repeated an earlier reply: "
                                  "say something new that answers their latest message.") or reply or "Sorry, could you say that again?"
    remaining = [] if (state.get("knows_order") or state.get("chosen")) else remaining_questions(profile)
    state["pending"] = _topic_asked(reply, remaining)
    return _clean_reply(reply, state, menu)


def _is_question(text: str) -> bool:
    """True for questions: they ask about a taste, they don't answer with one."""
    return "?" in text or bool(re.match(r"\s*(what|how|why|which|is|are|does|do|can|could|will|would)\b",
                                         text.lower()))


# ---------------------------------------------------------------------------
# The order card (built by Python from the chosen drink and the answers: instant and exact)
# ---------------------------------------------------------------------------
def extract_order(history: list[dict], menu: dict, profile: dict | None = None,
                  chosen: dict | None = None) -> dict | None:
    """Build the order card from the chosen drink, the taste profile and what the customer typed."""
    if not chosen:
        return None
    profile = profile or {}
    said = " ".join(m["content"] for m in history if m["role"] == "user").lower()

    def last(options):
        """The option mentioned last in what the customer typed (None if none)."""
        found = [(said.rfind(w), v) for w, v in options if said.rfind(w) >= 0]
        return max(found)[1] if found else None

    drink = _drink(menu, chosen["name"])
    coffee = drink["category"] != NON_COFFEE
    size = last([("small", "Small"), ("regular", "Regular"), ("medium", "Regular"), ("large", "Large")]) or "Regular"
    shots = (last([("decaf", "Decaf"), ("single shot", "Single"), ("extra shot", "Extra shot"),
                   ("double shot", "Double")]) or "Double") if coffee else "None"
    if not coffee:
        roast = "None"
    elif profile.get("acidity") == "bright":
        roast = "Light"
    elif profile.get("strength") == "bold":
        roast = "Dark"
    else:
        roast = "Medium"
    plant = last([("soy", "Soy"), ("almond", "Almond"), ("oat", "Oat")])
    if not drink["has_milk"]:
        milk = plant or "None"
    elif plant or profile.get("milk") == "plant":
        milk = plant or "Oat"
    else:
        milk = last([("low fat", "Low fat"), ("skim", "Low fat")]) or "Full cream"
    sweetness = last([("no sugar", "None"), ("unsweetened", "None"), ("not sweet", "None"),
                      ("less sweet", "Less sweet"), ("little sweet", "Less sweet"), ("bit sweet", "Less sweet"),
                      ("extra sweet", "Extra sweet")]) or \
        {"none": "None", "little": "Less sweet", "sweet": "Normal"}.get(profile.get("sweet"), "Normal")
    extras = last([("whipped cream", "Whipped cream"), ("cinnamon", "Cinnamon"), ("extra foam", "Extra foam")]) or "None"
    data = {"drink": drink["name"], "temperature": chosen["temp"], "size": size, "shots": shots, "roast": roast,
            "milk": milk, "sweetness": sweetness, "syrup": chosen.get("syrup") or "None", "extras": extras}
    return tidy_order(data, menu)


def tidy_order(data: dict, menu: dict) -> dict:
    """Apply menu rules (e.g. espresso is only served hot) and lay the order out for the card."""
    drink = _drink(menu, data["drink"])
    note = None
    if data.get("temperature") not in drink["temps"]:
        note = f"{drink['name']} is only served {drink['temps'][0].lower()}, so I changed that."
        data["temperature"] = drink["temps"][0]
    order = {
        "Drink": drink["name"],
        "Temperature": data["temperature"],
        "Size": data["size"],
        "Shots": data["shots"],
        "Roast": data["roast"],
        "Milk": data["milk"],
        "Sweetness": data["sweetness"],
        "Syrup": data["syrup"],
        "Extras": data["extras"],
    }
    if note:
        order["Note"] = note
    return order


# ---------------------------------------------------------------------------
# Talking to Ollama
# ---------------------------------------------------------------------------
def clean_user_input(text: str) -> str:
    """Trim the customer's message and reject empty or overly long input."""
    text = (text or "").strip()
    if not text:
        raise BotError("Please type a message first.")
    if len(text) > MAX_INPUT_CHARS:
        raise BotError(f"That message is a bit long. Please keep it under {MAX_INPUT_CHARS} characters.")
    return text


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> reasoning that some models (e.g. qwen3) add before the answer."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:  # opening tag was missing
        text = text.split("</think>", 1)[1]
    return text.strip()


def _open_chat_request(payload: dict) -> requests.Response:
    """POST to Ollama's /api/chat and turn connection/HTTP problems into BotError."""
    try:
        resp = requests.post(f"{OLLAMA_HOST}/api/chat", json=payload,
                             stream=payload.get("stream", False), timeout=REQUEST_TIMEOUT)
    except requests.exceptions.ConnectionError:
        raise BotError("The ordering assistant is offline: Ollama isn't running. "
                       "Please start the Ollama app (or run `ollama serve`) and try again.")
    except requests.exceptions.Timeout:
        raise BotError("The assistant took too long to answer. Please try again.")
    if resp.status_code == 404:
        model = payload["model"]
        raise BotError(f"The AI model '{model}' isn't installed. "
                       f"Run `ollama pull {model}` and try again.")
    if resp.status_code != 200:
        raise BotError(f"The AI service returned an error (HTTP {resp.status_code}). Please try again.")
    return resp
