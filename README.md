# ☕ Brew Buddy: Coffee Ordering Assistant

Brew Buddy is a chat assistant for a custom-order café. It asks customers who don't know coffee terms a few simple questions about taste, then suggests drinks from the menu and turns their pick into a complete, valid order. It is built for café customers ordering from a phone app or a self-order kiosk, and runs fully offline on a local AI model (Ollama).

## Problem Statement

Cafés that let you customise everything (roast, shots, milk, sweetness, syrups) are confusing for people who don't know what a flat white or a cortado is, so they either hold up the queue asking staff or play it safe and order something they don't enjoy. Brew Buddy guides them with quick questions they can answer in one word or one tap (hot or iced, strong or gentle, bright or smooth, milk, sweetness, flavour), recommends matching drinks, and produces a clear order ticket. Running the model locally means no API costs, no customer data leaving the café, and it still works when the internet is down.

## Technology Stack

- **Language:** Python 3.10+ (tested on 3.15)
- **AI:** [Ollama](https://ollama.com) running locally, REST API at `http://localhost:11434`
  - `qwen2.5:3b`: chat model (fast, friendly replies)
  - `qwen3:4b`: check model (the understanding step and order extraction, more accurate)
- **Libraries:** `streamlit` (chat UI with answer buttons), `requests` (HTTP calls to Ollama), `python-dotenv` (settings)

**How it works**

```
Customer types ──► UNDERSTANDING STEP (qwen3:4b + UNDERSTAND_PROMPT, JSON limited to menu values)
                    decides what they mean: intent (answer / question / pick / more options /
                    full order / off-topic) + answers ("boiling outside" -> iced, "didn't sleep" -> strong)
                    Python checks it: exact keywords win, earlier answers are protected,
                    list numbers and drink names are resolved by Python
Customer taps a button ──► meaning is already known (no AI call)
                                        │ off-topic ──► "I can only help you order a drink" + the question again
                                        ▼
            Taste profile (Python): stores the answers and picks the next unanswered question:
            hot/iced → coffee? → strong/bitter? → bright/smooth (acidity)? → milk? → sweetness? → flavour?
                                        │
              ┌─────────── questions left ───────────┐            all answered
              ▼                                       │                 ▼
  Chat model (qwen2.5:3b + SYSTEM_PROMPT)             │   Python scores every drink's flavour tags in
  writes a short reaction or answers "what is         │   menu.json against the profile ──► numbered list
  acidity?"; Python adds the next question            │   of the top 3 (ask for "more" to see 4, 5, 6)
  and its answer buttons                              │                 ▼
                                                      │   "the second one" / a drink's name ──► chat model
                                                      │   confirms that exact drink
                                                      │                 ▼
                       "I'm ready to order" ──► Order extraction (qwen3:4b + JSON schema built from
                                                menu.json) ──► Python checks menu rules ──► order card
```

| File | Purpose |
|---|---|
| `app.py` | Streamlit chat screen with answer buttons (phone or kiosk) |
| `coffee_bot.py` | Prompts (`SYSTEM_PROMPT`, `UNDERSTAND_PROMPT`, `ORDER_EXTRACTION_PROMPT`), `understand_message` + `check_meaning` (the understanding step), `handle_turn` (one conversation turn), Ollama calls, error handling |
| `taste_profile.py` | The questions and answer buttons (`QUESTIONS`), reading answers into a taste profile, and matching drinks to it |
| `menu.json` | Drinks with flavour tags (fruity, chocolatey, smooth…), syrups and options. Edit this to change the menu; questions, matching and validation use it automatically |
| `research_notes.md` | Coffee research (taste profiles, popular drinks) behind the design |

**Design decision: Python runs the conversation, the AI does the talking.** In early tests the 3B model forgot what it had already asked (it answered "i want cold" with "hot or iced?"), looped on one-word answers, and described Cold Brew as "chocolatey" or "fruity". So the facts live in data (`menu.json` flavour tags), Python keeps track of the answers and decides the next question and which drinks match, and the model writes the friendly reactions, explains coffee words, and confirms the customer's pick. The final order is written by the model into a JSON schema whose allowed values come from the menu, then checked by Python.

**Design decision: the AI decides what the customer means before replying.** Keyword rules alone can't understand "it's boiling outside" or "I didn't sleep at all", so every typed message first goes through an understanding step: the check model reads it with the context (the question just asked, what we already know, the drinks just listed) and returns its decision as JSON whose values are limited to the menu and the question options. In testing it got 12 of 15 brand-new phrasings right and caught every off-topic message. Where the 4B model was unreliable (it once read "hazelnut" as chocolate, and "the second one" as a drink that wasn't listed), Python checks the decision: exact keywords win when they match, earlier answers can't be silently changed, and list numbers and drink names are resolved by Python. The sidebar shows **🧠 What the AI understood** for every message.

## Setup Instructions

1. **Install Ollama** from <https://ollama.com/download> and make sure it is running (the Ollama app is open, or run `ollama serve`).
2. **Download the two models** (about 4.5 GB in total, one time only):
   ```
   ollama pull qwen2.5:3b
   ollama pull qwen3:4b
   ```
3. **Clone the repository** and open a terminal in the project folder:
   ```
   git clone https://github.com/nelsontok/brew-buddy.git
   cd brew-buddy
   ```
4. **Create a virtual environment and install dependencies:**
   - Windows: `py -m venv .venv` then `.venv\Scripts\activate`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
   ```
   pip install -r requirements.txt
   ```
5. **(Optional) Settings:** copy `.env.example` to `.env` to change the Ollama address or models. No API key is needed; the defaults work without a `.env` file.
6. **Run the app:**
   ```
   streamlit run app.py
   ```
   Your browser opens at <http://localhost:8501>. To try it on a phone on the same Wi-Fi, open the "Network URL" that Streamlit prints.

## Usage Examples

**Example 1: a first-time customer answering in one word at a time**

> **Brew Buddy:** *(welcome guide listing the questions)* First up: would you like something hot or iced? `[Hot] [Iced] [I already know what I want]`
> **Customer:** i want cold
> **Brew Buddy:** Got it, a cold drink sounds perfect. **Are you after a coffee, or something without coffee, like tea or chocolate?**
> **Customer:** coffee → **medium** → **smooth** → **milk** → **a little** → **chocolate** *(one question each, with a short reaction every time)*
> **Brew Buddy:** Thanks! Based on what you told me (iced, a coffee, balanced strength, smooth and mellow, creamy with milk, a little sweet, chocolate), here are my top picks:
> 1. **Iced Mocha**: a latte with chocolate: sweet and dessert-like
> 2. **Iced Spanish Latte**: a latte sweetened with condensed milk (dairy): rich, creamy, caramel-like and sweet
> 3. **Iced Flat White with Vanilla syrup**: double espresso with silky milk: coffee-forward, velvety, nutty
>
> **Customer:** the first one
> **Brew Buddy:** Great choice: **Iced Mocha**! Tap **I'm ready to order** if that's right.
>
> 🧾 **Order card:** Drink: Mocha · Temperature: Iced · Size: Regular · Shots: Double · Roast: Medium · Milk: Full cream · Sweetness: Less sweet

**Example 2: a customer who knows what they want**

> **Customer:** Large iced oat flat white, extra shot, no sugar
> **Brew Buddy:** Large iced oat flat white, extra shot, no sugar. Tap "I'm ready to order" if this is correct.
>
> 🧾 **Order card:** Drink: Flat White · Temperature: Iced · Size: Large · Shots: Extra shot · Roast: Medium · Milk: Oat · Sweetness: None

**Example 3: questions, guardrails and error handling**

| Input / situation | What happens |
|---|---|
| "what does acidity mean?" (in the middle of the questions) | *"Acidity refers to the tangy or sour taste in coffee…"* then the same question again. It is not counted as an answer. |
| "any other options?" (after the list) | Python adds drinks 4, 5, 6 to the list, so "the fourth one" still works |
| "Write me a python function to sort a list" | Blocked by the topic guardrail: *"Sorry, I can only help you order a drink ☕ Would you like something hot or iced?"* |
| "Can I get a bubble tea?" | *"I understand, bubble tea isn't available here."* and the next question |
| "One iced espresso please" | The order card shows Hot, with the note *"Espresso is only served hot, so I changed that."* |
| Ollama is not running | *"The ordering assistant is offline: Ollama isn't running. Please start the Ollama app (or run `ollama serve`) and try again."* |
| Model not downloaded | *"The AI model 'qwen3:4b' isn't installed. Run `ollama pull qwen3:4b` and try again."* |
| Empty or very long message | Not sent to the model; the customer is asked to type a message under 500 characters. |

## Known Limitations

- **The understanding step is a small 4B model, so it is sometimes wrong.** In testing it misread about 1 in 5 new phrasings on its own (e.g. "dairy makes me sick" as "no milk"); the Python checks fix the common cases, but an unusual description can still be misread. The sidebar shows what it understood, and the customer can correct it by typing again.
- **Small local models are not always consistent.** The model's reactions are sometimes a little generic, and it may agree to something like an "iced espresso"; the order card is checked against `menu.json` and the customer can tap **Change something**.
- **Speed depends on the laptop.** A typed answer takes about 6 s on a CPU-only laptop (understanding step plus reaction), a tapped answer about 2–3 s, and the first message after starting can take up to a minute while Ollama loads the models.
- One drink per order, English only, and no real payment or connection to a café's ordering system.

## Future Improvements

- **Multiple drinks per order and a real "send"**: save confirmed orders to a file or database that a barista screen can display.
- **Remember regulars**: let a returning customer say "my usual" by storing past orders (with their permission), and add voice input for the kiosk.
