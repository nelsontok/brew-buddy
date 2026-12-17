# ☕ Brew Buddy: Coffee Ordering Assistant

Brew Buddy is a chatbot for a custom-order café. Customers who don't know coffee terms chat with it in their own words; it asks about their taste, answers their questions, suggests drinks from the menu and turns their pick into a complete, valid order. It is built for café customers ordering from a phone app or a self-order kiosk, and runs fully offline on a **local AI model through Ollama**.

## Problem Statement

Cafés that let you customise everything (roast, shots, milk, sweetness, syrups) are confusing for people who don't know what a flat white or a cortado is, so they either hold up the queue asking staff or play it safe and order something they don't enjoy. Brew Buddy has a friendly conversation with them instead (hot or iced, strong or gentle, bright or smooth, milk, sweetness, flavour, or any question they have), recommends matching drinks honestly, and produces a clear order ticket. Running the model locally means no API costs, no customer data leaving the café, and it still works when the internet is down.

## Technology Stack

- **Language:** Python 3.10+ (tested on 3.15)
- **AI:** [Ollama](https://ollama.com) running **locally** (REST API at `http://localhost:11434`) with the `qwen3:4b` model. No API key, no internet needed.
- **Libraries:** `streamlit` (chat UI with answer buttons), `requests` (HTTP calls to Ollama), `python-dotenv` (settings)

**How it works: one local AI call per message**

```
Customer types (or taps an answer button)
        │
        ▼
Python builds a NOTE from taste_profile.py + menu.json:
  KNOWN SO FAR · STILL TO ASK · BEST MATCHES on the menu · facts about what they just said
  (e.g. which drinks really are bright/tangy, which always contain dairy) · drinks listed last
        │
        ▼
ONE call to the local model (qwen3:4b, SYSTEM_PROMPT + NOTE + the customer's message)
returns JSON limited to menu values:
  { learned: taste answers, action: ask / suggest / pick / off_topic / new_order,
    suggested: drinks, picked: drink, reply: what Brew Buddy says }
        │
        ▼
Python keeps it honest: stores the answers (double-checked with keyword rules), checks every
drink and syrup against menu.json, adds allergy warnings, tracks the numbered list
("the second one") and the chosen drink, and adds the next question if the reply forgot it
        │
        ▼
"I'm ready to order" ──► Python builds the order card from the chosen drink + answers (instant)
"Order another drink" ──► the questions start again, the chat stays on screen
```

| File | Purpose |
|---|---|
| `app.py` | Streamlit chat screen with answer buttons, order card and "Order another drink" (phone or kiosk) |
| `coffee_bot.py` | `SYSTEM_PROMPT`, `handle_turn` (one turn = one AI call), the NOTE for the model, honesty checks, order card, Ollama calls, error handling |
| `taste_profile.py` | The taste topics and answer buttons (`QUESTIONS`), keyword rules that double-check the AI, and matching drinks to the taste profile |
| `menu.json` | Drinks with flavour tags (fruity, chocolatey, smooth…), syrups and options. Edit this to change the menu; everything else uses it automatically |
| `research_notes.md` | Coffee research (taste profiles, popular drinks) behind the design |

**Design decision: one AI call per message, grounded by Python.** Earlier versions let Python run a fixed question flow with the AI only filling in sentences; it felt like a form, looped on unexpected messages ("what drinks do you have?") and needed two AI calls per message. Now the local model holds the conversation itself (it answers questions, reacts, asks the next thing and suggests drinks) while Python gives it the facts each turn and checks its JSON answer against the menu. The sidebar shows **🧠 What the AI understood** for every message.

**Design decision: the model never sees its own old replies.** The 4B model kept copying earlier replies word for word. It now gets the customer's recent messages plus Python's NOTE (what we know, what was listed), which stopped the repetition and made replies faster (about 4–5 s instead of 6–8 s).

**Design decision: honesty comes from data, not the model.** Drink tastes, "nothing on our menu is truly sour", "the Spanish Latte and Affogato always contain dairy" and the final order card all come from `menu.json` and Python, so the small model can't invent them.

## Setup Instructions

1. **Install Ollama** from <https://ollama.com/download> and make sure it is running (the Ollama app is open, or run `ollama serve`).
2. **Download the model** (about 2.5 GB, one time only):
   ```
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
5. **(Optional) Settings:** copy `.env.example` to `.env` to change the Ollama address or model. No API key is needed; the defaults work without a `.env` file.
6. **Run the app:**
   ```
   streamlit run app.py
   ```
   Your browser opens at <http://localhost:8501>. To try it on a phone on the same Wi-Fi, open the "Network URL" that Streamlit prints.

## Usage Examples

**Example 1: chatting in your own words**

> **Customer:** it's so hot today and I'm tired, I want a coffee with milk
> **Brew Buddy:** I see! You want a cool coffee with milk today. Let's pick a smooth, mild one that's easy to drink. What about a Latte (mild, creamy) or Cold Brew (smooth, refreshing)? Which one feels best?
> **Customer:** smooth please, a little sweet, I love hazelnut
> **Brew Buddy:** Smooth and sweet with hazelnut? Let's try **Iced Flat White with Hazelnut syrup**: double espresso with silky milk, nutty and smooth. Ready to order?
> **Customer:** yes please, make it large
> **Brew Buddy:** Great! I'll make a large Iced Flat White with Hazelnut syrup — smooth, nutty, and sweet. Tap "I'm ready to order" to finish!
>
> 🧾 **Order card:** Drink: Flat White · Temperature: Iced · Size: Large · Shots: Double · Roast: Dark · Milk: Full cream · Sweetness: Less sweet · Syrup: Hazelnut

**Example 2: asking questions along the way**

> **Customer:** what about something sour?
> **Brew Buddy:** We don't have truly sour drinks — but our **Espresso Tonic** and **Pour Over** are the tangiest! They're fizzy and citrusy. Which one sounds better?
> **Customer:** I'm lactose intolerant
> **Brew Buddy:** For lactose intolerant, we can make most milk drinks with oat, soy, or almond milk. Spanish Latte and Affogato always have dairy… ⚠️ *(a dairy warning from the menu data is added)*

**Example 3: guardrails and error handling**

| Input / situation | What happens |
|---|---|
| "help what is 3 + 7" | *"Sorry, I can only help you order a drink ☕ Would you like something hot or iced?"* |
| "what drinks do you have?" | It lists drinks straight away instead of insisting on the questions |
| "cold, coffee, gentle, smooth, milk, sweet" (everything at once) | All six answers are understood; it asks only the one still missing (favourite flavour) |
| "can I order another drink?" / **Order another drink** button | The questions start again from hot or iced; the chat stays on screen |
| "One iced espresso please" | The order card shows Hot, with the note *"Espresso is only served hot, so I changed that."* |
| Ollama is not running | *"The ordering assistant is offline: Ollama isn't running. Please start the Ollama app (or run `ollama serve`) and try again."* |
| Model not downloaded | *"The AI model 'qwen3:4b' isn't installed. Run `ollama pull qwen3:4b` and try again."* |
| Empty or very long message | Not sent to the model; the customer is asked to type a message under 500 characters. |

## Known Limitations

- **A small local model is sometimes clumsy.** `qwen3:4b` occasionally describes a drink loosely (e.g. calling the Mocha "caramel") or skips a question. Python checks drinks, syrups, allergies and the order card against `menu.json`, and the customer can tap **Change something**, but the wording itself isn't checked.
- **Speed depends on the laptop.** Each message takes about 4–5 s on a CPU-only laptop, and the first message after starting can take up to a minute while Ollama loads the model. Send one message before a demo to warm it up.
- One drink per order, English only, and no real payment or connection to a café's ordering system.

## Future Improvements

- **Multiple drinks per order and a real "send"**: save confirmed orders to a file or database that a barista screen can display.
- **A bigger local model on a GPU** (e.g. an 8B model) for smoother, more accurate conversation, plus voice input for the kiosk.
