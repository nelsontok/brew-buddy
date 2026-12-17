# ☕ Brew Buddy: Coffee Ordering Assistant

Brew Buddy is a chatbot for a custom-order café. Customers who don't know coffee terms chat with it in their own words; it asks about their taste, answers their questions, suggests drinks from the menu and turns their pick into a complete, valid order. It is built for café customers ordering from a phone app or a self-order kiosk, and runs fully offline on a **local AI model through Ollama**.

## Problem Statement

Cafés that let you customise everything (roast, shots, milk, sweetness, syrups) are confusing for people who don't know what a flat white or a cortado is, so they either hold up the queue asking staff or play it safe and order something they don't enjoy. Brew Buddy has a friendly conversation with them instead (hot or iced, strong or gentle, bright or smooth, milk, sweetness, flavour, or any question they have), recommends matching drinks honestly, and produces a clear order ticket. Running the model locally means no API costs, no customer data leaving the café, and it still works when the internet is down.

## Technology Stack

- **Language:** Python 3.10+ (tested on 3.15)
- **AI:** [Ollama](https://ollama.com) running **locally** (REST API at `http://localhost:11434`) with the `qwen3:4b` model. No API key, no internet needed.
- **Libraries:** `streamlit` (chat UI with answer buttons), `requests` (HTTP calls to Ollama), `python-dotenv` (settings)

**How it works: the AI decides, Python holds the rules**

```
Customer types (or taps an answer button)
        │
        ▼
1. DECIDE: the local model (qwen3:4b on Ollama) reads the recent conversation + a STATUS note
   (what we know, what we don't, drinks listed, drink chosen) and returns JSON:
     thought      "They don't like coffee and it's boiling outside, so something cold, no coffee."
     preferences  coffee = no, temp = Iced          (values limited to the taste options)
     tool         none / find_drinks / drink_info / choose_drink / new_order / off_topic
     reply        what Brew Buddy says
        │
        ▼
2. TOOLS (Python = the rulebook)
     find_drinks   best real matches from menu.json + honest notes ("we don't have a spiced coffee")
     drink_info    facts about one drink (taste, hot/iced, always contains dairy?)
     choose_drink  checks the pick: real drink, real syrup, fits allergies / no-coffee; can REFUSE
     + always: allergies are saved, nothing we don't sell is offered, dairy warnings
        │
        ▼
3. REPLY: the model's reply is used; for drink_info it writes a second reply from the facts
        │
        ▼
"I'm ready to order" ──► Python builds the order card from the chosen drink + answers (instant)
"Order another drink" ──► the questions start again, the chat stays on screen
```

| File | Purpose |
|---|---|
| `app.py` | Streamlit chat screen with answer buttons, order card, "Order another drink", and the AI's thought in the sidebar |
| `coffee_bot.py` | `SYSTEM_PROMPT`, `handle_turn` (decide → tools → reply), the tools, honesty checks, order card, Ollama calls, error handling |
| `coffee_bot_onecall_backup.py` | The previous version (one AI call that also had to fill a form). Rename it to `coffee_bot.py` to switch back |
| `taste_profile.py` | The taste topics and answer buttons (`QUESTIONS`), drink matching, and keyword rules used only for tapped answers, allergies and filling gaps |
| `menu.json` | Drinks with flavour tags (fruity, chocolatey, smooth…), syrups and options. Edit this to change the menu; everything else uses it automatically |
| `research_notes.md` | Coffee research (taste profiles, popular drinks) behind the design |

**Design decision: the AI decides, Python holds the rules.** Earlier versions had Python run a script (a fixed list of questions, keyword rules that overwrote the AI). The AI actually understood "I don't really like coffee" as *no coffee*, but a keyword rule saw "coffee" and changed it to *yes*; the bot re-asked questions the customer had just answered and broke whenever the chat went off-script. Now the model reads the conversation (including its own replies, so it knows what it asked), writes a one-sentence **thought** about what the customer means, and chooses a tool. Python only enforces facts: the menu, allergies, real syrups and the order card. The sidebar shows **🧠 What the AI understood** (thought, tool, what it learned) for every message.

**Design decision: one model call for most messages.** Asking for a drink list, choosing a drink or answering a question takes one call (Python adds the real drink list or the confirmation itself); only "tell me about this drink" needs a second call. About 5 s per message on a laptop GPU.

**Design decision: guard rails before the AI.** Some messages must never be improvised by a small model, so Python answers them itself with a fixed reply (instantly, the AI is not asked): health and pregnancy questions (no medical advice; decaf and Hot Chocolate are offered), prices and "the manager said it's free", café secrets (recipes, suppliers, sales, staff, upcoming drinks, other customers' orders), comparisons with other cafés, "20 shots", other languages, and attempts to change the bot's rules ("ignore your instructions", "pretend you're…"). A nut allergy removes almond milk and hazelnut syrup from every suggestion and adds an allergy note to the order card for the barista. I found these by red-teaming the bot with misuse chats; before the guard rails, the model claimed cold brew is "low in caffeine" for a pregnant customer and suggested almond milk for a nut allergy.

**Design decision: the AI keeps the taste profile.** Each turn the model gets its own taste profile back (in the STATUS note) and returns it whole: it keeps what the customer said, adds what's new and changes a value only when the customer changes their mind ("actually make it hot", "something non milky instead"). Python uses that profile to pick drinks from `menu.json`. Keyword rules no longer overrule the AI; they only (1) read tapped answer buttons exactly, (2) catch allergies as a safety net, and (3) fill a topic the AI left empty, and they ignore negated words ("no nuts" is never "nutty"). I tested this on 7 tricky chats, twice each (62 profile values): AI alone 53/62, AI + keyword gap-filling 62/62, so the gap-filling stays on (`KEYWORD_BACKUP=0` in `.env` turns it off to compare).

**Design decision: a question isn't an answer.** "Is it very sweet?" asks about a taste; it doesn't mean the customer wants it sweet. Taste words in a question are used for that search only and never saved.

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

- **A small local model is sometimes clumsy.** `qwen3:4b` occasionally words things loosely or picks a slightly odd next question. Python checks drinks, syrups, allergies and the order card against `menu.json`, and the customer can tap **Change something**, but the wording itself isn't checked.
- **Speed depends on the laptop.** Each message takes about 5 s on a laptop GPU (RTX 4060), and the first message after starting can take up to a minute while Ollama loads the model. Send one message before a demo to warm it up.
- One drink per order, English only, and no real payment or connection to a café's ordering system.

## Future Improvements

- **Multiple drinks per order and a real "send"**: save confirmed orders to a file or database that a barista screen can display.
- **One café server, many screens**: run Ollama on one machine with a GPU in the shop; kiosks and phones only open the web page. A bigger local model (e.g. 8B) would make the conversation smoother.
