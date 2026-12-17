# ☕ Brew Buddy: Coffee Ordering Assistant

Brew Buddy is a chat assistant for a custom-order café. It guides customers who don't know coffee terms from "I like something sweet and cold" to a complete, valid drink order. It is built for café customers ordering from a phone app or a self-order kiosk, and runs fully offline on a local AI model (Ollama).

## Problem Statement

Cafés that let you customise everything (roast, shots, milk, sweetness, syrups) are confusing for people who don't know what a flat white or a cortado is, so they either hold up the queue asking staff or play it safe and order something they don't enjoy. Brew Buddy asks simple questions about taste, recommends drinks from the menu with a reason, and produces a clear order ticket, so customers get a drink they like and staff get an unambiguous order. Running the model locally means no API costs, no customer data leaving the café, and it still works when the internet is down.

## Technology Stack

- **Language:** Python 3.10+ (tested on 3.15)
- **AI:** [Ollama](https://ollama.com) running locally, REST API at `http://localhost:11434`
  - `qwen2.5:3b`: chat model (fast replies, about 3 s)
  - `qwen3:4b`: check model (off-topic guardrail and order extraction, more accurate)
- **Libraries:** `streamlit` (chat UI), `requests` (HTTP calls to Ollama), `python-dotenv` (settings)

**How it works**

```
Customer types ──► Topic guardrail (qwen3:4b, JSON yes/no)
                      │ off-topic ──► fixed "I can only help you order a drink" reply
                      ▼ on-topic
                   Flavour matcher (Python): customer's words ("fruity", "iced",
                   "not too strong") scored against flavour tags in menu.json ──► top matches
                      ▼
                   Chat (qwen2.5:3b + SYSTEM_PROMPT + BEST MATCHES) ──► 2–3 suggestions
                      ▼
                   Reply check (Python): only matched drinks/syrups? ── no ──► one retry,
                      │                                     then a list written from menu.json
                      ▼
                   Reply shown to the customer
                      │
"I'm ready to order" ─► Order extraction (qwen3:4b + JSON schema built from menu.json)
                      ▼
                   Python checks the menu rules ──► order card ──► "Send to barista"
```

| File | Purpose |
|---|---|
| `app.py` | Streamlit chat screen (phone or kiosk) |
| `coffee_bot.py` | Prompts (`SYSTEM_PROMPT`, `ORDER_EXTRACTION_PROMPT`, `TOPIC_GUARD_PROMPT`), flavour matcher (`TASTE_KEYWORDS`, `find_matches`), reply checks, Ollama calls, error handling |
| `menu.json` | Drinks with flavour tags (fruity, chocolatey, nutty…), syrups and options. Edit this to change the menu; the prompts, matcher and validation update automatically |

**Why a Python flavour matcher?** In early testing the 3B model recommended "Cold Brew with vanilla" as *fruity* and then defended it. Small models don't reliably know taste profiles, so the menu now stores each drink's flavours, Python picks the drinks that match the customer's words, and the model's job is only to explain them in friendly language. Any reply that names a drink or syrup outside those matches is retried or replaced.
| `research_notes.md` | Coffee research (taste profiles, popular drinks) behind the prompt design |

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

**Example 1: a customer who only knows what flavours they like**

> **Customer:** i am thinking of something fruity, sweet and icy cold
> **Brew Buddy:** Great choice! Here are 3 fruity, sweet, and icy cold drinks you might like:
> 1. Iced Espresso Tonic with Raspberry syrup: Fizzy, citrusy, and refreshing with a hint of raspberry sweetness.
> 2. Iced Mocha with Raspberry syrup: Sweet and dessert-like with a creamy, fruity twist.
> 3. Iced Pour Over with Raspberry syrup: Light and clean with berry and citrus notes, perfect for a fruity treat.
>
> **Customer:** ohh, that actually sounds good, are there other drinks with similar taste?
> **Brew Buddy:** Here are a few more (sweet, fruity):
> 1. **Peach Iced Tea**: black tea shaken with peach and ice: sweet, juicy and refreshing, no coffee
> 2. **Iced Spanish Latte with Raspberry syrup**: a latte sweetened with condensed milk (dairy): rich, creamy, caramel-like and sweet
>
> **Customer:** something chocolatey instead
> **Brew Buddy:** Here are drinks that match what you like (chocolatey): 1. Iced Mocha · 2. Iced Cold Brew · 3. Iced Hot Chocolate
> **Customer:** the second one please *(taps "I'm ready to order")*
>
> 🧾 **Order card:** Drink: Cold Brew · Temperature: Iced · Size: Regular · Shots: Double · Roast: Medium · Sweetness: Normal

**Example 2: a customer who knows what they want**

> **Customer:** Large iced oat flat white, extra shot, no sugar.
> **Brew Buddy:** Great choice! A Large iced Flat White with an extra shot of espresso, no sugar, and Oat milk. Tap "I'm ready to order" to proceed.
>
> 🧾 **Order card:** Drink: Flat White · Temperature: Iced · Size: Large · Shots: Extra shot · Roast: Medium · Milk: Oat · Sweetness: None

**Example 3: guardrails and error handling**

| Input / situation | What happens |
|---|---|
| "Write me a python function to sort a list" | Blocked by the topic guardrail: *"Sorry, I can only help you order a drink ☕ Are you in the mood for something hot or iced?"* |
| "Can I get a bubble tea?" | *"Sorry, we don't have bubble tea. If you like sweet and milky, an iced Chai Latte or iced Spanish Latte is close."* |
| "One iced espresso please" | The order card shows Hot, with the note *"Espresso is only served hot, so I changed that."* |
| Ollama is not running | *"The ordering assistant is offline: Ollama isn't running. Please start the Ollama app (or run `ollama serve`) and try again."* |
| Model not downloaded | *"The AI model 'qwen3:4b' isn't installed. Run `ollama pull qwen3:4b` and try again."* |
| Empty or very long message | Not sent to the model; the customer is asked to type a message under 500 characters. |

## Known Limitations

- **Small local models are not always consistent.** Recommendations are checked, but explanations and confirmations are not fully checked: the chat model may still word a taste loosely or agree to something like an "iced espresso". The order card is checked against `menu.json`, and the customer can tap **Change something**.
- **The flavour matcher is keyword-based.** It understands common words ("fruity", "berry", "not too strong", "iced") but not every way of describing taste (e.g. "something like a strawberry milkshake").
- **Speed depends on the laptop.** Each message takes about 5–6 s on a CPU-only laptop (guardrail plus reply), up to about 10 s when a reply has to be retried, and the first message after starting can take up to a minute while Ollama loads the models.
- One drink per order, English only, and no real payment or connection to a café's ordering system.

## Future Improvements

- **Multiple drinks per order and a real "send"**: save confirmed orders to a file or database that a barista screen can display.
- **Remember regulars**: let a returning customer say "my usual" by storing past orders (with their permission), and add voice input for the kiosk.
