# Capstone Research Notes: Coffee Ordering Guide Chatbot (Ollama)

> Working notes for the Day 10 capstone. Idea: a local LLM (Ollama) chatbot that guides
> customers at a custom-order coffee café who don't know how to order, asking about taste
> preferences and turning their answers into a clear drink order.

---

## 0. Decisions (17 Dec 2026)

- **Interface:** a chat screen only (Streamlit), usable from a phone app or an in-store kiosk.
- **Café and menu:** made up, general café (not Singapore-specific); the menu lives in `menu.json`.
- **No prices**, **English only**.
- **Models:** `qwen2.5:3b` for the chat (about 3 s per reply). `qwen3:4b` for the off-topic check
  and order extraction: in testing it got 22/22 topic checks and every order right, where 3b
  blocked 5 valid messages and got the flat-white order wrong.
- **Two-step design:** the chat model only talks; when the customer taps "I'm ready to order",
  a separate call with an Ollama JSON schema (allowed values taken from `menu.json`) writes the
  order, and Python enforces menu rules (e.g. espresso is hot only). The first version had the
  chat model write the order itself, and it wrote orders before the customer confirmed and made
  up drink names, which is why this changed.
- **Flavour matching (added after testing):** the 3B model called cold brew with vanilla "fruity".
  Each drink in `menu.json` now has flavour tags (section 2.1's vocabulary), the menu gained real
  fruity options (Espresso Tonic, Peach Iced Tea, iced Pour Over, Raspberry and Orange syrups),
  and Python scores drinks against the customer's words and gives the model the top matches to
  explain. The bot suggests 2–3 drinks at a time; replies that name unmatched drinks or syrups
  are retried once, then replaced with a list built from the menu.
- **Guided questions (added after testing one-word answers):** the chat model answered "i want
  cold" with "hot or iced?", looped on "cold", and called Cold Brew "chocolatey". Python
  (`taste_profile.py`) now keeps a taste profile and asks seven short questions with answer
  buttons: hot/iced, coffee or not, strength/bitterness, acidity (bright or smooth), milk,
  sweetness, flavour. The model only writes a reaction to each answer; Python writes the drink
  list and tracks which one the customer picks. Cold Brew is tagged smooth and mellow, not chocolatey.
- Kopi lingo (section 3.4) was left out to keep the café general; it could come back as a future idea.

---

## 1. How this maps to the capstone requirements

| Requirement (PDF §3.1 / §6) | How this project meets it |
|---|---|
| Integrate an AI API / local model | Ollama on `http://localhost:11434` (same as Day 5). No API key needed. |
| Accept user input | Customer types what they like ("something sweet and cold, not too strong"). |
| Specific purpose | Guides a customer from vague taste → a concrete, valid café order. Not a general chatbot. |
| Designed system prompt (named constant at top of file) | `SYSTEM_PROMPT` = barista persona + menu + question flow + rules. |
| Error handling | Ollama not running, model not pulled, timeout, empty reply, off-menu request. |
| Runs from README | `ollama pull <model>` → `pip install -r requirements.txt` → `streamlit run app.py` (or `python main.py`). |
| `.env.example` | No key needed, but can hold `OLLAMA_HOST` and `OLLAMA_MODEL` so it's still configurable. |

**Already on this laptop (checked 17 Dec 2026):**
- Ollama 0.40.21 installed, with `qwen2.5:0.5b`, `qwen2.5:1.5b`, `qwen2.5:3b`, `qwen3:4b`, `nomic-embed-text`.
- Day 5 venv uses Python 3.15 with `requests` + `streamlit`. Plain `python` isn't on PATH, so the README should say to use the venv (`.venv\Scripts\python.exe`) or `py`.
- Model suggestion: `qwen2.5:3b` (fast, follows instructions well enough) or `qwen3:4b` (better quality; turn off its "thinking" output with `"think": false` in the API call, or it will be slow and show its reasoning).

---

## 2. Coffee taste profile: the vocabulary customers don't know

Most customers can't say "I want a lower-acidity, full-bodied drink". They *can* say "I don't like sour" or "I like it creamy". The bot's job is to translate plain words into these attributes.

### 2.1 The five things that make coffee taste the way it does

| Attribute | What it means | What customers actually say | Controlled by |
|---|---|---|---|
| **Acidity** | Bright, tangy, fruity "zing" (good acidity ≠ sour) | "fruity", "sour", "sharp", "tea-like" | Bean origin, lighter roast |
| **Bitterness** | Roasty, dark-chocolate, burnt edge | "strong", "bitter", "kopi-like", "harsh" | Darker roast, more espresso, less milk |
| **Sweetness** | Natural caramel/sugar sweetness + added sugar/syrup | "sweet", "not too sweet", "kosong" | Roast (medium = most natural sweetness), syrups, condensed milk |
| **Body** | Weight/texture in the mouth | "thick", "creamy", "watery", "light" | Milk type and amount, brewing method |
| **Strength** | Coffee intensity / caffeine | "strong", "weak", "need to wake up" | Number of espresso shots, coffee-to-milk ratio |

Flavour notes (from the SCA Coffee Taster's Flavor Wheel, which runs from basic tastes in the centre to specific aromas outside): **fruity, floral, nutty/cocoa, sweet/caramel, roasted, spicy**. For a café menu, three bean choices usually cover it:

| Roast | Typical flavour | Good for |
|---|---|---|
| Light | Fruity, floral, bright acidity, light body | Black coffee lovers, pour-over, "tea-like" |
| Medium | Balanced, caramel, nutty, chocolate | The safe default, most milk drinks |
| Dark | Bold, bitter-sweet, smoky, low acidity | People who say "strong", kopi drinkers, iced drinks with lots of milk |

### 2.2 Milk changes everything

| Milk | Taste/texture effect | Notes |
|---|---|---|
| Full cream | Creamy, sweet, best foam | Default for most cafés |
| Low fat / skim | Lighter, coffee tastes stronger | |
| Oat | Creamy, slightly sweet/cereal, foams well | Most popular plant milk; some Singapore chains made it the default |
| Soy | Nutty, can curdle with acidic coffee | |
| Almond | Thin, nutty, slight bitterness | Tree-nut allergen |
| Condensed / evaporated | Very sweet / rich | Kopi-style drinks |

---

## 3. Popular drinks (what the menu should include)

Espresso-based drinks are the most ordered café category; a Straits Times survey (Dec 2025) found lattes/Americanos were 25% of coffee drunk in Singapore, ahead of kopi and instant (17% each). Iced drinks are now a normal habit, not a seasonal one.

### 3.1 Core espresso menu (ratios are typical, cafés vary)

| Drink | Build | Taste profile | Strength | Sweet? |
|---|---|---|---|---|
| Espresso | 1–2 shots, ~30–40 ml | Intense, concentrated | ★★★★★ | No |
| Long Black / Americano | Espresso + hot water | Clean, bold, black | ★★★★ | No |
| Macchiato | Espresso + a dash of foam | Strong with a softened edge | ★★★★ | No |
| Cortado / Piccolo | Espresso + equal-ish warm milk (small) | Strong but smooth | ★★★★ | No |
| Flat White | Double espresso + thin microfoam (~160 ml) | Coffee-forward, velvety | ★★★ | No |
| Cappuccino | Espresso + milk + thick foam (⅓ each) | Balanced, airy | ★★★ | No |
| Latte | Espresso + lots of milk + thin foam | Mild, creamy | ★★ | No |
| Mocha | Latte + chocolate | Chocolatey, dessert-like | ★★ | Yes |
| Spanish Latte | Latte + condensed milk | Very creamy, sweet | ★★ | Yes |
| Flavoured Latte | Latte + syrup (vanilla, caramel, hazelnut) | Sweet, approachable | ★★ | Yes |
| Affogato | Espresso over ice cream | Dessert | ★★★ | Yes |

### 3.2 Cold / other

| Drink | Taste profile |
|---|---|
| Iced Latte / Iced Americano | Same as hot, but more diluted and refreshing |
| Cold Brew | Steeped 12–24 h; smooth, low acidity, naturally sweeter |
| Pour-over / Filter | Light, clean, shows off fruity/floral beans |
| Dirty latte | Cold milk with hot espresso poured on top (layered) |
| Non-coffee fallbacks | Matcha latte, chocolate, chai: useful for "I don't drink coffee" |

### 3.3 2026 trends worth one or two menu items (optional)
- Dessert-style / global lattes (e.g. horchata, cereal-milk, black sesame).
- Protein foam / protein milk add-ons.
- Oat milk as a near-default.
- Local twists: kopi-inspired lattes, gula melaka, salted caramel.

### 3.4 Singapore kopi lingo (a nice local touch for the bot to understand)
| Term | Meaning |
|---|---|
| Kopi | Coffee with condensed milk |
| Kopi-O | Black coffee with sugar |
| Kopi-C | Coffee with evaporated milk + sugar |
| Kosong | No sugar |
| Siew dai / Ga dai | Less sweet / more sweet |
| Gao / Po | Stronger / weaker |
| Peng | Iced |

If a customer says "kopi-o kosong peng", the bot could map it to "Iced Americano, no sugar, dark roast". Good demo moment.

---

## 4. Customisation options (the "custom order" part)

These are the order fields the bot needs to fill in. Think of it as a form the LLM fills by chatting.

| Field | Options |
|---|---|
| Base drink | from menu above |
| Temperature | Hot / Iced |
| Size | Small / Regular / Large |
| Shots | Single / Double / Extra shot / Decaf |
| Bean / roast | Light (fruity) / Medium (balanced) / Dark (bold) |
| Milk | Full cream / Low fat / Oat / Soy / Almond / None |
| Sweetness | None / Less / Normal / Extra |
| Syrup | Vanilla / Caramel / Hazelnut / None |
| Extras | Whipped cream, cinnamon, extra foam |

---

## 5. How the bot should guide someone (conversation design)

### 5.1 Question flow (ask one or two questions at a time, not all of them)
1. **Hot or iced?**
2. **How strong?** ("Do you want to really taste the coffee, or something smooth and milky?")
3. **Milk or black?** → if milk, which kind (mention oat/soy for lactose-free).
4. **Sweet or not?** → if sweet, chocolate / caramel / vanilla / condensed milk.
5. **Flavour vibe** (optional): fruity & bright, nutty & chocolatey, or bold & roasty.
6. **Recommend 1–2 drinks**, with a one-line reason linked to their answers.
7. **Confirm the full order** as a summary card, then finish.

Shortcuts: if the user already knows ("large iced oat latte, less sweet"), skip the questions and just confirm.

### 5.2 Plain-language → attribute mapping (put this in the system prompt)
- "strong", "wake me up" → more shots, darker roast, less milk (flat white, long black, cortado)
- "not bitter", "smooth" → more milk, medium roast, or cold brew
- "sweet", "dessert" → mocha, Spanish latte, flavoured latte
- "fruity", "light", "tea-like" → light roast, pour-over or long black
- "creamy" → latte, oat milk, Spanish latte
- "I don't like coffee" → mocha, or a non-coffee drink

### 5.3 Ending the conversation: structured order
Have the bot end with a fixed format so it looks like a real ticket, e.g.:

```
ORDER SUMMARY
Drink: Iced Latte  |  Size: Regular
Shots: Double  |  Roast: Medium
Milk: Oat  |  Sweetness: Less  |  Syrup: Vanilla
```

"Go further" idea: ask the model for JSON (Ollama supports `"format": "json"`), validate it in Python against the menu, and show it as an order card or save it to `orders.json`. This is a good design decision to talk about in Q&A.

---

## 6. System prompt skeleton (draft)

```text
You are "Bean", a friendly barista at <Café Name>. Your only job is to help customers
choose and order a drink from the menu below. Many customers don't know coffee terms.

RULES
- Only recommend items and options from the MENU. If asked for something not on it, say so
  and suggest the closest option.
- Ask at most two short questions per message. Use simple words, no jargon unless you explain it.
- Translate what they say into drink choices (see TASTE GUIDE).
- Once you know enough, recommend 1–2 drinks with a one-sentence reason each.
- When the customer agrees, output the ORDER SUMMARY in exactly this format: ...
- Stay on topic. For unrelated questions, politely steer back to ordering.
- Do not give medical advice. For allergies, list what each milk is made of and suggest
  they confirm with staff.

MENU
{menu}

TASTE GUIDE
{mapping from section 5.2}
```

Keep the menu in a `menu.json` file and inject it into the prompt at startup. Then the menu can change without editing the prompt, and Python can check that the final order only uses valid items.

---

## 7. Error handling / edge cases to demo

| Case | Expected behaviour |
|---|---|
| Ollama not running | "The ordering assistant is offline. Please start Ollama (`ollama serve`)." No crash. |
| Model not pulled | Catch the 404 and say which `ollama pull` command to run. |
| Timeout / slow reply | Timeout + friendly retry message. |
| Empty reply | "Sorry, I didn't catch that, could you rephrase?" |
| Empty user input | Don't call the model; prompt the user. |
| Off-menu request ("bubble tea") | Bot says it's not available, offers closest drink. |
| Off-topic ("write my essay") | Bot redirects to ordering. |
| Allergy / caffeine / pregnancy questions | Point to decaf / non-dairy, suggest confirming with staff, no medical claims. |

Suggested live-demo inputs (the PDF asks for at least two):
1. Total beginner: "I've never ordered coffee before, I like sweet things and it's hot today."
2. Expert shortcut: "Large iced oat flat white, extra shot, no sugar."
3. Local lingo: "Kopi-o kosong peng."
4. Edge case: "Can I get a bubble tea?" / stop Ollama mid-demo to show the error message.

---

## Sources
- SCA, [How to Use the Coffee Taster's Flavor Wheel in Eight Steps](https://sca.coffee/sca-news/how-to-use-the-flavor-wheel-in-eight-steps)
- Toast, [Coffee Trends and Statistics Shaping 2026](https://pos.toasttab.com/blog/on-the-line/coffee-stats-and-trends)
- Tasting Table, [The 13 Biggest Coffee Trends of 2026](https://www.tastingtable.com/2237336/biggest-coffee-trends-2026/)
- Mintel, [Plant-based milk penetrates the coffee sector in Singapore](https://www.mintel.com/insights/food-and-drink/plant-based-milk-penetrates-the-coffee-sector-in-singapore)
- The Straits Times (via Magzter), [Kopi, Latte and Me](https://www.magzter.com/ja/stories/newspaper/The-Straits-Times/KOPI-LATTE-AND-ME)
- Honeycombers, [Elephant Grounds review, Singapore](https://thehoneycombers.com/singapore/elephant-grounds-review-singapore/)
- Drink ratios and roast descriptions are standard barista knowledge; cafés vary.
