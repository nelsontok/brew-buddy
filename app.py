"""Brew Buddy: Streamlit chat screen for the coffee ordering assistant.

Run with:  streamlit run app.py
Works on a laptop, a phone browser, or a kiosk screen.
"""

import copy

import streamlit as st

from coffee_bot import (
    OLLAMA_MODEL,
    WELCOME_MESSAGE,
    BotError,
    build_system_prompt,
    clean_user_input,
    extract_order,
    handle_turn,
    load_menu,
    new_conversation_state,
)
from taste_profile import KNOWS_WHAT_THEY_WANT, QUESTION_BY_KEY

st.set_page_config(page_title="Brew Buddy", page_icon="☕", layout="centered")


def start_new_order() -> None:
    """Reset everything so the next customer starts fresh."""
    st.session_state.history = [{"role": "assistant", "content": WELCOME_MESSAGE}]
    st.session_state.convo = new_conversation_state()  # taste profile, drinks listed, drink chosen
    st.session_state.pending_order = None  # order shown for the customer to confirm
    st.session_state.order_sent = False
    st.session_state.tapped = None  # answer button the customer just tapped


def order_another_drink() -> None:
    """Same customer, another drink: keep the chat on screen but start the questions again."""
    st.session_state.convo = new_conversation_state()
    st.session_state.pending_order = None
    st.session_state.order_sent = False
    add_bot_message(f"Sure, let's find your next drink! ☕\n\n**{QUESTION_BY_KEY['temp']['ask']}**")


def add_bot_message(text: str) -> None:
    """Add a fixed (not AI-generated) assistant message to the chat."""
    st.session_state.history.append({"role": "assistant", "content": text})


def tap_answer(label: str) -> None:
    """Remember which answer button was tapped; it is sent as the customer's message."""
    st.session_state.tapped = label


def show_answer_buttons(question_key: str, first_question: bool) -> None:
    """Show the answers for the topic the bot is asking about, three to a row."""
    labels = list(QUESTION_BY_KEY[question_key]["options"])
    if first_question:
        labels.append(KNOWS_WHAT_THEY_WANT)
    for start in range(0, len(labels), 3):
        row = st.columns(3)
        for col, label in zip(row, labels[start:start + 3]):
            col.button(label, key=f"ans_{question_key}_{label}_{len(st.session_state.history)}",
                       on_click=tap_answer, args=(label,), use_container_width=True)


def show_order_card(order: dict, title: str) -> None:
    """Display an order as a ticket-style card."""
    with st.container(border=True):
        st.markdown(f"#### {title}")
        for field, value in order.items():
            if value != "None":  # keep the card short on a phone screen
                st.markdown(f"**{field}:** {value}")


def show_message(message: dict) -> None:
    """Draw one chat bubble."""
    with st.chat_message(message["role"], avatar="☕" if message["role"] == "assistant" else "🙂"):
        st.markdown(message["content"])


def model_history() -> list[dict]:
    """Return the chat without the hard-coded welcome message (the model doesn't need it)."""
    return st.session_state.history[1:]


# --- Setup ---------------------------------------------------------------
if "history" not in st.session_state:
    start_new_order()

try:
    menu = load_menu()
    system_prompt = build_system_prompt(menu)
except BotError as e:
    st.error(f"Brew Buddy can't start: {e}")
    st.stop()

st.title("☕ Brew Buddy")
st.caption("Not sure what to order? Chat with me and I'll help you find your drink.")

with st.sidebar:
    st.markdown("### Brew Buddy")
    st.caption(f"Running locally with Ollama · model `{OLLAMA_MODEL}` · no internet needed")
    st.button("🔄 Start over (new customer)", on_click=start_new_order, use_container_width=True)
    meaning = st.session_state.convo.get("last_meaning")
    if meaning:
        with st.expander("🧠 What the AI understood", expanded=True):
            understood = {k: v for k, v in meaning["slots"].items() if v not in ("unknown", None)}
            if meaning.get("thought"):
                st.markdown(f"**Thought:** _{meaning['thought']}_")
            st.markdown(f"**Tool:** {meaning['intent']}")
            if understood:
                st.markdown("**Learned:** " + ", ".join(f"{k} = {v}" for k, v in understood.items()))
            if meaning.get("drink") not in (None, "none"):
                st.markdown(f"**Drink:** {meaning['drink']}")
    known = st.session_state.convo["profile"]
    if known:
        with st.expander("☕ Taste profile so far"):
            for key, value in known.items():
                st.markdown(f"- **{key}:** {value}")

for message in st.session_state.history:
    show_message(message)

convo = st.session_state.convo

# --- Order sent: show the ticket, offer another drink ----------------------
if st.session_state.order_sent:
    show_order_card(st.session_state.pending_order, "🧾 Order sent to the barista")
    st.success("Thank you! Your drink is being made.")
    st.button("☕ Order another drink", type="primary", on_click=order_another_drink)

# --- Order waiting for confirmation ---------------------------------------
elif st.session_state.pending_order:
    show_order_card(st.session_state.pending_order, "🧾 Please check your order")
    col_send, col_change = st.columns(2)
    if col_send.button("✅ Send to barista", type="primary", use_container_width=True):
        st.session_state.order_sent = True
        st.rerun()
    if col_change.button("✏️ Change something", use_container_width=True):
        st.session_state.pending_order = None
        add_bot_message("No problem! What would you like to change?")
        st.rerun()

# --- "Ready to order" once a drink is chosen; answer buttons while asking ---
elif convo["chosen"]:
    if st.button("✅ I'm ready to order", type="primary"):
        st.session_state.pending_order = extract_order(model_history(), menu, convo["profile"], convo["chosen"])
        st.rerun()
elif convo["pending"]:
    show_answer_buttons(convo["pending"], first_question=len(st.session_state.history) == 1)

# --- Customer input: a tapped answer button or typed text -----------------
typed = st.chat_input("Chat with Brew Buddy, e.g. something iced and not too sweet")
from_button = st.session_state.tapped is not None
user_text = st.session_state.tapped if from_button else typed
st.session_state.tapped = None

if user_text is not None:
    try:
        user_text = clean_user_input(user_text)
    except BotError as e:
        st.warning(str(e))
        st.stop()

    if st.session_state.order_sent:  # typing after an order was sent starts the next drink
        st.session_state.convo = convo = new_conversation_state()
        st.session_state.order_sent = False
    st.session_state.pending_order = None  # the customer kept chatting, so the old card is outdated
    st.session_state.history.append({"role": "user", "content": user_text})
    show_message(st.session_state.history[-1])
    saved_convo = copy.deepcopy(convo)  # restored if the AI call fails, so nothing is half-updated

    with st.chat_message("assistant", avatar="☕"):
        try:
            with st.spinner("Brewing a reply..."):
                reply = handle_turn(user_text, model_history(), convo, menu, system_prompt, from_button)
        except BotError as e:
            st.session_state.history.pop()  # let the customer resend the same message
            st.session_state.convo = saved_convo
            st.error(str(e))
            st.stop()

    add_bot_message(reply)
    st.rerun()
