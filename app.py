"""Brew Buddy: Streamlit chat screen for the coffee ordering assistant.

Run with:  streamlit run app.py
Works on a laptop, a phone browser, or a kiosk screen.
"""

import copy

import streamlit as st

from coffee_bot import (
    CHAT_MODEL,
    CHECK_MODEL,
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
    """Reset the chat so the next customer starts fresh."""
    st.session_state.history = [{"role": "assistant", "content": WELCOME_MESSAGE}]
    st.session_state.convo = new_conversation_state()  # taste profile + which question is next
    st.session_state.pending_order = None  # order shown for the customer to confirm
    st.session_state.order_sent = False
    st.session_state.tapped = None  # answer button the customer just tapped


def add_bot_message(text: str) -> None:
    """Add a fixed (not AI-generated) assistant message to the chat."""
    st.session_state.history.append({"role": "assistant", "content": text})


def tap_answer(label: str) -> None:
    """Remember which answer button was tapped; it is sent as the customer's message."""
    st.session_state.tapped = label


def show_answer_buttons(question_key: str, first_question: bool) -> None:
    """Show the current question's answers as buttons, three to a row."""
    labels = list(QUESTION_BY_KEY[question_key]["options"])
    if first_question:
        labels.append(KNOWS_WHAT_THEY_WANT)
    for start in range(0, len(labels), 3):
        row = st.columns(3)
        for col, label in zip(row, labels[start:start + 3]):
            col.button(label, key=f"ans_{question_key}_{label}", on_click=tap_answer, args=(label,),
                       use_container_width=True)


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
st.caption("Not sure what to order? Answer a few quick questions and I'll find your drink.")

with st.sidebar:
    st.markdown("### Brew Buddy")
    st.caption(f"Running locally with Ollama · chat `{CHAT_MODEL}` · checks `{CHECK_MODEL}`")
    st.button("🔄 Start a new order", on_click=start_new_order, use_container_width=True)
    meaning = st.session_state.convo.get("last_meaning")
    if meaning:
        with st.expander("🧠 What the AI understood", expanded=True):
            understood = {k: v for k, v in meaning["slots"].items() if v != "unknown"}
            st.markdown(f"**Intent:** {meaning['intent']}")
            if understood:
                st.markdown("**Answers:** " + ", ".join(f"{k} = {v}" for k, v in understood.items()))
            if meaning.get("drink") not in (None, "none"):
                st.markdown(f"**Drink:** {meaning['drink']}")
            if meaning.get("pick_number"):
                st.markdown(f"**List number:** {meaning['pick_number']}")

for message in st.session_state.history:
    show_message(message)

convo = st.session_state.convo

# --- Order sent: show the ticket and stop ---------------------------------
if st.session_state.order_sent:
    show_order_card(st.session_state.pending_order, "🧾 Order sent to the barista")
    st.success("Thank you! Your drink is being made.")
    st.button("🔄 Start a new order", key="new_order_main", on_click=start_new_order)
    st.stop()

# --- Order waiting for confirmation ---------------------------------------
if st.session_state.pending_order:
    show_order_card(st.session_state.pending_order, "🧾 Please check your order")
    col_send, col_change = st.columns(2)
    if col_send.button("✅ Send to barista", type="primary", use_container_width=True):
        st.session_state.order_sent = True
        st.rerun()
    if col_change.button("✏️ Change something", use_container_width=True):
        st.session_state.pending_order = None
        add_bot_message("No problem! What would you like to change?")
        st.rerun()

# --- Answer buttons while the bot is asking its questions ------------------
elif convo["stage"] == "questions" and convo["pending"]:
    show_answer_buttons(convo["pending"], first_question=len(st.session_state.history) == 1)

# --- "Ready to order" button once drinks have been suggested ---------------
elif convo["stage"] == "chat" and len(st.session_state.history) > 1:
    if st.button("✅ I'm ready to order", type="primary"):
        try:
            with st.spinner("Writing up your order..."):
                order = extract_order(model_history(), menu, convo["profile"], convo["chosen"])
        except BotError as e:
            st.error(str(e))
            st.stop()
        if order:
            st.session_state.pending_order = order
        else:
            add_bot_message("I'm not sure which drink you've picked yet. "
                            "Tell me which one you'd like and I'll write it up!")
        st.rerun()

# --- Customer input: a tapped answer button or typed text -----------------
typed = st.chat_input("Type your answer, e.g. iced, not too sweet")
from_button = st.session_state.tapped is not None
user_text = st.session_state.tapped if from_button else typed
st.session_state.tapped = None

if user_text is not None:
    try:
        user_text = clean_user_input(user_text)
    except BotError as e:
        st.warning(str(e))
        st.stop()

    st.session_state.pending_order = None  # the customer kept chatting, so the old card is outdated
    st.session_state.history.append({"role": "user", "content": user_text})
    show_message(st.session_state.history[-1])
    saved_convo = copy.deepcopy(convo)  # restored if the AI call fails, so nothing is half-updated

    with st.chat_message("assistant", avatar="☕"):
        try:
            with st.spinner("Brewing a reply..."):
                reply = handle_turn(user_text, model_history(), convo, menu, system_prompt, from_button)
            if not reply:
                raise BotError("Sorry, I didn't get an answer. Could you say that again?")
        except BotError as e:
            st.session_state.history.pop()  # let the customer resend the same message
            st.session_state.convo = saved_convo
            st.error(str(e))
            st.stop()

    add_bot_message(reply)
    st.rerun()
