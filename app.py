"""Brew Buddy: Streamlit chat screen for the coffee ordering assistant.

Run with:  streamlit run app.py
Works on a laptop, a phone browser, or a kiosk screen.
"""

import streamlit as st

from coffee_bot import (
    CHAT_MODEL,
    CHECK_MODEL,
    OFF_TOPIC_REPLY,
    WELCOME_MESSAGE,
    BotError,
    build_system_prompt,
    clean_user_input,
    extract_order,
    find_matches,
    is_on_topic,
    load_menu,
    prompt_for_turn,
    recommend_reply,
    stream_reply,
    strip_thinking,
)

st.set_page_config(page_title="Brew Buddy", page_icon="☕", layout="centered")


def start_new_order() -> None:
    """Reset the chat so the next customer starts fresh."""
    st.session_state.history = [{"role": "assistant", "content": WELCOME_MESSAGE}]
    st.session_state.pending_order = None  # order shown for the customer to confirm
    st.session_state.order_sent = False


def add_bot_message(text: str) -> None:
    """Add a fixed (not AI-generated) assistant message to the chat."""
    st.session_state.history.append({"role": "assistant", "content": text})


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
st.caption("Not sure what to order? Tell me what you like and I'll help you build your drink.")

with st.sidebar:
    st.markdown("### Brew Buddy")
    st.caption(f"Running locally with Ollama · chat `{CHAT_MODEL}` · checks `{CHECK_MODEL}`")
    st.button("🔄 Start a new order", on_click=start_new_order, use_container_width=True)

for message in st.session_state.history:
    show_message(message)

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

# --- "Ready to order" button (after the customer has said something) -------
elif len(st.session_state.history) > 1:
    if st.button("✅ I'm ready to order", type="primary"):
        try:
            with st.spinner("Writing up your order..."):
                order = extract_order(model_history(), menu)
        except BotError as e:
            st.error(str(e))
            st.stop()
        if order:
            st.session_state.pending_order = order
        else:
            add_bot_message("I'm not sure which drink you've picked yet. "
                            "Tell me a little more and I'll suggest something!")
        st.rerun()

# --- Chat input -------------------------------------------------------------
user_text = st.chat_input("e.g. I want something cold and sweet, not too strong")
if user_text is not None:
    try:
        user_text = clean_user_input(user_text)
    except BotError as e:
        st.warning(str(e))
        st.stop()

    st.session_state.pending_order = None  # the customer kept chatting, so the old card is outdated
    last_bot_message = st.session_state.history[-1]["content"]
    st.session_state.history.append({"role": "user", "content": user_text})
    show_message(st.session_state.history[-1])

    with st.chat_message("assistant", avatar="☕"):
        try:
            with st.spinner("Brewing a reply..."):
                # Guardrail: off-topic messages get a fixed reply and never reach the chat model.
                if not is_on_topic(user_text, last_bot_message):
                    add_bot_message(OFF_TOPIC_REPLY)
                    st.rerun()
                # Python picks the best-matching drinks from the menu's flavour tags; the model explains them.
                matches = find_matches(model_history(), menu)
                if matches:
                    # Not streamed: the reply is checked against the matches first, and replaced if it made things up.
                    raw_reply = recommend_reply(system_prompt, model_history(), menu, matches)
                    st.markdown(raw_reply)
                else:
                    turn_prompt = prompt_for_turn(system_prompt, model_history(), menu)
                    raw_reply = st.write_stream(stream_reply(turn_prompt, model_history()))
            reply = strip_thinking(raw_reply if isinstance(raw_reply, str) else "".join(raw_reply))
            if not reply:
                raise BotError("Sorry, I didn't get an answer. Could you say that again?")
        except BotError as e:
            st.session_state.history.pop()  # let the customer resend the same message
            st.error(str(e))
            st.stop()

    add_bot_message(reply)
    st.rerun()
