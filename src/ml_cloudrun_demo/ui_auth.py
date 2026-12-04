"""Streamlit authentication and user session management."""

from time import monotonic

import requests
import streamlit as st

from ml_cloudrun_demo import firebase_client as fc


def save_session(account: dict) -> None:
    st.session_state["auth_session"] = {
        **account,
        "expires_at": monotonic() + int(account["expiresIn"]) - 60,
    }


def user_token() -> str | None:
    session = st.session_state.get("auth_session")

    if session is None:
        return None

    if monotonic() >= session["expires_at"]:
        renewed = fc.refresh(session["refreshToken"])

        if renewed["localId"] != session["localId"]:
            raise fc.AuthenticationError("Invalid user session.")

        save_session({**session, **renewed})

    return st.session_state["auth_session"]["idToken"]


def logout() -> None:
    st.session_state.pop("auth_session", None)


def render_auth() -> None:
    with st.sidebar:
        st.header("Account")

        session = st.session_state.get("auth_session")

        if session:
            st.success("Signed in")
            st.write(session["email"])
            st.button("Logout", on_click=logout)
            return

        st.caption("You are browsing as a guest.")

        action = st.radio(
            "Account access",
            ["Login", "Register", "Reset password"],
        )

        with st.form("authentication", clear_on_submit=True):
            email = st.text_input("Email")

            if action != "Reset password":
                password = st.text_input("Password", type="password")

            submitted = st.form_submit_button(action)

        if not submitted:
            return

        try:
            if action == "Register":
                account = fc.register(email, password)
                fc.send_verification(account["idToken"])
                st.success("Verify your email before logging in.")

            elif action == "Login":
                account = fc.login(email, password)
                profile = fc.get_account(account["idToken"])

                if not profile.get("emailVerified", False):
                    st.warning("Please verify your email first.")
                    return

                save_session(account)
                st.rerun()

            else:
                fc.reset_password(email)
                st.success("Check your email for recovery instructions.")

        except (fc.AuthenticationError, requests.RequestException):
            st.error("Authentication request failed. Please try again.")