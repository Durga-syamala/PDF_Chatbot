
"""Streamlit authentication UI."""
from __future__ import annotations

import streamlit as st

from pdfi.services.auth_service import AuthService


SESSION_KEY = "auth_token"


def _get_auth_service() -> AuthService:
    return AuthService()


def get_authenticated_user() -> dict | None:
    """Validate the current user's server-side session."""
    token = st.session_state.get(SESSION_KEY)

    if not token:
        return None

    user = _get_auth_service().get_session_user(token)

    if user is None:
        st.session_state.pop(SESSION_KEY, None)

    return user


def _login(auth: AuthService) -> None:
    st.subheader("Login")

    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login", type="primary")

    if submitted:
        try:
            user = auth.authenticate(username, password)

            if user is None:
                st.error("Invalid username or password.")
                return

            token = auth.create_session(user["id"])
            st.session_state[SESSION_KEY] = token
            st.success("Login successful.")
            st.rerun()

        except ValueError as exc:
            st.error(str(exc))


def _register(auth: AuthService) -> None:
    st.subheader("Create account")

    with st.form("register_form"):
        username = st.text_input("Choose username")
        password = st.text_input("Choose password", type="password")
        confirm_password = st.text_input(
            "Confirm password", type="password"
        )
        submitted = st.form_submit_button(
            "Register", type="primary"
        )

    if submitted:
        if password != confirm_password:
            st.error("Passwords do not match.")
            return

        try:
            user = auth.register(username, password)
            token = auth.create_session(user["id"])
            st.session_state[SESSION_KEY] = token

            st.success("Account created successfully.")
            st.rerun()

        except ValueError as exc:
            st.error(str(exc))


def render_auth() -> dict | None:
    """Show login/register when logged out; return user when logged in."""
    auth = _get_auth_service()
    user = get_authenticated_user()

    if user is not None:
        return user

    st.title("PDF Intelligence")
    st.caption("Sign in to access your documents.")

    login_tab, register_tab = st.tabs(["Login", "Register"])

    with login_tab:
        _login(auth)

    with register_tab:
        _register(auth)

    return None


def render_logout(user: dict) -> None:
    """Display the current user and logout action."""
    st.sidebar.caption(f"Logged in as: {user['username']}")

    if st.sidebar.button("Logout", key="logout_button"):
        token = st.session_state.get(SESSION_KEY)

        if token:
            _get_auth_service().revoke_session(token)

        st.session_state.pop(SESSION_KEY, None)
        st.session_state.pop("active", None)
        st.rerun()
