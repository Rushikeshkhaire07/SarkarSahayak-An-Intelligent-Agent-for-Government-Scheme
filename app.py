"""SarkarSahayak: An Intelligent Agent for Government Scheme Information Using Retrieval-Augmented Generation.

Requires authenticated sign-in via OpenID Connect (`st.login()` / `st.logout()` / `st.user`).
Admins manage official PDFs in `data/raw/` and run `ingest.py`. Authenticated users can type
or speak their question or problem in English, Hindi, or Marathi and receive honest answers
backed strictly by official government scheme documents.
"""

from __future__ import annotations

import html
import importlib.util
import io
import os
from pathlib import Path
import threading
from typing import Any
import uuid
import wave

import numpy as np
import requests
import streamlit as st
from streamlit.typing import ChatInputValue

import auth_db
import rag


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INDEX_DIR = PROJECT_DIR / "data" / "index"
DEFAULT_WHISPER_DIR = PROJECT_DIR / "models" / "whisper"

# Admin-tuned defaults (CPU-fast + calibrated bge-m3 threshold).
DEFAULT_SEARCH_MODE = "hybrid"
DEFAULT_TOP_K = 2
DEFAULT_MIN_DENSE_SCORE = rag.DEFAULT_MIN_DENSE_SCORE
DEFAULT_MIN_RERANK_SCORE = 0.25

LANGUAGE_LABELS = {
    "en": "English",
    "hi": "हिंदी",
    "mr": "मराठी",
}

LANG_PREF_LABELS = {
    "auto": "Auto-detect",
    "en": "English",
    "hi": "हिंदी (Hindi)",
    "mr": "मराठी (Marathi)",
}

STARTER_PROMPTS = {
    "PM-KISAN eligibility": "Who is eligible for PM-KISAN and what documents are needed?",
    "Ayushman Bharat (PM-JAY)": "What are the benefits and process for PM-JAY?",
    "PM Surya Ghar (Solar)": "How does PM Surya Ghar Muft Bijli Yojana work and how do I apply?",
    "PM SVANidhi (Street Vendors)": "I run a small street stall. How can PM SVANidhi help me?",
    "जन धन योजना (FAQ)": "प्रधानमंत्री जन धन योजना के मुख्य लाभ क्या हैं?",
    "लाडकी बहीण योजना": "लाडकी बहीण योजनेसाठी पात्रता अटी आणि आवश्यक कागदपत्रे कोणती आहेत?",
}

PROVIDER_DISPLAY = {
    "google": ("Continue with Google", ":material/account_circle:"),
    "microsoft": ("Continue with Microsoft", ":material/business:"),
    "auth0": ("Continue with Auth0", ":material/verified_user:"),
    "default": ("Login", ":material/login:"),
}


st.set_page_config(
    page_title="SarkarSahayak: An Intelligent Agent for Government Scheme Information Using Retrieval-Augmented Generation",
    page_icon=":material/account_balance:",
    layout="centered",
)


def _authlib_installed() -> bool:
    return importlib.util.find_spec("authlib") is not None


def _get_oidc_providers() -> list[str | None]:
    """Return configured OIDC provider names from `.streamlit/secrets.toml` `[auth]`.

    Returns `[None]` for a single unnamed `[auth]` provider, `["google", ...]` for named
    `[auth.<provider>]` tables, or `[]` when OIDC is not configured or `authlib` is missing.
    """
    if not _authlib_installed():
        return []
    try:
        auth_cfg = st.secrets.get("auth")
    except Exception:
        return []
    if not auth_cfg:
        return []

    has_shared = bool(auth_cfg.get("redirect_uri")) and bool(auth_cfg.get("cookie_secret"))
    if not has_shared:
        return []

    named: list[str | None] = []
    for key, val in auth_cfg.items():
        if isinstance(val, dict) or hasattr(val, "get"):
            if val.get("client_id") and val.get("server_metadata_url"):
                named.append(str(key))
    if named:
        return named

    if auth_cfg.get("client_id") and auth_cfg.get("server_metadata_url"):
        return [None]
    return []


def _is_oidc_logged_in() -> bool:
    try:
        return bool(getattr(st.user, "is_logged_in", False))
    except Exception:
        return False


def _get_current_user() -> dict[str, Any] | None:
    """Return the signed-in user dict (local SQLite account, restored session, or OIDC), or None."""
    if _is_oidc_logged_in():
        email = str(getattr(st.user, "email", "") or "")
        name = str(getattr(st.user, "name", None) or email or "Signed-in user")
        return {"id": f"oidc_{email or name}", "name": name, "email": email, "provider": "oidc"}

    local_user = st.session_state.get("auth_user")
    if isinstance(local_user, dict) and local_user.get("email"):
        return local_user

    # Restore persistent session across browser refreshes.
    saved_token = st.query_params.get("session")
    if isinstance(saved_token, str) and saved_token:
        try:
            restored = auth_db.get_user_by_session(saved_token)
        except Exception:
            restored = None
        if restored is not None:
            st.session_state.auth_user = restored
            if restored.get("theme_mode") in ("light", "dark"):
                st.session_state.theme_mode = restored["theme_mode"]
            return restored
        # Clear invalid or expired token from URL cleanly.
        try:
            del st.query_params["session"]
        except Exception:
            pass
    return None


def _persist_login_session(user: dict[str, Any]) -> None:
    st.session_state.auth_user = user
    if user.get("theme_mode") in ("light", "dark"):
        st.session_state.theme_mode = user["theme_mode"]
    try:
        raw_token = auth_db.create_session(str(user["id"]))
        if raw_token:
            st.query_params["session"] = raw_token
    except Exception:
        pass


def _sign_out() -> None:
    is_oidc = _is_oidc_logged_in()
    saved_token = st.query_params.get("session")
    if isinstance(saved_token, str) and saved_token:
        try:
            auth_db.revoke_session(saved_token)
        except Exception:
            pass
        try:
            del st.query_params["session"]
        except Exception:
            pass
    st.session_state.pop("auth_user", None)
    st.session_state.pop("chats_by_user", None)
    st.session_state.pop("chat_id", None)
    if is_oidc:
        st.logout()


def _init_theme_mode() -> str:
    """Initialize per-session theme mode from the browser's detected theme when available."""
    if "theme_mode" not in st.session_state:
        detected = None
        try:
            detected = st.context.theme.type
        except Exception:
            detected = None
        st.session_state.theme_mode = detected if detected in ("light", "dark") else "dark"
    return str(st.session_state.theme_mode)


def _toggle_theme_mode() -> None:
    current = st.session_state.get("theme_mode", "dark")
    new_mode = "light" if current == "dark" else "dark"
    st.session_state.theme_mode = new_mode
    user = st.session_state.get("auth_user")
    if isinstance(user, dict) and user.get("id"):
        user["theme_mode"] = new_mode
        try:
            auth_db.update_user_profile(str(user["id"]), theme_mode=new_mode)
        except Exception:
            pass


def _apply_theme_mode(mode: str) -> None:
    """Apply the warm editorial light or dark palette dynamically for the active session."""
    if mode == "light":
        palette = {
            "bg": "#FBF9F4",
            "sec_bg": "#F2EDE3",
            "sb_bg": "#F4EFE6",
            "sb_sec_bg": "#EAE3D6",
            "text": "#1F1A14",
            "muted": "#5E554A",
            "border": "#E0D7C7",
            "primary": "#C2410C",
            "input_bg": "#FFFFFF",
            "card_bg": "#FBF9F4",
            "scheme": "light",
        }
    else:
        palette = {
            "bg": "#15130F",
            "sec_bg": "#211D18",
            "sb_bg": "#1A1713",
            "sb_sec_bg": "#26211B",
            "text": "#EEE8DE",
            "muted": "#B3A99B",
            "border": "#342E26",
            "primary": "#C8501E",
            "input_bg": "#211D18",
            "card_bg": "#1A1713",
            "scheme": "dark",
        }

    st.html(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Devanagari:wght@400;500;600;700&display=swap');
        :root, .stApp {{
            color-scheme: {palette['scheme']};
            --background-color: {palette['bg']};
            --secondary-background-color: {palette['sec_bg']};
            --text-color: {palette['text']};
            --primary-color: {palette['primary']};
            --border-color: {palette['border']};
        }}
        .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea {{
            font-family: 'Instrument Sans', 'Noto Sans Devanagari', 'Nirmala UI', sans-serif;
        }}
        [data-testid="stIconMaterial"],
        [data-testid="stIconMaterial"] * {{
            font-family: 'Material Symbols Rounded' !important;
        }}
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stHeader"],
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div {{
            background-color: {palette['bg']} !important;
            color: {palette['text']} !important;
        }}
        [data-testid="stSidebar"],
        [data-testid="stSidebarContent"] {{
            background-color: {palette['sb_bg']} !important;
            color: {palette['text']} !important;
            border-right-color: {palette['border']} !important;
        }}
        [data-testid="stSidebarContent"] {{
            display: flex !important;
            flex-direction: column !important;
            height: 100vh !important;
        }}
        [data-testid="stSidebarUserContent"] {{
            display: flex !important;
            flex-direction: column !important;
            flex: 1 1 auto !important;
            min-height: calc(100vh - 2rem) !important;
        }}
        [data-testid="stSidebarUserContent"] > div,
        [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {{
            display: flex !important;
            flex-direction: column !important;
            flex: 1 1 auto !important;
            min-height: 100% !important;
        }}
        .st-key-sidebar_profile_footer {{
            margin-top: auto !important;
            position: sticky !important;
            bottom: 0 !important;
            background-color: {palette['sb_bg']} !important;
            padding-top: 0.75rem !important;
            padding-bottom: 0.25rem !important;
            z-index: 2 !important;
        }}
        .st-key-profile_avatar_lg {{
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
        }}
        .profile-avatar-circle {{
            width: 42px;
            height: 42px;
            border-radius: 50%;
            background-color: {palette['primary']};
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.95rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            box-shadow: 0 2px 5px rgba(0, 0, 0, 0.16);
            flex-shrink: 0;
        }}
        .profile-avatar-circle-sm {{
            width: 38px;
            height: 38px;
            border-radius: 50%;
            background-color: {palette['primary']};
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.9rem;
            font-weight: 700;
            flex-shrink: 0;
        }}
        .sidebar-login-footer {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.4rem;
            border-top: 1px solid {palette['border']};
            margin-top: 0.5rem;
            padding-top: 0.5rem;
            font-size: 0.78rem;
            color: {palette['muted']};
        }}
        .login-status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-weight: 600;
            color: {palette['text']};
        }}
        .login-status-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: #16A34A;
            display: inline-block;
            flex-shrink: 0;
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp label, .stApp span, .stApp li,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span {{
            color: {palette['text']};
        }}
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p,
        [data-testid="stCaptionContainer"] span {{
            color: {palette['muted']} !important;
        }}
        [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stExpander"] details,
        [data-testid="stExpander"] summary,
        [data-testid="stPopoverBody"] {{
            background-color: {palette['card_bg']};
            border-color: {palette['border']} !important;
            color: {palette['text']};
        }}
        [data-testid="stPopover"] button {{
            background-color: {palette['sb_sec_bg']} !important;
            border-color: {palette['border']} !important;
            color: {palette['text']} !important;
        }}
        [data-testid="stTextInputRootElement"],
        [data-testid="stTextInputRootElement"] > div,
        [data-testid="stTextInput"] input,
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] textarea,
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div {{
            background-color: {palette['input_bg']} !important;
            border-color: {palette['border']} !important;
            color: {palette['text']} !important;
        }}
        [data-testid="stTextInputRootElement"] button,
        [data-testid="stTextInput"] button {{
            background-color: transparent !important;
            color: {palette['muted']} !important;
        }}
        [data-testid="stTextInputRootElement"] button [data-testid="stIconMaterial"],
        [data-testid="stTextInput"] button [data-testid="stIconMaterial"],
        [data-testid="stTextInputRootElement"] button span {{
            color: {palette['muted']} !important;
        }}
        [data-testid="stChatInput"] textarea::placeholder,
        [data-testid="stTextInput"] input::placeholder {{
            color: {palette['muted']} !important;
        }}
        [data-testid="stBaseButton-primary"],
        button[kind="primary"],
        button[kind="primaryFormSubmit"] {{
            background-color: {palette['primary']} !important;
            border-color: {palette['primary']} !important;
            color: #FFFFFF !important;
        }}
        [data-testid="stBaseButton-primary"] *,
        button[kind="primary"] *,
        button[kind="primaryFormSubmit"] * {{
            color: #FFFFFF !important;
        }}
        [data-testid="stBaseButton-secondary"],
        button[kind="secondary"] {{
            background-color: {palette['sec_bg']} !important;
            border-color: {palette['border']} !important;
            color: {palette['text']} !important;
        }}
        [data-testid="stButtonGroup"] button {{
            background-color: {palette['sec_bg']} !important;
            border-color: {palette['border']} !important;
            color: {palette['text']} !important;
        }}
        [data-testid="stButtonGroup"] button[aria-checked="true"] {{
            background-color: {palette['card_bg']} !important;
            border-color: {palette['primary']} !important;
            color: {palette['primary']} !important;
        }}
        [data-testid="stButtonGroup"] button[aria-checked="true"] * {{
            color: {palette['primary']} !important;
        }}
        [data-testid="stChatMessage"] {{
            background-color: transparent !important;
        }}
        [data-testid="stChatMessageAvatarUser"] {{
            background-color: {palette['sec_bg']} !important;
        }}
        /* Two-sided chat layout: sent messages on right, replies on left */
        .user-msg-row {{
            display: flex;
            justify-content: flex-end;
            width: 100%;
            margin: 0.25rem 0 0.55rem 0;
            box-sizing: border-box;
        }}
        .user-msg-bubble {{
            background-color: {palette['primary']};
            color: #FFFFFF;
            border-radius: 16px 16px 4px 16px;
            padding: 0.65rem 1rem;
            max-width: min(78%, 560px);
            width: auto;
            height: auto;
            box-sizing: border-box;
            white-space: pre-wrap;
            overflow-wrap: break-word;
            word-break: break-word;
            line-height: 1.5;
            font-size: 0.96rem;
            font-family: 'Instrument Sans', 'Noto Sans Devanagari', 'Nirmala UI', sans-serif;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.16);
        }}
        .user-msg-voice {{
            font-size: 0.76rem;
            opacity: 0.9;
            margin-bottom: 0.25rem;
            display: flex;
            align-items: center;
            gap: 0.3rem;
        }}
        [class*="st-key-assistant_row_"] {{
            display: flex !important;
            flex-direction: column !important;
            align-items: flex-start !important;
            width: 100% !important;
            margin: 0.25rem 0 0.65rem 0 !important;
            box-sizing: border-box !important;
        }}
        [class*="st-key-assistant_bubble_"] {{
            background-color: {palette['sec_bg']} !important;
            border: 1px solid {palette['border']} !important;
            border-radius: 4px 16px 16px 16px !important;
            padding: 0.75rem 1rem !important;
            max-width: min(92%, 720px) !important;
            width: 100% !important;
            box-sizing: border-box !important;
            overflow-wrap: break-word !important;
            margin-right: auto !important;
            margin-left: 0 !important;
        }}
        </style>
        """
    )


def _render_theme_button(key: str, *, width: str = "content") -> None:
    is_dark = st.session_state.get("theme_mode", "dark") == "dark"
    label = "Light mode" if is_dark else "Dark mode"
    icon = ":material/light_mode:" if is_dark else ":material/dark_mode:"
    st.button(
        label,
        icon=icon,
        type="secondary",
        key=key,
        width=width,
        on_click=_toggle_theme_mode,
    )


def _render_login_page(providers: list[str | None]) -> None:
    """Render a clean Sign in / Register authentication page."""
    st.space("small")
    _, center, _ = st.columns([1, 2.8, 1])
    with center:
        st.title("SarkarSahayak", text_alignment="center")
        st.markdown(
            "**An Intelligent Agent for Government Scheme Information Using Retrieval-Augmented Generation**",
            text_alignment="center",
        )
        st.caption(
            "Ask questions or describe your problem in English, हिंदी, or मराठी. "
            "Honest answers backed strictly by official government scheme documents.",
            text_alignment="center",
        )
        st.space("small")

        with st.container(border=True):
            if st.session_state.pop("_switch_to_login", False):
                st.session_state["auth_mode"] = "signin"
            with st.container(horizontal_alignment="center"):
                auth_mode = st.segmented_control(
                    "Authentication mode",
                    options=["signin", "register"],
                    format_func=lambda k: "Login" if k == "signin" else "Register",
                    default="signin",
                    label_visibility="collapsed",
                    key="auth_mode",
                )
            if auth_mode is None:
                auth_mode = "signin"

            if auth_mode == "signin":
                st.subheader("Welcome back", anchor=False, text_alignment="center")
                login_notice = st.session_state.pop("_login_notice", "")
                if login_notice:
                    st.success(login_notice, icon=":material/check_circle:")
                with st.form("signin_form", border=False):
                    email = st.text_input("Email address", placeholder="you@example.com", key="signin_email")
                    password = st.text_input("Password", type="password", placeholder="Enter your password", key="signin_password")
                    submitted = st.form_submit_button(
                        "Login",
                        icon=":material/login:",
                        type="primary",
                        width="stretch",
                    )
                if submitted:
                    ok, msg, user = auth_db.authenticate_user(email, password)
                    if ok and user is not None:
                        _persist_login_session(user)
                        st.rerun()
                    else:
                        st.error(msg, icon=":material/error:")
            else:
                st.subheader("Create your account", anchor=False, text_alignment="center")
                with st.form("register_form", border=False):
                    full_name = st.text_input("Full name", placeholder="Enter your full name", key="reg_name")
                    reg_email = st.text_input("Email address", placeholder="you@example.com", key="reg_email")
                    reg_password = st.text_input(
                        "Password",
                        type="password",
                        placeholder="At least 8 characters",
                        key="reg_password",
                    )
                    confirm_pw = st.text_input(
                        "Confirm password",
                        type="password",
                        placeholder="Re-enter your password",
                        key="reg_confirm",
                    )
                    reg_submitted = st.form_submit_button(
                        "Create account",
                        icon=":material/person_add:",
                        type="primary",
                        width="stretch",
                    )
                if reg_submitted:
                    ok, msg, user = auth_db.register_user(full_name, reg_email, reg_password, confirm_pw)
                    if ok and user is not None:
                        user["theme_mode"] = st.session_state.get("theme_mode", "dark")
                        try:
                            auth_db.update_user_profile(str(user["id"]), theme_mode=user["theme_mode"])
                        except Exception:
                            pass
                        st.session_state["_switch_to_login"] = True
                        st.session_state["_login_notice"] = "Account created successfully! Please log in to continue."
                        st.rerun()
                    else:
                        st.error(msg, icon=":material/error:")

            # Show optional OIDC SSO buttons only when configured in `.streamlit/secrets.toml`.
            if providers:
                st.divider(gap="small")
                st.caption("Or continue with", text_alignment="center")
                for prov in providers:
                    if prov is None:
                        label, icon = PROVIDER_DISPLAY["default"]
                        if st.button(label, icon=icon, width="stretch", key="oidc_default"):
                            st.login()
                    else:
                        label, icon = PROVIDER_DISPLAY.get(
                            prov.lower(),
                            (f"Continue with {prov.capitalize()}", ":material/login:"),
                        )
                        if st.button(label, icon=icon, width="stretch", key=f"oidc_{prov}"):
                            st.login(prov)

        st.space("small")
        with st.container(horizontal=True, horizontal_alignment="center", gap="small"):
            st.badge("Secure login", icon=":material/verified_user:", color="blue")
            st.badge("English · हिंदी · मराठी", icon=":material/translate:", color="gray")
            st.badge("Official PDFs only", icon=":material/verified:", color="green")


def _index_fingerprint(index_dir: Path) -> tuple[float, float]:
    emb = index_dir / "embeddings.npz"
    chunks = index_dir / "chunks.json"
    return (
        emb.stat().st_mtime if emb.exists() else 0.0,
        chunks.stat().st_mtime if chunks.exists() else 0.0,
    )


@st.cache_resource(show_spinner="Loading official scheme documents...")
def load_cached_index(index_dir_str: str, fingerprint: tuple[float, float]) -> dict[str, Any]:
    index_dir = Path(index_dir_str)
    embeddings, chunks, meta = rag.load_index(index_dir)
    bm25_index = None
    try:
        bm25_index = rag.build_bm25_index(chunks)
    except Exception:
        bm25_index = None
    return {
        "embeddings": embeddings,
        "chunks": chunks,
        "meta": meta,
        "bm25_index": bm25_index,
    }


@st.cache_resource(show_spinner="Preparing offline voice recognition...")
def load_cached_whisper(model_size: str, download_root_str: str) -> Any:
    from faster_whisper import WhisperModel

    Path(download_root_str).mkdir(parents=True, exist_ok=True)
    return WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8",
        download_root=download_root_str,
    )


def _wav_bytes_to_float32_mono_16k(audio_bytes: bytes) -> np.ndarray:
    """Decode PCM WAV bytes into a mono 16 kHz float32 NumPy array (bypasses PyAV)."""
    with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sample_width == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sample_width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    if sample_rate != 16000 and samples.size > 0:
        target_len = max(1, int(round(samples.size * 16000 / sample_rate)))
        samples = np.interp(
            np.linspace(0, samples.size - 1, target_len),
            np.arange(samples.size),
            samples,
        ).astype(np.float32)

    return samples


def transcribe_audio_bytes(
    audio_bytes: bytes,
    *,
    model_size: str,
    language: str,
) -> tuple[str, str]:
    """Transcribe recorded WAV bytes locally using faster-whisper."""
    audio_array = _wav_bytes_to_float32_mono_16k(audio_bytes)
    if audio_array.size == 0:
        return "", language if language != "auto" else "en"
    model = load_cached_whisper(model_size, str(DEFAULT_WHISPER_DIR))
    segments, info = model.transcribe(
        audio_array,
        language=None if language == "auto" else language,
        beam_size=1,
        vad_filter=True,
    )
    text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    detected = getattr(info, "language", None) or (language if language != "auto" else "en")
    return text, detected


@st.cache_resource(show_spinner=False)
def warm_ollama_once(embed_model: str, llm_model: str, ollama_url: str) -> bool:
    threading.Thread(
        target=rag.warm_models,
        kwargs={"embed_model": embed_model, "llm_model": llm_model, "ollama_url": ollama_url},
        daemon=True,
    ).start()
    return True


@st.cache_data(ttl=600, max_entries=128, show_spinner=False)
def cached_retrieve(
    question_norm: str,
    index_fp: tuple[float, float],
    index_dir_str: str,
    mode: str,
    top_k: int,
    embed_model: str,
    ollama_url: str,
) -> list[dict[str, Any]]:
    data = load_cached_index(index_dir_str, index_fp)
    return rag.retrieve(
        question_norm,
        data["embeddings"],
        data["chunks"],
        mode=mode,
        top_k=top_k,
        candidate_k=rag.DEFAULT_CANDIDATE_K,
        bm25_index=data["bm25_index"],
        embed_model=embed_model,
        ollama_url=ollama_url,
    )


@st.cache_data(ttl=15, show_spinner=False)
def check_ollama_status(ollama_url: str) -> bool:
    try:
        return requests.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=2).status_code == 200
    except requests.RequestException:
        return False


def _match_strength(src: dict[str, Any], mode: str) -> tuple[float, str]:
    if "rerank_score" in src:
        val = float(min(max(src["rerank_score"], 0.0), 1.0))
    elif mode == "bm25":
        val = min(max(float(src.get("bm25_score", src.get("score", 0.0))) / 10.0, 0.0), 1.0)
    elif "rrf_score" in src:
        val = min(max(float(src["rrf_score"]) / 0.035, 0.0), 1.0)
    else:
        val = min(max(float(src.get("dense_score", src.get("score", 0.0))), 0.0), 1.0)

    if val >= 0.70:
        return val, "Strong match"
    if val >= 0.35:
        return val, "Good match"
    return val, "Partial match"


@st.dialog("Settings", width="small")
def show_settings_dialog(user: dict[str, Any]) -> None:
    """Edit profile details, preferred theme, and account preferences."""
    uid = str(user.get("id") or "")
    current_name = str(user.get("name") or "User").strip()
    current_loc = str(user.get("location") or "").strip()
    current_theme = st.session_state.get("theme_mode", user.get("theme_mode", "dark"))
    is_local = user.get("provider") == "local"

    with st.form("settings_dialog_form", border=False):
        if is_local:
            new_name = st.text_input("Display name", value=current_name, key="dlg_set_name")
            new_loc = st.text_input(
                "State / District (optional)",
                value=current_loc,
                placeholder="e.g., Pune, Maharashtra",
                key="dlg_set_loc",
            )
        else:
            new_name = current_name
            new_loc = current_loc
            st.caption(f"Account: **{current_name}** ({user.get('email', '')})")

        new_theme = st.segmented_control(
            "Appearance",
            options=["light", "dark"],
            format_func=lambda m: "Light" if m == "light" else "Dark",
            default=current_theme if current_theme in ("light", "dark") else "dark",
            key="dlg_set_theme",
        )
        if new_theme is None:
            new_theme = current_theme

        if st.form_submit_button("Save settings", type="primary", width="stretch"):
            st.session_state.theme_mode = new_theme
            if is_local:
                updated = auth_db.update_user_profile(
                    uid,
                    name=new_name,
                    location=new_loc,
                    theme_mode=new_theme,
                )
                if updated is not None:
                    st.session_state.auth_user = {**user, **updated}
            else:
                st.session_state.auth_user = {**user, "theme_mode": new_theme}
            st.success("Settings saved.")
            st.rerun()


@st.dialog("Help & guide", width="medium")
def show_help_dialog(pdf_files: list[str]) -> None:
    """Show quick citizen help, badge meanings, and official portals."""
    st.markdown(
        "**How to use SarkarSahayak**\n"
        "- Type your question or tap the **microphone** icon in the chat box to speak in English, हिंदी, or मराठी.\n"
        "- You can describe your situation naturally (e.g., *\"I am a farmer looking for support\"*) and ask follow-up questions.\n"
        "- Voice audio is transcribed **offline on your device**."
    )
    st.markdown(
        "**Understanding reply badges**\n"
        "- **Verified from official documents:** Facts matched directly to the indexed PDFs — tap *View official sources* to read the exact page.\n"
        "- **General guidance:** Helpful direction when no PDF matches strongly. Always confirm exact amounts or deadlines on official portals.\n"
        "- **Instant reply:** Quick welcome/help responses."
    )
    st.markdown(
        "**Helpful official portals**\n"
        "- All schemes finder: https://www.myscheme.gov.in\n"
        "- PM-KISAN: https://pmkisan.gov.in · PM-JAY: https://pmjay.gov.in\n"
        "- PM Surya Ghar: https://pmsuryaghar.gov.in · PM Ujjwala: https://www.pmuy.gov.in\n"
        "- Maharashtra GR portal: https://gr.maharashtra.gov.in"
    )
    if pdf_files:
        with st.expander(f"Indexed official PDFs ({len(pdf_files)})", expanded=False):
            for fname in pdf_files:
                st.caption(f"• {fname}")


def _on_preferred_lang_change(user_id: str) -> None:
    new_lang = st.session_state.get("profile_lang_pref", "auto")
    if new_lang not in LANG_PREF_LABELS:
        new_lang = "auto"
    user = st.session_state.get("auth_user")
    if isinstance(user, dict):
        user["preferred_lang"] = new_lang
        if user.get("provider") == "local":
            try:
                auth_db.update_user_profile(user_id, preferred_lang=new_lang)
            except Exception:
                pass


@st.dialog("Official document excerpt", width="medium", position="right")
def show_source_drawer(src: dict[str, Any], mode: str) -> None:
    pct, label = _match_strength(src, mode)
    st.markdown(f"### {src['file']} — Page {src['page']}")
    with st.container(horizontal=True, gap="xsmall"):
        if src.get("chunk_type") == "table":
            st.badge("Table", icon=":material/table_chart:", color="blue")
        if src.get("ocr_used"):
            st.badge("Scanned page", icon=":material/scanner:", color="orange")
        st.badge(label, color="green" if pct >= 0.7 else "gray")
    st.progress(pct)
    st.markdown(src["text"])


def _render_sources(sources: list[dict[str, Any]], *, msg_id: str, mode: str) -> None:
    if not sources:
        return
    with st.expander(
        f"View official sources ({len(sources)})",
        icon=":material/menu_book:",
        expanded=False,
    ):
        for idx, src in enumerate(sources, start=1):
            pct, strength = _match_strength(src, mode)
            is_table = src.get("chunk_type") == "table"
            is_ocr = bool(src.get("ocr_used", False))

            with st.container(border=True, key=f"src_{msg_id}_{idx}"):
                left, right = st.columns([3, 1], vertical_alignment="center")
                with left:
                    st.markdown(f"**{src['file']} · Page {src['page']}**")
                    with st.container(horizontal=True, gap="xsmall"):
                        st.badge(strength, color="green" if pct >= 0.7 else "gray")
                        if is_table:
                            st.badge("Table", icon=":material/table_chart:", color="blue")
                        if is_ocr:
                            st.badge("Scanned page", icon=":material/scanner:", color="orange")
                with right:
                    st.button(
                        "Read full",
                        type="tertiary",
                        key=f"read_{msg_id}_{idx}",
                        on_click=show_source_drawer,
                        args=(src, mode),
                        width="stretch",
                    )

                st.progress(pct)
                preview = src["text"]
                if not is_table and len(preview) > 260:
                    preview = preview[:260].rstrip() + "..."
                st.markdown(preview)


def _on_feedback_change(user_id: str, msg: dict[str, Any]) -> None:
    rating = st.session_state.get(f"feedback_{msg['id']}")
    msg["feedback"] = rating
    try:
        auth_db.save_message_feedback(user_id, str(msg["id"]), rating)
    except Exception:
        pass


def _render_assistant_message(msg: dict[str, Any], *, user_id: str) -> None:
    lang_code = msg.get("language", "en")
    lang_label = LANGUAGE_LABELS.get(lang_code, lang_code)
    abstained = bool(msg.get("abstained"))
    is_quick = bool(msg.get("quick_reply"))
    grounded = bool(msg.get("grounded_in_docs", not abstained)) and not is_quick
    sources = msg.get("sources") or []
    dropped = msg.get("dropped_citations") or []

    st.markdown(msg["content"])
    with st.container(horizontal=True, gap="xsmall"):
        if is_quick:
            st.badge("Instant reply", icon=":material/bolt:", color="green")
        elif grounded and sources:
            st.badge("Verified from official documents", icon=":material/verified:", color="green")
        else:
            st.badge("General guidance", icon=":material/assistant:", color="blue")
        st.badge(lang_label, icon=":material/translate:", color="gray")

    if grounded and dropped:
        st.caption(
            "Note: An unverified reference was automatically removed so you only see confirmed sources."
        )

    if grounded and sources:
        _render_sources(sources, msg_id=msg["id"], mode=msg.get("mode", DEFAULT_SEARCH_MODE))

    fb_key = f"feedback_{msg['id']}"
    if fb_key not in st.session_state and msg.get("feedback") in (0, 1):
        st.session_state[fb_key] = int(msg["feedback"])
    rating = st.feedback(
        "thumbs",
        key=fb_key,
        persist_state="session",
        on_change=_on_feedback_change,
        args=(user_id, msg),
    )
    if rating is not None:
        st.caption("Thank you for your feedback." if rating == 1 else "Thanks — noted for review.")


def _init_chat_state(user_id: str) -> tuple[dict[str, list[dict[str, Any]]], str]:
    all_chats: dict[str, dict[str, list[dict[str, Any]]]] = st.session_state.setdefault("chats_by_user", {})
    if user_id not in all_chats:
        try:
            all_chats[user_id] = auth_db.load_user_chats(user_id)
        except Exception:
            all_chats[user_id] = {}
    chats = all_chats[user_id]
    if "chat_id" not in st.session_state or st.session_state.chat_id not in chats:
        new_id = uuid.uuid4().hex
        chats[new_id] = []
        st.session_state.chat_id = new_id
    return chats, st.session_state.chat_id


def _open_chat(chat_id: str) -> None:
    st.session_state.chat_id = chat_id


def _new_chat(user_id: str) -> None:
    all_chats = st.session_state.setdefault("chats_by_user", {})
    chats = all_chats.setdefault(user_id, {})
    current = st.session_state.get("chat_id")
    if current and current in chats and not chats.get(current):
        return
    new_id = uuid.uuid4().hex
    chats[new_id] = []
    st.session_state.chat_id = new_id


# ==============================================================================
# THEME & AUTHENTICATION GATE (Sign in / Register required)
# ==============================================================================
active_theme = _init_theme_mode()
_apply_theme_mode(active_theme)

oidc_providers = _get_oidc_providers()
current_user = _get_current_user()

if current_user is None:
    with st.container(horizontal=True, horizontal_alignment="right", key="top_right_theme"):
        _render_theme_button(key="theme_toggle_global")
    _render_login_page(oidc_providers)
    st.stop()


# --- Initialize per-user chat state & load admin-prepared official scheme index ---
current_user_id = str(current_user["id"])
chats, open_chat_id = _init_chat_state(current_user_id)
messages = chats[open_chat_id]

def _read_secret_or_env(key: str) -> str:
    """Read a non-placeholder secret from `.streamlit/secrets.toml` or environment."""
    val = ""
    try:
        raw = st.secrets.get(key)
        if isinstance(raw, str):
            val = raw.strip()
    except Exception:
        pass
    if not val:
        val = os.environ.get(key, "").strip()
    if not val or val.upper().startswith(("REPLACE_", "YOUR_", "PASTE_")):
        return ""
    return val


def _resolve_llm_backend() -> tuple[str, str, str]:
    """Select Gemini API, Anthropic API, or local Ollama fallback."""
    gemini_key = _read_secret_or_env("GEMINI_API_KEY")
    if gemini_key:
        model = _read_secret_or_env("GEMINI_MODEL") or rag.DEFAULT_GEMINI_MODEL
        return "gemini", gemini_key, model

    anthropic_key = _read_secret_or_env("ANTHROPIC_API_KEY")
    if anthropic_key:
        model = _read_secret_or_env("ANTHROPIC_MODEL") or rag.DEFAULT_ANTHROPIC_MODEL
        return "anthropic", anthropic_key, model

    return "ollama", "", rag.DEFAULT_LLM_MODEL


index_dir = Path(st.session_state.get("index_dir_override", str(DEFAULT_INDEX_DIR)))
ollama_url = rag.DEFAULT_OLLAMA_URL
llm_provider, llm_api_key, llm_model = _resolve_llm_backend()

index_data: dict[str, Any] | None = None
fp = _index_fingerprint(index_dir)
if fp != (0.0, 0.0):
    try:
        index_data = load_cached_index(str(index_dir), fp)
    except Exception:
        index_data = None

ollama_online = check_ollama_status(ollama_url)
assistant_online = (llm_provider in ("gemini", "anthropic")) or ollama_online
if ollama_online and index_data is not None and llm_provider == "ollama":
    warm_ollama_once(
        index_data["meta"].get("embed_model", rag.DEFAULT_EMBED_MODEL),
        llm_model,
        ollama_url,
    )


# --- Minimal citizen-friendly sidebar matching user wireframe ---
with st.sidebar:
    st.markdown("### Sarkar Sahayak")
    st.button(
        "New chat",
        icon=":material/add:",
        width="stretch",
        type="primary",
        on_click=_new_chat,
        args=(current_user_id,),
    )

    recent_ids = [cid for cid in reversed(list(chats.keys())) if chats[cid]]
    st.caption("Past search history")
    with st.container(height=360, border=True, gap=None):
        if recent_ids:
            for cid in recent_ids[:30]:
                first_text = chats[cid][0]["content"].strip().replace("\n", " ")
                title = first_text[:34] + ("..." if len(first_text) > 34 else "")
                label = f"**{title}**" if cid == open_chat_id else title
                st.button(
                    label,
                    type="tertiary",
                    wrap=False,
                    width="stretch",
                    key=f"chat_btn_{cid}",
                    on_click=_open_chat,
                    args=(cid,),
                )
        else:
            st.caption("No past searches yet.")

    with st.container(key="sidebar_profile_footer"):
        profile_name = str(current_user.get("name") or "User").strip()
        profile_email = str(current_user.get("email") or "").strip()
        _name_parts = [p for p in profile_name.split() if p]
        if not _name_parts:
            profile_initials = "U"
        elif len(_name_parts) == 1:
            profile_initials = _name_parts[0][:2].upper()
        else:
            profile_initials = (_name_parts[0][0] + _name_parts[-1][0]).upper()
        provider_label = "Verified SSO account" if current_user.get("provider") == "oidc" else "Signed-in account"

        safe_initials = html.escape(profile_initials)
        sidebar_pdf_files = index_data["meta"].get("pdf_files", []) if index_data is not None else []
        current_lang_pref = str(current_user.get("preferred_lang") or "auto")
        if current_lang_pref not in LANG_PREF_LABELS:
            current_lang_pref = "auto"

        with st.container(border=True, key="sidebar_profile_card"):
            pic_col, info_col, set_col = st.columns([0.9, 2.0, 1.3], vertical_alignment="center", gap="small")
            with pic_col:
                with st.container(key="profile_avatar_lg"):
                    st.html(
                        f'<div class="profile-avatar-circle" role="img" '
                        f'aria-label="Profile avatar {safe_initials}">{safe_initials}</div>'
                    )
            with info_col:
                st.markdown(f"**{profile_name}**")
            with set_col:
                with st.popover(
                    "",
                    icon=":material/settings:",
                    help="Settings",
                    width="stretch",
                ):
                    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                        st.html(
                            f'<div class="profile-avatar-circle-sm" role="img" '
                            f'aria-label="Profile avatar {safe_initials}">{safe_initials}</div>'
                        )
                        with st.container(gap=None):
                            st.markdown(f"**{profile_name}**")
                            if profile_email:
                                st.caption(profile_email)
                    st.caption(provider_label)
                    st.divider(gap="small")

                    st.button(
                        "Settings",
                        icon=":material/settings:",
                        type="tertiary",
                        width="stretch",
                        key="menu_settings_btn",
                        on_click=show_settings_dialog,
                        args=(current_user,),
                    )

                    _render_theme_button(key="sidebar_theme_toggle", width="stretch")

                    lang_keys = list(LANG_PREF_LABELS.keys())
                    st.selectbox(
                        "Language",
                        options=lang_keys,
                        index=lang_keys.index(current_lang_pref),
                        format_func=lambda code: LANG_PREF_LABELS[code],
                        key="profile_lang_pref",
                        on_change=_on_preferred_lang_change,
                        args=(current_user_id,),
                    )

                    st.button(
                        "Help",
                        icon=":material/help:",
                        type="tertiary",
                        width="stretch",
                        key="menu_help_btn",
                        on_click=show_help_dialog,
                        args=(sidebar_pdf_files,),
                    )

                    st.divider(gap="small")
                    st.button(
                        "Sign out",
                        icon=":material/logout:",
                        type="secondary",
                        width="stretch",
                        key="profile_signout_btn",
                        on_click=_sign_out,
                    )


# --- Calm, welcoming header ---
st.title("SarkarSahayak", text_alignment="center")
st.caption(
    "Ask anything or describe your situation in English, हिंदी, or मराठी — typed or by voice. "
    "I'll answer using official scheme documents when matched and guide you step by step.",
    text_alignment="center",
)

if not assistant_online:
    st.warning(
        "The assistant service is currently offline. Please try again in a moment.",
        icon=":material/power_off:",
        title="Service offline",
    )

st.space("small")


# --- Empty/admin-pending state ---
if index_data is None:
    st.info(
        "Official government scheme documents are being added to this system. "
        "Please check back once they are ready.",
        icon=":material/hourglass_top:",
        title="Service is being prepared",
    )


def _render_user_message(msg: dict[str, Any]) -> None:
    """Render a sent user message aligned cleanly on the right without clipping."""
    safe_text = html.escape(str(msg.get("content") or ""))
    voice_html = ""
    if msg.get("via_voice"):
        v_label = LANGUAGE_LABELS.get(msg.get("voice_lang", ""), "")
        cap = f"Voice ({html.escape(v_label)})" if v_label else "Voice"
        voice_html = f'<div class="user-msg-voice">🎤 {cap}</div>'
    if safe_text or voice_html:
        st.html(
            f'<div class="user-msg-row">'
            f'<div class="user-msg-bubble">{voice_html}{safe_text}</div>'
            f'</div>'
        )
    attachments = msg.get("attachments") or []
    if attachments:
        _, media_col = st.columns([1.4, 2.6])
        with media_col:
            for att in attachments:
                raw_bytes = att.get("bytes")
                name = str(att.get("name") or "attachment")
                kind = att.get("kind", "image")
                if raw_bytes:
                    if kind == "video":
                        st.video(raw_bytes)
                    else:
                        st.image(raw_bytes, caption=name, width="stretch")
                else:
                    icon = ":material/videocam:" if kind == "video" else ":material/image:"
                    st.caption(f"{icon} {name}")


# --- Replay chat history ---
for msg in messages:
    if msg["role"] == "user":
        _render_user_message(msg)
    else:
        with st.container(key=f"assistant_row_{msg['id']}"):
            with st.container(key=f"assistant_bubble_{msg['id']}"):
                with st.chat_message("assistant"):
                    _render_assistant_message(msg, user_id=current_user_id)


# --- Persistent bottom input (typed, media attachment, OR spoken offline via Whisper) ---
MEDIA_FILE_TYPES = ["png", "jpg", "jpeg", "webp", "gif", "mp4", "mov", "avi", "mkv", "webm"]
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

submission: ChatInputValue | str | None = st.chat_input(
    "Ask in English, हिंदी, or मराठी...",
    accept_file="multiple",
    file_type=MEDIA_FILE_TYPES,
    accept_audio=True,
    audio_sample_rate=16000,
    submit_mode="disable",
    disabled=(index_data is None) or (not assistant_online),
    key="chat_input",
)

prompt: str | None = None
via_voice = False
detected_voice_lang = ""
attached_media: list[dict[str, Any]] = []

if submission and index_data is not None:
    if isinstance(submission, str):
        typed_text = submission.strip()
        audio_file = None
        raw_files = []
    else:
        typed_text = (submission.text or "").strip()
        audio_file = submission.audio
        raw_files = list(getattr(submission, "files", None) or [])

    for f in raw_files:
        ext = Path(f.name).suffix.lower()
        kind = "video" if ext in VIDEO_EXTS else "image"
        attached_media.append(
            {
                "name": f.name,
                "kind": kind,
                "type": getattr(f, "type", "") or "",
                "bytes": f.getvalue(),
            }
        )

    transcript = ""
    if audio_file is not None:
        via_voice = True
        with st.spinner("Listening to your voice message..."):
            try:
                transcript, detected_voice_lang = transcribe_audio_bytes(
                    audio_file.getvalue(),
                    model_size="base",
                    language=str(current_user.get("preferred_lang") or "auto"),
                )
            except Exception as exc:
                st.error(f"Couldn't understand the audio: {exc}", title="Voice input error")

    combined = " ".join(part for part in (typed_text, transcript) if part).strip()
    if via_voice and not combined and not attached_media:
        st.warning(
            "I couldn't hear clear speech. Please try speaking closer to the mic or type your question.",
            icon=":material/mic_off:",
            title="No speech detected",
        )
    elif combined:
        prompt = combined
    elif attached_media:
        prompt = "Shared media"

# Quick-start suggestions when the chat is empty
if not messages and index_data is not None and assistant_online:
    slot = st.empty()
    with slot.container():
        st.space("small")
        st.caption("Try asking one of these:", text_alignment="center")
        with st.container(horizontal_alignment="center"):
            picked = st.pills(
                "Common questions",
                options=list(STARTER_PROMPTS.keys()),
                label_visibility="collapsed",
                key=f"starter_{open_chat_id}",
            )
    if picked:
        prompt = STARTER_PROMPTS[picked]
    if prompt:
        slot.empty()

if prompt and index_data is not None:
    user_msg_obj = {
        "id": uuid.uuid4().hex,
        "role": "user",
        "content": prompt,
        "via_voice": via_voice,
        "voice_lang": detected_voice_lang,
    }
    if attached_media:
        user_msg_obj["attachments"] = attached_media
    messages.append(user_msg_obj)
    chats[open_chat_id] = chats.pop(open_chat_id)
    try:
        db_user_msg = dict(user_msg_obj)
        if attached_media:
            db_user_msg["attachments"] = [
                {"name": a["name"], "kind": a["kind"], "type": a["type"]} for a in attached_media
            ]
        auth_db.save_chat_message(current_user_id, open_chat_id, db_user_msg)
    except Exception:
        pass

    _render_user_message(user_msg_obj)

    live_id = uuid.uuid4().hex
    with st.container(key=f"assistant_row_live_{live_id}"):
        with st.container(key=f"assistant_bubble_live_{live_id}"):
            with st.chat_message("assistant"):
                embed_model = index_data["meta"].get("embed_model", rag.DEFAULT_EMBED_MODEL)
                _lang_pref = str(current_user.get("preferred_lang") or "auto")
                lang = rag.detect_language(prompt) if _lang_pref == "auto" else _lang_pref
                msg_id = uuid.uuid4().hex
                num_pdfs = int(index_data["meta"].get("num_pdfs", 0))

                # Instant path for greetings, thanks, goodbyes, and help prompts (0s latency, zero false PDF matches).
                quick_text = rag.match_quick_reply(prompt, lang, num_docs=num_pdfs)
                if quick_text is not None:
                    quick_msg = {
                        "id": msg_id,
                        "role": "assistant",
                        "content": quick_text,
                        "language": lang,
                        "mode": "quick",
                        "abstained": False,
                        "quick_reply": True,
                        "grounded_in_docs": False,
                        "citations": [],
                        "dropped_citations": [],
                        "sources": [],
                    }
                    messages.append(quick_msg)
                    try:
                        auth_db.save_chat_message(current_user_id, open_chat_id, quick_msg)
                    except Exception:
                        pass
                    st.rerun()

                # Exclude the current prompt already appended at messages[-1]
                prior_history = [
                    {
                        "role": m["role"],
                        "content": m["content"],
                        "sources": m.get("sources") or [],
                    }
                    for m in messages[:-1]
                    if m.get("role") in ("user", "assistant") and m.get("content") and not m.get("quick_reply")
                ]
                retrieval_query = rag.build_retrieval_query(prompt, prior_history)
                retrieved: list[dict[str, Any]] | None = None

                active_search_mode = DEFAULT_SEARCH_MODE if ollama_online else "bm25"
                with st.spinner("Checking official scheme documents..."):
                    try:
                        retrieved = cached_retrieve(
                            retrieval_query.strip(),
                            fp,
                            str(index_dir),
                            active_search_mode,
                            DEFAULT_TOP_K,
                            embed_model,
                            ollama_url,
                        )
                    except Exception:
                        # Fall back to BM25 keyword search if local embedding server is unavailable.
                        try:
                            retrieved = rag.retrieve(
                                retrieval_query.strip(),
                                index_data["embeddings"],
                                index_data["chunks"],
                                mode="bm25",
                                top_k=DEFAULT_TOP_K,
                                bm25_index=index_data["bm25_index"],
                            )
                            active_search_mode = "bm25"
                        except Exception:
                            st.error(
                                "Sorry, I couldn't check the official documents right now. Please try again in a moment.",
                                title="Unable to answer right now",
                            )

                if retrieved is not None:
                    low_conf = not retrieved or rag.is_low_confidence(
                        retrieved[0],
                        active_search_mode,
                        min_score=DEFAULT_MIN_DENSE_SCORE,
                        min_rerank_score=DEFAULT_MIN_RERANK_SCORE,
                    )
                    scheme_mismatch = bool(retrieved) and rag.is_scheme_mismatch(retrieval_query, retrieved)
                    has_relevant_docs = not low_conf and not scheme_mismatch
                    doc_context = retrieved if has_relevant_docs else []
                    covered_schemes = index_data["meta"].get("pdf_files", [])
                    tone = rag.detect_tone(prompt)

                    system_prompt, user_prompt = rag.build_prompt(
                        prompt,
                        doc_context,
                        lang,
                        conversational=True,
                        has_relevant_docs=has_relevant_docs,
                        covered_schemes=covered_schemes,
                        tone=tone,
                        is_followup=bool(prior_history),
                    )
                    try:
                        # Devanagari uses more tokens per word than English, so prevent mid-word cutoff.
                        max_tokens = 280 if lang in ("mr", "hi") else rag.DEFAULT_NUM_PREDICT
                        if llm_provider in ("gemini", "anthropic"):
                            max_tokens = max(max_tokens, 700)
                        stream = rag.generate_llm_stream(
                            system_prompt,
                            user_prompt,
                            provider=llm_provider,
                            api_key=llm_api_key,
                            model=llm_model,
                            ollama_url=ollama_url,
                            num_predict=max_tokens,
                            temperature=0.0,
                            conversation_history=prior_history,
                        )
                        raw_answer = str(st.write_stream(stream)).strip()
                        cleaned_answer, valid_citations, dropped_citations = rag.verify_citations(
                            raw_answer,
                            doc_context,
                        )
                        final_answer = (
                            cleaned_answer.strip()
                            if cleaned_answer.strip()
                            else rag.IDK_MESSAGES.get(lang, rag.IDK_MESSAGES["en"])
                        )
                        assistant_msg = {
                            "id": msg_id,
                            "role": "assistant",
                            "content": final_answer,
                            "language": lang,
                            "mode": active_search_mode,
                            "abstained": False,
                            "quick_reply": False,
                            "grounded_in_docs": has_relevant_docs,
                            "citations": valid_citations,
                            "dropped_citations": dropped_citations,
                            "sources": doc_context,
                        }
                        messages.append(assistant_msg)
                        try:
                            auth_db.save_chat_message(current_user_id, open_chat_id, assistant_msg)
                        except Exception:
                            pass
                        st.rerun()
                    except Exception as exc:
                        st.error(
                            f"Sorry, I couldn't finish writing the answer right now: {exc}",
                            title="Unable to answer right now",
                        )
