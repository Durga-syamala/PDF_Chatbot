"""Friendly errors: the UI never shows a stack trace."""
from __future__ import annotations
import logging
from contextlib import contextmanager

import streamlit as st

from pdfi.services import PdfiError

_log = logging.getLogger("pdfi.ui")


@contextmanager
def friendly(on_error=None):
    try:
        yield
    except PdfiError as e:
        st.error(str(e), icon=":material/error:")
        if on_error:
            on_error(e)
    except Exception:  # noqa: BLE001 - last line of defence for the UI
        _log.exception("unexpected UI error")
        st.error("Something went wrong. Please try again; the details were written to the log.",
                 icon=":material/error:")
        if on_error:
            on_error(None)
