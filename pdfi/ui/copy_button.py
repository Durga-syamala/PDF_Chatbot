"""One-click Copy button (Streamlit has none built in). Declared once at import time."""
from __future__ import annotations
import streamlit as st

_COPY = st.components.v2.component(
    "pdfi_copy_button",
    html='<button id="b" type="button" aria-label="Copy answer to clipboard"><span id="t">Copy</span></button>',
    css="""
button { font: inherit; font-size: 0.85rem; cursor: pointer; padding: 0.15rem 0.6rem;
         border: 1px solid var(--st-border-color, #ccc); border-radius: 0.5rem;
         background: transparent; color: var(--st-text-color, inherit); }
button:hover { border-color: var(--st-primary-color, #ff4b4b); color: var(--st-primary-color, #ff4b4b); }
button:focus-visible { outline: 2px solid var(--st-primary-color, #ff4b4b); outline-offset: 2px; }
""",
    js="""
export default function (component) {
  const { data, parentElement } = component
  const b = parentElement.querySelector('#b'), t = parentElement.querySelector('#t')
  b.onclick = async () => {
    try { await navigator.clipboard.writeText(data.text) }
    catch (e) {
      const a = document.createElement('textarea'); a.value = data.text
      document.body.appendChild(a); a.select(); document.execCommand('copy'); a.remove()
    }
    t.textContent = 'Copied'; setTimeout(() => { t.textContent = 'Copy' }, 1500)
  }
}
""",
)


def copy_button(text: str, key: str) -> None:
    _COPY(data={"text": text}, key=key, width="content")
