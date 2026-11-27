import html
import re
import time

import streamlit as st

from src import config
from src.rag import RAGBot

st.set_page_config(page_title=config.APP_NAME, page_icon="🪙", layout="centered")

# ---------------------------------------------------------------- styling
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
.stApp { background: radial-gradient(1200px 500px at 50% -10%, #1d1a10 0%, #0b0c0f 55%); }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDeployButton"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 820px; padding-top: 2.2rem; padding-bottom: 6rem; }

/* hero */
.hero { text-align: center; padding: 2.2rem 0 1.2rem; }
.hero .coin { font-size: 3rem; filter: drop-shadow(0 0 18px rgba(212,175,55,.45)); }
.hero h1 { font-family: 'Playfair Display', serif; font-size: 3rem; margin: .2rem 0 .3rem;
  background: linear-gradient(90deg, #f3e2a0, #d4af37 55%, #a8801f); -webkit-background-clip: text;
  -webkit-text-fill-color: transparent; letter-spacing: .5px; }
.hero p { color: #a8a392; font-size: 1.05rem; margin: 0; }
.badge-row { display:flex; gap:.5rem; justify-content:center; flex-wrap:wrap; margin-top:1rem; }
.badge { border:1px solid #2c2a1d; background:#15140e; color:#cdbd7a; padding:.25rem .7rem;
  border-radius:999px; font-size:.78rem; }

/* compact header once chatting */
.mini { display:flex; align-items:center; gap:.6rem; padding-bottom:.8rem; border-bottom:1px solid #22252d; margin-bottom:1rem; }
.mini .t { font-family:'Playfair Display',serif; font-size:1.5rem; font-weight:700; color:#e8c95a; }
.mini .s { color:#8d8979; font-size:.85rem; }

/* suggestion cards (buttons) */
div.stButton > button { width: 100%; text-align: left; background: #14161b; color: #e9e5d6;
  border: 1px solid #262a33; border-radius: 14px; padding: .9rem 1rem; min-height: 4.2rem;
  transition: all .15s ease; font-size: .93rem; line-height: 1.35; }
div.stButton > button:hover { border-color: #d4af37; background: #1a1b16; transform: translateY(-2px);
  box-shadow: 0 6px 20px rgba(212,175,55,.12); color: #fff; }
div.stButton > button:focus { box-shadow: none; border-color: #d4af37; }

/* chat */
[data-testid="stChatMessage"] { background: #12141a; border: 1px solid #23262e; border-radius: 16px;
  padding: 1rem 1.1rem; margin-bottom: .8rem; }
[data-testid="stChatMessage"] p { line-height: 1.65; }
[data-testid="stChatInput"] { border-radius: 14px; }

/* sources */
.src-wrap { margin-top:.4rem; }
.src { border:1px solid #262a33; background:#0f1116; border-radius:12px; padding:.7rem .85rem; margin:.45rem 0; }
.src .h { display:flex; justify-content:space-between; align-items:center; gap:.6rem; }
.src .n { color:#e8c95a; font-weight:600; font-size:.85rem; }
.src .m { color:#8d8979; font-size:.72rem; white-space:nowrap; }
.bar { height:4px; background:#222530; border-radius:4px; margin:.45rem 0 .5rem; overflow:hidden; }
.bar > div { height:100%; background:linear-gradient(90deg,#a8801f,#f3e2a0); }
.src .x { color:#b3afa0; font-size:.82rem; line-height:1.5; }

[data-testid="stSidebar"] { background:#0e1014; border-right:1px solid #1e2128; }
.disc { color:#7c786a; font-size:.76rem; text-align:center; margin-top:1.4rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- helpers
@st.cache_resource(show_spinner="Loading knowledge base...")
def get_bot() -> RAGBot:
    return RAGBot()


def pretty_source(name: str) -> str:
    base = re.sub(r"\.(md|txt)$", "", name)
    if base.startswith("web_"):
        return "Website · " + base[4:].replace("-", " ").replace("_", " ")
    base = re.sub(r"^\d+[_-]*", "", base)
    return base.replace("_", " ").replace("-", " ").title()


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    top = max(s["score"] for s in sources) or 1.0
    cards = []
    for i, s in enumerate(sources, 1):
        pct = int(max(8, min(100, s["score"] / top * 100)))
        text = html.escape(s["text"])
        cards.append(
            f'<div class="src"><div class="h"><span class="n">[{i}] {html.escape(pretty_source(s["source"]))}</span>'
            f'<span class="m">match {s["score"]:.2f}</span></div>'
            f'<div class="bar"><div style="width:{pct}%"></div></div>'
            f'<div class="x">{text}</div></div>'
        )
    with st.expander(f"📚 Sources ({len(sources)})"):
        st.markdown(f'<div class="src-wrap">{"".join(cards)}</div>', unsafe_allow_html=True)


def stream_words(text: str):
    for tok in re.findall(r"\S+\s*", text):
        yield tok
        time.sleep(0.012)


# ---------------------------------------------------------------- state
bot = get_bot()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "queued" not in st.session_state:
    st.session_state.queued = None

SUGGESTIONS = [
    ("🪙", "What is a gold token?"),
    ("🏅", "What is BIGOD and how is it backed by gold?"),
    ("⛓️", "What is blockchain, and what is BNB Chain?"),
    ("⚠️", "What are the risks of holding gold tokens?"),
    ("🌐", "What is Web3 and how do gold tokens fit in?"),
]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f"### 🪙 {config.APP_NAME}")
    st.caption(
        "A retrieval-augmented chatbot: it searches a curated knowledge base, then answers "
        "using only what it found, with citations."
    )
    st.markdown("**How it works**")
    st.markdown("1. Your question is matched against the knowledge base\n"
                "2. The best passages are sent to the LLM\n"
                "3. The answer cites its sources")
    st.divider()
    n_chunks = len(bot.retriever.chunks)
    n_docs = len({c["source"] for c in bot.retriever.chunks})
    st.caption(f"📄 {n_docs} documents · {n_chunks} passages")
    st.caption(f"🔎 retrieval: {bot.retriever.backend}")
    if st.button("🗑️  Clear conversation"):
        st.session_state.messages = []
        st.rerun()
    st.markdown('<div class="disc">Educational information only.<br>Not financial advice.</div>',
                unsafe_allow_html=True)

# ---------------------------------------------------------------- header / landing
if not st.session_state.messages:
    st.markdown(
        f"""
<div class="hero">
  <div class="coin">🪙</div>
  <h1>{config.APP_NAME}</h1>
  <p>{config.APP_TAGLINE}</p>
  <div class="badge-row">
    <span class="badge">Gold-backed tokens</span><span class="badge">Blockchain basics</span>
    <span class="badge">Web3</span>
    <span class="badge">BIGOD explained</span><span class="badge">Cited answers</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
    cols = st.columns(2)
    for i, (icon, q) in enumerate(SUGGESTIONS):
        if cols[i % 2].button(f"{icon}  {q}", key=f"sug{i}"):
            st.session_state.queued = q
            st.rerun()
else:
    st.markdown(
        f'<div class="mini"><span style="font-size:1.6rem">🪙</span>'
        f'<div><div class="t">{config.APP_NAME}</div><div class="s">{config.APP_TAGLINE}</div></div></div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- history
for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🪙" if m["role"] == "assistant" else "🙂"):
        st.markdown(m["content"])
        render_sources(m.get("sources", []))

# ---------------------------------------------------------------- input
prompt = st.chat_input("Ask about gold tokens, blockchain or BIGOD...")
if st.session_state.queued:
    prompt = st.session_state.queued
    st.session_state.queued = None

if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🙂"):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar="🪙"):
        with st.spinner("Searching the knowledge base..."):
            ans = bot.ask(prompt, history)
        st.write_stream(stream_words(ans.text))
        srcs = [{"source": h.source, "score": h.score, "text": h.text} for h in ans.sources]
        render_sources(srcs)
    st.session_state.messages.append({"role": "assistant", "content": ans.text, "sources": srcs})
