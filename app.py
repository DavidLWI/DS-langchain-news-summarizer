"""News Summarizer — Streamlit UI with per-article chat history."""

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from pipeline import chat_about_news, fetch_news, generate_overview, summarize_news

st.set_page_config(page_title="News Summarizer", page_icon="📰", layout="wide")

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

def _init_state():
    defaults = {
        # news_cache: {category_key: {"items": [...], "overview": "...", "chat_histories": {...}}}
        # category_key = f"{category}|{mode}" so mode changes don't serve stale content
        "news_cache": {},
        "active_news_id": None,
        "loading": False,
        "category": "US Trading News",
        "language": "繁體中文",
        "mode": "beginner",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SENTIMENT_EMOJI = {"positive": "🟢", "negative": "🔴", "neutral": "🟡"}
_PRESETS = ["US Trading News", "Technology News", "World News", "Custom"]


def _credibility_stars(score: int) -> str:
    filled = round(score / 20)
    return "★" * filled + "☆" * (5 - filled)


def _cache_key(category: str, mode: str) -> str:
    return f"{category}|{mode}"


def _current_cache() -> dict:
    key = _cache_key(st.session_state.category, st.session_state.mode)
    return st.session_state.news_cache.get(key, {})


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("📰 News Summarizer")
    st.markdown("---")

    def _on_category_change():
        st.session_state.active_news_id = None

    preset = st.radio("Category", _PRESETS, key="category", on_change=_on_category_change)

    language = st.selectbox("Language / 語言", ["繁體中文", "English"],
                            index=0 if st.session_state.language == "繁體中文" else 1)
    st.session_state.language = language

    mode_label = st.radio("Reading mode", ["Beginner-Friendly", "Concise"],
                          index=0 if st.session_state.mode == "beginner" else 1,
                          help="Beginner-Friendly explains terms and context; great if the topic is new to you")
    new_mode = "concise" if mode_label == "Concise" else "beginner"
    if new_mode != st.session_state.mode:
        st.session_state.active_news_id = None
    st.session_state.mode = new_mode

    custom_query = ""
    if preset == "Custom":
        custom_query = st.text_input("Enter your topic", key="custom_query",
                                     placeholder="e.g. AI regulation Europe")
        st.session_state._custom_query = custom_query

    fetch_disabled = preset == "Custom" and not custom_query.strip()

    def _trigger_fetch():
        st.session_state.loading = True
        st.session_state.active_news_id = None

    st.button("🔍 Fetch News", use_container_width=True, disabled=fetch_disabled,
              on_click=_trigger_fetch)

    cache = _current_cache()
    if cache.get("items"):
        st.markdown("---")
        st.caption(f"{len(cache['items'])} stories loaded")
        if st.session_state.active_news_id is not None:
            article = cache["items"][st.session_state.active_news_id]
            st.caption(f"💬 Chatting about:\n**{article['title'][:60]}...**")

# ---------------------------------------------------------------------------
# Fetch + summarize
# ---------------------------------------------------------------------------

_READ_MSGS = ["📖 Reading", "🔍 Analyzing", "✍️ Summarizing", "🧠 Processing", "💡 Distilling"]

if st.session_state.loading:
    category = st.session_state.category
    mode = st.session_state.mode
    query = st.session_state.get("_custom_query", "") if category == "Custom" else ""

    with st.status("🤖 DeepSeek is on it…", expanded=True) as status:
        st.write("📡 Fetching latest stories…")
        raw = fetch_news(category, query)
        st.write(f"Found **{len(raw)}** articles — starting analysis…")

        _slot = st.empty()
        def _on_progress(i, title):
            _slot.write(f"{_READ_MSGS[i % len(_READ_MSGS)]} · _{title[:60]}…_")

        items = summarize_news(raw, category, st.session_state.language, mode, on_progress=_on_progress)
        _slot.empty()

        st.write("🗞️ Writing overview…")
        overview = generate_overview(items, category, st.session_state.language, mode)
        status.update(label="✅ Done!", state="complete", expanded=False)

    st.session_state.news_cache[_cache_key(category, mode)] = {
        "items": items,
        "overview": overview,
        "chat_histories": {},
    }
    st.session_state.loading = False
    st.rerun()

# ---------------------------------------------------------------------------
# Resolve current data
# ---------------------------------------------------------------------------

cache = _current_cache()
news_items = cache.get("items", [])
overview = cache.get("overview", "")
chat_histories = cache.get("chat_histories", {})

# ---------------------------------------------------------------------------
# View: Chat for a single news item
# ---------------------------------------------------------------------------

if st.session_state.active_news_id is not None and news_items:
    nid = st.session_state.active_news_id
    article = news_items[nid]
    history = chat_histories.setdefault(nid, [])

    if st.button("← Back to News List"):
        st.session_state.active_news_id = None
        st.rerun()

    sentiment_emoji = _SENTIMENT_EMOJI.get(article["sentiment"], "🟡")
    st.markdown(f"## 💬 {article['title']}")
    cols = st.columns([1, 1, 1, 2])
    cols[0].markdown(f"**Source:** {article['source']}")
    cols[1].markdown(f"**Published:** {article['published_date']}")
    cols[2].markdown(f"{sentiment_emoji} {article['sentiment'].capitalize()}")
    cols[3].markdown(f"⭐ Credibility: {_credibility_stars(article['credibility'])} ({article['credibility']}/100)")
    st.markdown(f"> {article['summary']}")
    st.markdown(f"[🔗 Read full article]({article['url']})")
    st.divider()

    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    with st.form(key=f"chat_form_{nid}", clear_on_submit=True):
        user_input = st.text_input("Ask anything about this story…", label_visibility="collapsed",
                                   placeholder="Ask anything about this story…")
        submitted = st.form_submit_button("Send →", use_container_width=True)
    if submitted and user_input.strip():
        history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
        with st.chat_message("assistant"):
            response = st.write_stream(
                chat_about_news(article, history[:-1], user_input, st.session_state.language)
            )
        history.append({"role": "assistant", "content": response})
        # Write back into cache
        st.session_state.news_cache[_cache_key(st.session_state.category, st.session_state.mode)]["chat_histories"][nid] = history

# ---------------------------------------------------------------------------
# View: News list
# ---------------------------------------------------------------------------

elif news_items:
    st.markdown(f"# Today's Major News: {st.session_state.category}")

    if overview:
        st.info(overview)

    st.divider()
    st.markdown("### Stories")

    cols = st.columns(2)
    for i, item in enumerate(news_items):
        sentiment_emoji = _SENTIMENT_EMOJI.get(item["sentiment"], "🟡")
        has_history = bool(chat_histories.get(i))

        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(f"**{item['title']}**")
                st.caption(
                    f"🕐 {item['published_date']}  ·  "
                    f"📡 {item['source']}  ·  "
                    f"⭐ {_credibility_stars(item['credibility'])} ({item['credibility']}/100)"
                )
                st.markdown(item["summary"])
                st.caption(
                    f"{sentiment_emoji} **{item['sentiment'].capitalize()}** — {item['sentiment_reason']}"
                )
                btn_cols = st.columns([1, 1])
                btn_cols[0].link_button("🔗 Read More", item["url"], use_container_width=True)
                label = "💬 Continue Chat" if has_history else "🔍 Deep Dive"
                if btn_cols[1].button(label, key=f"dive_{i}", use_container_width=True):
                    st.session_state.active_news_id = i
                    st.rerun()

# ---------------------------------------------------------------------------
# View: Welcome screen
# ---------------------------------------------------------------------------

else:
    st.markdown("# 📰 News Summarizer")
    st.markdown(
        "Select a category in the sidebar and click **🔍 Fetch News** to get started.\n\n"
        "- **US Trading News** — Market-moving stories: Fed, earnings, M&A, macro\n"
        "- **Technology News** — Major tech industry developments\n"
        "- **World News** — Global significant events\n"
        "- **Custom** — Any topic you want\n\n"
        "Each story gets a **Deep Dive** button for an isolated AI chat — "
        "switch between stories without losing your conversation history."
    )
