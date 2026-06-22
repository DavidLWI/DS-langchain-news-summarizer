# 📰 News Summarizer

A local news summarization app powered by **DeepSeek** and **LangChain**, built with Streamlit. Fetch breaking news by category, read AI-generated summaries, and have focused conversations about individual stories.

## Features

- **Preset categories**: US Trading News, Technology News, World News, or any custom topic
- **Reading modes**: Beginner-Friendly (explains terms and context) or Concise
- **Language**: Traditional Chinese (default) or English
- **Per-article Deep Dive**: chat with the AI about a specific story in an isolated context window — switch stories without losing conversation history
- **Per-category caching**: switching back to a previously fetched category restores it instantly without a re-fetch
- **Source credibility score**: domain-based reliability rating (0–100) displayed on every card
- **Sentiment analysis**: positive / negative / neutral with a one-line reason

## Requirements

- Python 3.10+
- A [DeepSeek API key](https://platform.deepseek.com) (required)
- A [Tavily API key](https://tavily.com) (optional — falls back to DuckDuckGo if absent)

## Setup

```bash
# 1. Clone / navigate to the project
cd news-summarizer

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API keys
cp .env.example .env
# Edit .env and fill in DEEPSEEK_API_KEY (and optionally TAVILY_API_KEY)

# 4. Run
streamlit run app.py
```

## Usage

1. Pick a **Category** and **Reading mode** in the sidebar
2. Click **🔍 Fetch News** — DeepSeek summarizes the latest stories (last 24 h)
3. Browse the card grid; click **🔍 Deep Dive** to open a chat about that story
4. Use the **← Back** button to return to the list; your conversation is saved
5. Switch categories freely — previously fetched results are cached and restored instantly

## Project structure

```
news-summarizer/
├── app.py          # Streamlit UI and session state
├── pipeline.py     # LangChain chains: fetch, summarize, overview, chat
├── requirements.txt
└── .env.example
```

## News sources

- **With Tavily API key**: real-time indexed news, last 24 hours (`days=1`)
- **Without key**: DuckDuckGo News search, last 24 hours (`timelimit="d"`), with automatic weekly and all-time fallbacks if no same-day results are found
