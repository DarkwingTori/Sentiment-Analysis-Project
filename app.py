"""
Sentiment Analyzer — Interactive Streamlit Dashboard
Real-time Reddit sentiment analysis using VADER NLP.

Run with:
    streamlit run app.py

Modes:
  - Sample Data (CSV): Uses bundled AskReddit or Yelp review CSVs. No API setup needed.
  - Live Reddit (PRAW): Fetches live posts from any subreddit. Requires .env credentials.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import datetime
from pathlib import Path

from core.analyzer import SentimentAnalyzer
from core.reddit_client import RedditClient
from core.data_loader import (
    load_reddit_csv,
    load_reviews_csv,
    posts_to_dataframe,
)


# ===== PAGE CONFIG =====
st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ===== CACHED RESOURCES =====

@st.cache_resource
def get_analyzer() -> SentimentAnalyzer:
    """Single VADER analyzer instance for the app lifetime."""
    return SentimentAnalyzer()


@st.cache_resource
def get_reddit_client() -> RedditClient:
    """Single Reddit client instance. is_configured is False if .env not set."""
    return RedditClient()


@st.cache_data
def load_sample_reddit(sample_n: int = 200):
    """Cached CSV load — reads disk only once per sample size."""
    data_path = Path(__file__).parent / "data" / "sample_askreddit.csv"
    return load_reddit_csv(str(data_path), sample_n=sample_n)


@st.cache_data
def load_sample_reviews(sample_n: int = 200):
    """Cached reviews CSV load."""
    data_path = Path(__file__).parent / "data" / "sample_reviews.csv"
    return load_reviews_csv(str(data_path), sample_n=sample_n)


# ===== SESSION STATE INITIALIZATION =====
# Pattern mirrors PawPal+ app.py — check before assigning defaults
if "results" not in st.session_state:
    st.session_state.results = []
if "stats" not in st.session_state:
    st.session_state.stats = None
if "analysis_ran" not in st.session_state:
    st.session_state.analysis_ran = False
if "last_mode" not in st.session_state:
    st.session_state.last_mode = ""


# ===== SIDEBAR =====
with st.sidebar:
    st.title("📊 Sentiment Analyzer")
    st.markdown("Powered by **VADER NLP**")
    st.divider()

    data_mode = st.radio(
        "Data Source",
        ["Sample Data (CSV)", "Live Reddit (PRAW)"],
        key="mode_radio",
    )

    st.divider()

    # --- Live Reddit controls ---
    if data_mode == "Live Reddit (PRAW)":
        reddit_client = get_reddit_client()
        config = reddit_client.get_config_status()

        if config["configured"]:
            st.success(config["message"])
        else:
            st.error("Reddit API not configured.")
            st.info(config["message"])
            with st.expander("Quick setup guide"):
                st.markdown(
                    "1. Go to [reddit.com/prefs/apps](https://www.reddit.com/prefs/apps)\n"
                    "2. Create a **script** app\n"
                    "3. Copy `.env.example` → `.env` and fill in your values\n"
                    "4. Restart the app"
                )

        subreddit_input = st.text_input(
            "Subreddit",
            value="AskReddit",
            placeholder="e.g. technology, worldnews",
            key="subreddit_input",
        )
        fetch_mode = st.selectbox(
            "Fetch mode",
            ["Hot", "New", "Search"],
            key="fetch_mode_select",
        )
        search_query = ""
        if fetch_mode == "Search":
            search_query = st.text_input(
                "Search query",
                placeholder="e.g. artificial intelligence",
                key="search_query_input",
            )
        post_limit = st.slider(
            "Number of posts",
            min_value=5, max_value=100, value=25,
            key="post_limit_slider",
        )

    # --- Sample Data controls ---
    else:
        dataset_choice = st.selectbox(
            "Dataset",
            ["AskReddit (CSV)", "Yelp Reviews (CSV)"],
            key="dataset_select",
        )
        sample_size = st.slider(
            "Sample size",
            min_value=10, max_value=500, value=100,
            key="sample_size_slider",
        )

    st.divider()
    analyze_btn = st.button(
        "Analyze Sentiment",
        use_container_width=True,
        type="primary",
        key="analyze_btn",
    )

    st.divider()
    st.caption("VADER: Hutto & Gilbert (2014)")
    st.caption("Data: Reddit (PRAW) or local CSV")


# ===== PAGE TITLE =====
st.title("Sentiment Analyzer")
st.markdown(
    "Real-time social media sentiment analysis using "
    "**VADER NLP** — built for transparency and interpretability."
)


# ===== ANALYSIS TRIGGER =====
if analyze_btn:
    analyzer = get_analyzer()
    posts = []
    reviews_df = None

    with st.spinner("Fetching data and analyzing sentiment..."):

        # --- Live Reddit path ---
        if data_mode == "Live Reddit (PRAW)":
            reddit_client = get_reddit_client()
            if not reddit_client.is_configured:
                st.error(
                    "Reddit credentials are not configured. "
                    "Switch to Sample Data mode or set up your .env file."
                )
                st.stop()

            try:
                subreddit = st.session_state.get("subreddit_input", "AskReddit")
                limit = st.session_state.get("post_limit_slider", 25)
                mode = st.session_state.get("fetch_mode_select", "Hot")

                if mode == "Hot":
                    posts = reddit_client.fetch_hot_posts(subreddit, limit)
                elif mode == "New":
                    posts = reddit_client.fetch_new_posts(subreddit, limit)
                else:
                    query = st.session_state.get("search_query_input", "")
                    if not query:
                        st.error("Enter a search query to use Search mode.")
                        st.stop()
                    posts = reddit_client.fetch_search_posts(query, subreddit, limit)

            except ConnectionError as e:
                st.error(f"Reddit API error: {e}")
                st.stop()

            texts = [p.get_full_text() for p in posts]
            sources = ["reddit"] * len(posts)
            metadata = [
                {
                    "post_score": p.score,
                    "num_comments": p.num_comments,
                    "created_utc": p.created_utc,
                    "post_id": p.post_id,
                    "author": p.author,
                }
                for p in posts
            ]

        # --- Sample CSV path ---
        else:
            choice = st.session_state.get("dataset_select", "AskReddit (CSV)")
            size = st.session_state.get("sample_size_slider", 100)

            if choice == "AskReddit (CSV)":
                try:
                    posts = load_sample_reddit(sample_n=size)
                except FileNotFoundError:
                    st.error(
                        "Sample data file not found. "
                        "Run `python scripts/prepare_data.py` or check the `data/` folder."
                    )
                    st.stop()
                texts = [p.get_full_text() for p in posts]
                sources = ["reddit"] * len(posts)
                metadata = [
                    {
                        "post_score": p.score,
                        "num_comments": p.num_comments,
                        "created_utc": p.created_utc,
                        "post_id": p.post_id,
                        "author": p.author,
                    }
                    for p in posts
                ]

            else:  # Yelp Reviews
                try:
                    reviews_df = load_sample_reviews(sample_n=size)
                except FileNotFoundError:
                    st.error(
                        "Sample reviews file not found. "
                        "Check the `data/` folder."
                    )
                    st.stop()
                texts = reviews_df["text"].tolist()
                sources = ["review"] * len(texts)
                metadata = [
                    {"post_id": str(reviews_df.iloc[i]["review_id"])}
                    for i in range(len(texts))
                ]

        # --- Run VADER ---
        results = analyzer.analyze_batch(texts, sources=sources, metadata=metadata)
        stats = analyzer.aggregate_stats(results)

    st.session_state.results = results
    st.session_state.stats = stats
    st.session_state.analysis_ran = True
    st.session_state.last_mode = data_mode
    st.rerun()


# ===== PRE-ANALYSIS STATE =====
if not st.session_state.analysis_ran or not st.session_state.results:
    st.info(
        "Configure your settings in the sidebar, then click **Analyze Sentiment** to begin."
    )
    st.markdown("---")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("**Mode 1: Sample Data**")
        st.markdown(
            "Use bundled AskReddit or Yelp review CSVs. "
            "No API setup required — great for demos."
        )
    with col_b:
        st.markdown("**Mode 2: Live Reddit**")
        st.markdown(
            "Fetch real posts from any subreddit via PRAW. "
            "Requires a free Reddit API credential setup."
        )
    with col_c:
        st.markdown("**AI Transparency**")
        st.markdown(
            "Every score includes a plain-English explanation, "
            "model limitations, and VADER's scoring rules."
        )
    st.stop()


# ===== SECTION 1: KPI METRICS =====
stats = st.session_state.stats
results = st.session_state.results

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Posts Analyzed", stats.total_analyzed)
with col2:
    delta_color = "normal" if stats.avg_compound >= 0 else "inverse"
    st.metric("Avg Compound Score", f"{stats.avg_compound:.3f}")
with col3:
    st.metric("Positive", f"{stats.positive_pct:.1f}%", delta=f"{stats.positive_count} posts")
with col4:
    st.metric("Negative", f"{stats.negative_pct:.1f}%", delta=f"{stats.negative_count} posts")


st.divider()


# ===== SECTION 2: CHARTS =====
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("Sentiment Distribution")
    dist_data = pd.DataFrame({
        "Sentiment": ["Positive", "Neutral", "Negative"],
        "Count": [stats.positive_count, stats.neutral_count, stats.negative_count],
    })
    fig_bar = px.bar(
        dist_data,
        x="Sentiment",
        y="Count",
        color="Sentiment",
        color_discrete_map={
            "Positive": "#2ecc71",
            "Neutral": "#95a5a6",
            "Negative": "#e74c3c",
        },
        text="Count",
    )
    fig_bar.update_traces(textposition="outside")
    fig_bar.update_layout(showlegend=False, margin=dict(t=20, b=20))
    st.plotly_chart(fig_bar, use_container_width=True)


with chart_col2:
    st.subheader("Sentiment Over Time")
    time_results = [r for r in results if r.created_utc and r.created_utc > 0]
    if time_results:
        time_df = pd.DataFrame({
            "datetime": [
                datetime.utcfromtimestamp(r.created_utc) for r in time_results
            ],
            "compound": [r.compound for r in time_results],
            "label": [r.label for r in time_results],
        }).sort_values("datetime")

        fig_line = px.scatter(
            time_df,
            x="datetime",
            y="compound",
            color="label",
            color_discrete_map={
                "POSITIVE": "#2ecc71",
                "NEUTRAL": "#95a5a6",
                "NEGATIVE": "#e74c3c",
            },
            trendline="lowess",
            trendline_color_override="#3498db",
            labels={"compound": "Compound Score", "datetime": "Date"},
        )
        fig_line.add_hline(y=0.05, line_dash="dash", line_color="#aaa", annotation_text="+threshold")
        fig_line.add_hline(y=-0.05, line_dash="dash", line_color="#aaa", annotation_text="-threshold")
        fig_line.update_layout(showlegend=True, margin=dict(t=20, b=20))
        st.plotly_chart(fig_line, use_container_width=True)
    else:
        st.info("No timestamp data available for time-series chart.")


# ===== SECTION 3: SCATTER PLOT (Reddit only) =====
reddit_results = [r for r in results if r.source == "reddit" and r.post_score is not None]
if reddit_results:
    st.subheader("Reddit Score vs Sentiment")
    scatter_df = pd.DataFrame({
        "Post Score (Upvotes)": [r.post_score for r in reddit_results],
        "Compound Sentiment": [r.compound for r in reddit_results],
        "Label": [r.label for r in reddit_results],
        "Text": [r.text[:80] + "..." if len(r.text) > 80 else r.text for r in reddit_results],
    })
    fig_scatter = px.scatter(
        scatter_df,
        x="Post Score (Upvotes)",
        y="Compound Sentiment",
        color="Label",
        hover_data=["Text"],
        color_discrete_map={
            "POSITIVE": "#2ecc71",
            "NEUTRAL": "#95a5a6",
            "NEGATIVE": "#e74c3c",
        },
        labels={
            "Post Score (Upvotes)": "Reddit Upvote Score",
            "Compound Sentiment": "VADER Compound Score",
        },
    )
    fig_scatter.add_hline(y=0.05, line_dash="dash", line_color="#aaa")
    fig_scatter.add_hline(y=-0.05, line_dash="dash", line_color="#aaa")
    fig_scatter.update_layout(margin=dict(t=20, b=20))
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.divider()


# ===== SECTION 4: RESULTS TABLE =====
st.subheader("All Results")

# Build display DataFrame
table_rows = []
for r in results:
    table_rows.append({
        "Label": r.label,
        "Compound": round(r.compound, 3),
        "Confidence": r.confidence,
        "Source": r.source,
        "Text Preview": r.text[:120] + "..." if len(r.text) > 120 else r.text,
    })
results_df = pd.DataFrame(table_rows)


def style_compound(val):
    if val >= 0.05:
        return "background-color: #d5f5e3; color: #1e8449"
    elif val <= -0.05:
        return "background-color: #fadbd8; color: #922b21"
    else:
        return "background-color: #eaecee; color: #555"


def style_label(val):
    if val == "POSITIVE":
        return "color: #1e8449; font-weight: bold"
    elif val == "NEGATIVE":
        return "color: #922b21; font-weight: bold"
    else:
        return "color: #555"


styled_df = results_df.style.applymap(style_compound, subset=["Compound"]).applymap(
    style_label, subset=["Label"]
)
st.dataframe(styled_df, use_container_width=True, hide_index=True)

st.divider()


# ===== SECTION 5: INDIVIDUAL POST DEEP DIVE =====
st.subheader("Individual Post Analysis")

post_options = [
    f"[{r.label}] {r.text[:70]}..." if len(r.text) > 70 else f"[{r.label}] {r.text}"
    for r in results
]

selected_idx = st.selectbox(
    "Select a post for detailed breakdown",
    range(len(post_options)),
    format_func=lambda i: post_options[i],
    key="post_selector",
)

if selected_idx is not None:
    selected_result = results[selected_idx]
    analyzer = get_analyzer()
    explanation = analyzer.get_explanation(selected_result)

    detail_col1, detail_col2 = st.columns([3, 2])

    with detail_col1:
        st.markdown("**Full Text**")
        st.markdown(
            f"<div style='background:#f8f9fa; padding:1rem; border-radius:8px; "
            f"font-size:0.9rem; line-height:1.5'>{selected_result.text}</div>",
            unsafe_allow_html=True,
        )

    with detail_col2:
        label_color = (
            "#1e8449" if selected_result.label == "POSITIVE"
            else "#922b21" if selected_result.label == "NEGATIVE"
            else "#555"
        )
        st.markdown(
            f"<h3 style='color:{label_color}; margin-top:0'>{selected_result.label}</h3>",
            unsafe_allow_html=True,
        )
        st.metric("Compound Score", selected_result.get_compound_display())
        m1, m2 = st.columns(2)
        m1.metric("Positive", f"{selected_result.positive:.3f}")
        m2.metric("Negative", f"{selected_result.negative:.3f}")
        st.metric("Confidence", selected_result.confidence)

        if selected_result.post_score is not None:
            st.metric("Reddit Score", selected_result.post_score)

    st.markdown("**Score Breakdown**")
    st.code(explanation["score_breakdown"])

    st.markdown("**Why this label?**")
    st.info(explanation["threshold_rule"])

    st.markdown("**Confidence level**")
    st.info(explanation["confidence_reason"])

st.divider()


# ===== SECTION 6: RESPONSIBLE AI / EXPLAINABILITY PANEL =====
with st.expander("About This Model — AI Transparency", expanded=False):
    analyzer = get_analyzer()
    lexicon_info = analyzer.get_vader_lexicon_info()

    st.markdown("### How VADER Works")
    st.markdown(
        "VADER (**Valence Aware Dictionary and sEntiment Reasoner**) is a lexicon-based "
        "and rule-based sentiment analysis tool specifically designed for social media text. "
        "Unlike neural models, VADER's decision process is fully transparent — every score "
        "is traceable to specific words and grammatical rules in its lexicon."
    )

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("#### Lexicon")
        st.metric("Words in VADER lexicon", f"{lexicon_info['lexicon_size']:,}")
        st.caption(lexicon_info["paper_citation"])

    with col_r:
        st.markdown("#### Scoring Rules")
        for rule in lexicon_info["heuristic_rules"]:
            st.markdown(f"- {rule}")

    st.markdown("---")
    st.markdown("#### Confidence Levels")
    st.markdown(
        "| Level | Condition | Interpretation |\n"
        "|-------|-----------|----------------|\n"
        "| High | \\|compound\\| ≥ 0.5 | Strong, unambiguous sentiment |\n"
        "| Medium | \\|compound\\| ≥ 0.2 | Moderate sentiment signal |\n"
        "| Low | \\|compound\\| < 0.2 | Weak or mixed — interpret carefully |"
    )

    st.markdown("---")
    st.markdown("#### Model Limitations")
    st.warning(
        "VADER is a powerful tool for social media sentiment, but it has known limitations. "
        "Users should interpret results with these in mind:"
    )
    for limitation in analyzer.MODEL_LIMITATIONS:
        st.markdown(f"- {limitation}")
