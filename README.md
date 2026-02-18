# Sentiment Analyzer

Real-time social media sentiment analysis using **VADER NLP** and an interactive Streamlit dashboard.

**Technologies:** Python · VADER (vaderSentiment) · PRAW · Streamlit · Plotly · pandas

---

## Features

- **Dual data modes:** Fetch live Reddit posts via PRAW, or analyze bundled AskReddit / Yelp review CSVs (no credentials required)
- **VADER sentiment analysis:** Compound scores, positive/negative/neutral breakdowns, and confidence levels
- **Interactive dashboard:** 4 KPI metrics, sentiment distribution chart, time-series trend, Reddit score vs. sentiment scatter plot
- **Individual post deep dive:** Select any post to see a full score breakdown
- **Responsible AI transparency panel:** Plain-English explanation of VADER's scoring logic, heuristic rules, and model limitations

---

## Quick Start

### 1. Install dependencies

```bash
cd sentiment-analyzer
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run in Sample Data mode (no API setup needed)

```bash
streamlit run app.py
```

Select **Sample Data (CSV)** in the sidebar and click **Analyze Sentiment**.

### 3. Enable Live Reddit mode (optional)

Copy the credentials template and fill in your Reddit API values:

```bash
cp .env.example .env
```

**Getting Reddit API credentials:**
1. Log into Reddit → go to [reddit.com/prefs/apps](https://www.reddit.com/prefs/apps)
2. Click **Create App** → choose type **script**
3. Name: `sentiment-analyzer` | Redirect URI: `http://localhost:8080`
4. Copy the **client_id** (short string under your app name) and **client_secret**
5. Fill in `.env`:

```
REDDIT_CLIENT_ID=your_client_id
REDDIT_CLIENT_SECRET=your_client_secret
REDDIT_USER_AGENT=python:sentiment-analyzer:v1.0 (by u/YOUR_USERNAME)
```

6. Restart the app — the Live Reddit mode will become available.

---

## Run Tests

```bash
pytest tests/test_analyzer.py -v
```

All 55+ tests are offline and require no API credentials.

---

## Project Structure

```
sentiment-analyzer/
├── app.py                    # Streamlit dashboard (main entry)
├── requirements.txt
├── .env.example              # Reddit credentials template
│
├── core/
│   ├── analyzer.py           # VADER logic, explainability, data models
│   ├── reddit_client.py      # PRAW Reddit API wrapper
│   └── data_loader.py        # CSV loading and preprocessing
│
├── data/
│   ├── sample_askreddit.csv  # AskReddit posts sample
│   └── sample_reviews.csv    # Yelp-style business reviews sample
│
└── tests/
    └── test_analyzer.py      # 55+ pytest unit tests
```

---

## How VADER Works

VADER assigns each text a **compound score** from -1.0 (most negative) to +1.0 (most positive), plus proportional positive, negative, and neutral scores.

| Compound | Label |
|----------|-------|
| ≥ 0.05 | POSITIVE |
| ≤ -0.05 | NEGATIVE |
| Between | NEUTRAL |

VADER uses a lexicon of ~7,500 words combined with grammatical heuristics for capitalization, punctuation, negation, and booster words. It was specifically designed for social media text.

> Hutto, C.J. & Gilbert, E.E. (2014). *VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text.* ICWSM-14.

---

## Resume Reference

> Built NLP sentiment analysis pipeline using Python and VADER to evaluate real-time social media sentiment from Reddit API data. Designed transparent scoring logic and interpretable outputs aligned with Responsible AI principles. Developed interactive Streamlit dashboard enabling live sentiment tracking and visualization.
