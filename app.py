from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from recommender import build_model, recommend

DATA_PATH = Path(__file__).resolve().parent / "netflix_data.csv"

st.set_page_config(page_title="StreamScope | Content Analytics", layout="wide")
st.markdown(
    """
    <style>
    .stApp {background-color: #0d1117;}
    .block-container {padding-top: 1.5rem;}
    div[data-testid="stMetric"] {
        background-color: #1f2937; border: 1px solid #374151;
        border-radius: 12px; padding: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data.columns = data.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    needed = {"title", "genre", "summary", "release_date", "series_or_movie",
              "imdb_score", "country_availability"}
    missing = needed.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    # Explicit dates use a two-digit year. Pandas may interpret 69-99 as 1969-1999;
    # retain parsed years rather than attempting to infer a century from display text.
    data["release_year"] = pd.to_numeric(data["release_date"].astype("string").str.extract(r"(\\d{2})$")[0], errors="coerce")
    # Two-digit source years are ambiguous; use 1970–1999 and 2000–2069 convention.
    # Revisit this rule if the original source supplies full four-digit dates.
    data["release_year"] = data["release_year"].apply(lambda year: (2000 + year if year <= 69 else 1900 + year) if pd.notna(year) else float("nan"))
    data["release_date"] = pd.to_datetime(data["release_date"], format="%d-%b-%y", errors="coerce")
    data["imdb_score"] = pd.to_numeric(data["imdb_score"], errors="coerce")
    return data.reset_index(drop=True)


@st.cache_resource
def cached_model(genres, summaries):
    return build_model(genres, summaries)


st.title("🎬 StreamScope | Content Intelligence")
st.caption("Netflix catalog exploration and a content-based TF-IDF title recommender")

try:
    df = load_data()
except (FileNotFoundError, ValueError) as exc:
    st.error(f"Unable to load netflix_data.csv: {exc}")
    st.stop()

types = sorted(df["series_or_movie"].dropna().astype(str).unique().tolist())
st.sidebar.header("🎛 Explore catalog")
selected_types = st.sidebar.multiselect("Content Type", types, default=types)

available_years = df["release_year"].dropna().astype(int)
if available_years.nunique() == 1:
    selected_years = (int(available_years.iloc[0]),) * 2
    st.sidebar.caption(f"Release year: {selected_years[0]}")
elif not available_years.empty:
    first, last = int(available_years.min()), int(available_years.max())
    selected_years = st.sidebar.slider("Release Year", min_value=first, max_value=last, value=(first, last))
else:
    selected_years = None
    st.sidebar.info("No valid release years found.")

genre_lists = df["genre"].dropna().astype(str).str.split(",")
genres = sorted({g.strip() for row in genre_lists for g in row if g.strip()})
selected_genres = st.sidebar.multiselect("Genres", genres)

filtered = df[df["series_or_movie"].isin(selected_types)].copy()
if selected_years is not None:
    filtered = filtered[filtered["release_year"].between(*selected_years)]
if selected_genres:
    selected_set = set(selected_genres)
    filtered = filtered[
        filtered["genre"].fillna("").apply(
            lambda value: bool({g.strip() for g in str(value).split(",")} & selected_set)
        )
    ]

st.subheader("📊 Key Metrics")
metric_cols = st.columns(4)
metric_cols[0].metric("Total Titles", len(filtered))
metric_cols[1].metric("Movies", int(filtered["series_or_movie"].eq("Movie").sum()))
metric_cols[2].metric("Series", int(filtered["series_or_movie"].eq("Series").sum()))
average_score = filtered["imdb_score"].mean()
metric_cols[3].metric("Avg IMDb", f"{average_score:.2f}" if pd.notna(average_score) else "N/A")

chart_left, chart_right = st.columns(2)
with chart_left:
    st.subheader("⭐ IMDb Distribution")
    if filtered["imdb_score"].notna().any():
        fig = px.histogram(filtered, x="imdb_score", nbins=20,
                           color_discrete_sequence=["#e50914"])
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No IMDb scores match the filters.")

with chart_right:
    st.subheader("📈 Release Trends")
    trend = (filtered["release_year"].dropna().astype(int)
             .value_counts().sort_index().rename_axis("Year").reset_index(name="Count"))
    if not trend.empty:
        fig = px.line(trend, x="Year", y="Count", markers=True)
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No release years match the filters.")

st.subheader("🌍 Top 10 Countries")
country_series = (filtered["country_availability"].dropna().astype(str)
                  .str.split(",").explode().str.strip())
country_counts = (country_series[country_series.ne("")]
                  .value_counts().head(10).rename_axis("Country")
                  .reset_index(name="Count"))
if country_counts.empty:
    st.info("No country data match the filters.")
else:
    fig = px.bar(country_counts, x="Country", y="Count", color="Count",
                 color_continuous_scale="Viridis")
    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

st.download_button("⬇️ Download Filtered CSV", filtered.to_csv(index=False).encode("utf-8"), "filtered_catalog.csv", "text/csv")
st.divider()
st.subheader("🤖 Content-Based Recommendations")
st.caption("Similarities are based on title genre and summary, not viewing history or ratings.")
titles = sorted(df["title"].dropna().astype(str).unique().tolist())
if not titles:
    st.info("No titles are available for recommendations.")
else:
    selected_title = st.selectbox("Select a Title", titles)
    if st.button("Generate Recommendations", type="primary"):
        try:
            tfidf_matrix = cached_model(tuple(df["genre"].fillna("")),
                                       tuple(df["summary"].fillna("")))
            recs = recommend(selected_title, df, tfidf_matrix)
        except ValueError:
            recs = []
        if recs:
            st.markdown("### 🎯 Similar titles")
            for name, score in recs:
                st.write(f"**{name}** — similarity: {score:.1%}")
        else:
            st.info("No other titles with matching genre or summary text were found.")
