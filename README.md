# StreamScope Analytics

**StreamScope Analytics** is an interactive, Netflix-focused content analytics dashboard and content-based title recommendation project built with Python, Streamlit, Plotly, Pandas, and scikit-learn.

The project combines catalog exploration with a **TF-IDF similarity recommender** that suggests titles with related genre and summary text. It does **not** use collaborative filtering, user watch history, or a generative AI model.

## Features

- Filter movies and series by type, release year, and genre.
- Examine catalog KPIs: total titles, number of movies and series, and average IMDb rating.
- Visualize IMDb score distributions and content release trends.
- Compare the top countries listed for catalog availability.
- Generate up to five **distinct** content-based recommendations with cosine similarity scores.
- Explore the dataset in the accompanying `Netflix.ipynb` notebook.
- Export the currently filtered catalog as a CSV file.
- Run automated unit tests for recommendation edge cases.

## Tech stack

Python · Streamlit · Pandas · Plotly · scikit-learn · TF-IDF · NLP · Jupyter Notebook

The notebook also uses NumPy, Seaborn, and Matplotlib.

## Repository structure

```text
StreamScope-Analytics/
├── app.py              # Streamlit dashboard interface
├── recommender.py      # Independent TF-IDF recommendation logic
├── tests/              # Automated unit tests
├── Netflix.ipynb       # Exploratory data analysis
├── netflix_data.csv    # Input catalog dataset
├── requirements.txt    # Python dependencies
├── .gitignore
└── README.md
```

## Getting started

1. Clone the repository and enter its directory:

   ```bash
   git clone https://github.com/Kunaltab/StreamScope-Analytics.git
   cd StreamScope-Analytics
   ```

2. Create and activate a virtual environment (Python 3.10+ recommended):

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

   On Windows, use `.venv\Scripts\activate`.

3. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the automated tests:

   ```bash
   python -m unittest discover -s tests -v
   ```

5. Start the dashboard:

   ```bash
   streamlit run app.py
   ```

Keep `netflix_data.csv` beside `app.py`.

## How the recommendation engine works

1. Fill missing genre and summary text with empty strings.
2. Combine these text fields for each catalog row.
3. Convert them into **TF-IDF** vectors using English stop-word removal.
4. Compute **cosine similarity** against the selected title.
5. Rank candidates, exclude the selected title and repeated titles, and show up to five matches.

The similarity percentage describes text-vector similarity, **not** a likelihood that a viewer will enjoy the title. Recommendations use the full catalog, independent of dashboard sidebar filters.

## Notes on release years

The dataset's `Release Date` column contains two-digit years. The app currently applies a fixed pivot (00–69 → 2000–2069; 70–99 → 1970–1999). That cannot reconstruct the correct century for every historical title, so verify against an authoritative four-digit source before treating all release years as exact. Rows with missing or unparseable years may be excluded from year-based charts.

## Data quality and limitations

- This is a portfolio/educational project; it is not affiliated with or endorsed by Netflix.
- Source data may be historical and may not reflect current streaming availability.
- The `release_date` field uses two-digit years (`%d-%b-%y`); ambiguous century interpretation and incomplete dates may affect year-based analysis.
- Repeated titles, inconsistent genre labels, and missing text may affect recommendations.
- The recommendation method does not consider user preferences, watching history, or feedback.
- Unit tests are provided, but there is no offline recommendation-quality benchmark with labeled relevance judgments or verified deployed demo URL yet.

## Improvements to explore next

- Standardize and validate release years, genres, and country names.
- Expand test coverage to dashboard filters and release-year validation.
- Add optional recommendation filters (movie/series, genre, and release year).
- Report recommendation evaluation metrics such as precision@k on an appropriate labeled relevance dataset.
- Add screenshots and a deployed Streamlit demo link once verified.

## Portfolio presentation

Add screenshots of the real dashboard and a live Streamlit deployment URL after deployment and verification. Avoid presenting content-similarity scores as predicted viewer ratings.
