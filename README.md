# Caraga Palay Production Dashboard

Streamlit dashboard for the Capstone 1 proposal:
**Palay Production Pattern Analysis and Forecasting in the Caraga Region: A Data Mining Approach with an Interactive Decision Support Dashboard**

Data: PSA OpenSTAT, palay volume of production (metric tons), 5 Caraga provinces, quarterly, 2010-2025 (320 records).
Add your own access date in the report and in your proposal.

## Files

```
palay-dashboard/
├── app.py                  main dashboard (8 tabs)
├── analysis.py             data checks, K-Means, forecasting, indicators
├── requirements.txt        libraries Streamlit Cloud installs
├── data/
│   └── clean_palay_caraga.csv
├── .streamlit/config.toml  colors
└── README.md
```

Keep your original PSA Excel file separately as the raw data. Do not put it over the cleaned CSV.

## Run on your computer

1. Install Python 3.10 or newer.
2. Open a terminal inside the `palay-dashboard` folder.
3. Run:
   ```
   python -m venv .venv
   .venv\Scripts\activate          (Windows)   or   source .venv/bin/activate   (Mac/Linux)
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. The dashboard opens in your browser (usually http://localhost:8501).

## Put it on GitHub

Easiest way (no commands):
1. Sign in at github.com, click **New repository**, name it `palay-dashboard`, set it to Public, click **Create repository**.
2. Click **uploading an existing file**, drag in everything from this folder (including the `data` and `.streamlit` folders), then click **Commit changes**.
   If the web page will not upload folders, upload `app.py`, `analysis.py`, `requirements.txt`, `README.md`, then use **Add file > Create new file** and type `data/clean_palay_caraga.csv` as the name and paste the CSV content, and do the same for `.streamlit/config.toml`.

With git commands instead:
```
git init
git add .
git commit -m "Palay dashboard"
git branch -M main
git remote add origin https://github.com/<your-username>/palay-dashboard.git
git push -u origin main
```

## Deploy on Streamlit Community Cloud

1. Go to share.streamlit.io and sign in with GitHub.
2. Click **Create app** and choose your `palay-dashboard` repository.
3. Branch: `main`. Main file path: `app.py`.
4. Click **Deploy**. The first build takes a few minutes. You get a public link.
5. Check the current Streamlit docs if the buttons look different, since the site may change.

## If something fails

- **ModuleNotFoundError**: the library is missing from `requirements.txt`. Add it and push again.
- **File not found for the CSV**: the file must be at `data/clean_palay_caraga.csv` in the repo.
- **Blank or slow first load**: free apps may sleep when unused. Open the link and wait.

## Notes

- Thresholds in the Recommendations tab are examples. Set the real ones with the agricultural office.
- Forecasts cannot anticipate typhoons, drought, pests, or other shocks.
- To add 2026 later, download the complete data from PSA OpenSTAT, rebuild `clean_palay_caraga.csv` in the same format, and replace the file. The rest updates automatically. Check that the Year range in the app still looks right.
