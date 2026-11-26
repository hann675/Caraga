"""Analysis functions for the Caraga palay production dashboard.

Data: PSA OpenSTAT, palay volume of production (metric tons),
5 Caraga provinces, quarterly, 2010-2025.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

QUARTERS = ["Q1", "Q2", "Q3", "Q4"]
REGION = "Caraga (sum of 5 provinces)"
MODELS = ["Seasonal naive", "Holt-Winters"]
CLUSTER_FEATURES = ["Annual_MT", "Q1_share", "Q2_share", "Q3_share", "Q4_share", "YoY_%"]


# ---------------------------------------------------------------- data
def _to_dates(years, quarters):
    """Quarter start dates. Built from strings so it works on old and new pandas."""
    labels = years.astype(str) + "Q" + quarters.astype(str)
    return pd.PeriodIndex(labels, freq="Q").to_timestamp()


def load_data(path):
    """Read the cleaned long-format CSV and add date helper columns."""
    df = pd.read_csv(path)
    df["Q"] = df["Quarter"].str[1].astype(int)
    df["Date"] = _to_dates(df["Year"], df["Q"])
    return df.sort_values(["Province", "Year", "Q"]).reset_index(drop=True)


def data_quality(df):
    n_prov = df["Province"].nunique()
    n_years = df["Year"].nunique()
    return {
        "records": len(df),
        "provinces": n_prov,
        "years": n_years,
        "expected": n_prov * n_years * 4,
        "missing": int(df["Production_MT"].isna().sum()),
        "duplicates": int(df.duplicated(["Province", "Year", "Quarter"]).sum()),
    }


def series_for(df, scope):
    """Quarterly series for one province or for the regional sum."""
    if scope == REGION:
        s = df.groupby(["Year", "Q"], as_index=False)["Production_MT"].sum()
    else:
        s = df.loc[df["Province"] == scope, ["Year", "Q", "Production_MT"]]
    s = s.sort_values(["Year", "Q"]).reset_index(drop=True)
    s["Date"] = _to_dates(s["Year"], s["Q"])
    return s


# ------------------------------------------------------------ profiles
def province_year_profiles(df):
    """One row per province-year: annual total, quarter shares, YoY growth."""
    annual = (
        df.groupby(["Province", "Year"], as_index=False)["Production_MT"]
        .sum()
        .rename(columns={"Production_MT": "Annual_MT"})
    )
    q = df.pivot_table(
        index=["Province", "Year"], columns="Quarter", values="Production_MT", aggfunc="sum"
    ).reset_index()
    prof = annual.merge(q, on=["Province", "Year"])
    for qq in QUARTERS:
        prof[f"{qq}_share"] = prof[qq] / prof["Annual_MT"] * 100
    prof = prof.sort_values(["Province", "Year"]).reset_index(drop=True)
    prof["YoY_%"] = prof.groupby("Province")["Annual_MT"].pct_change() * 100
    return prof


def _feature_matrix(prof):
    x = prof[CLUSTER_FEATURES].copy()
    x["YoY_%"] = x["YoY_%"].fillna(0.0)  # first year has no growth value
    return StandardScaler().fit_transform(x)


def silhouette_by_k(prof, ks=range(2, 7), seed=42):
    x = _feature_matrix(prof)
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
        rows.append(
            {
                "k": k,
                "Silhouette": silhouette_score(x, km.labels_),
                "Inertia": km.inertia_,
            }
        )
    return pd.DataFrame(rows)


def _volume_labels(order, k):
    names = {
        2: ["Lower volume", "Higher volume"],
        3: ["Low volume", "Medium volume", "High volume"],
    }
    out = {}
    for rank, cl in enumerate(order):
        out[cl] = names[k][rank] if k in names else f"Volume level {rank + 1} of {k}"
    return out


def run_kmeans(prof, k, seed=42):
    """Cluster province-year profiles. Returns (profiles with labels, silhouette)."""
    x = _feature_matrix(prof)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
    out = prof.copy()
    out["Cluster"] = km.labels_
    order = out.groupby("Cluster")["Annual_MT"].mean().sort_values().index.tolist()
    labels = _volume_labels(order, k)
    out["Cluster_label"] = out["Cluster"].map(lambda c: f"Cluster {c + 1}: {labels[c]}")
    return out, float(silhouette_score(x, km.labels_))


def cluster_summary(clustered):
    rows = []
    for lab, g in clustered.groupby("Cluster_label"):
        counts = g["Province"].value_counts()
        rows.append(
            {
                "Cluster": lab,
                "Province-years": len(g),
                "Provinces (count)": ", ".join(f"{p} ({n})" for p, n in counts.items()),
                "Mean annual MT": round(g["Annual_MT"].mean()),
                "Q1 share %": round(g["Q1_share"].mean(), 1),
                "Q2 share %": round(g["Q2_share"].mean(), 1),
                "Q3 share %": round(g["Q3_share"].mean(), 1),
                "Q4 share %": round(g["Q4_share"].mean(), 1),
                "Mean YoY %": round(g["YoY_%"].mean(), 1),
            }
        )
    return pd.DataFrame(rows).sort_values("Mean annual MT").reset_index(drop=True)


# ------------------------------------------------------------ forecasting
def metrics(actual, pred):
    actual = np.asarray(actual, float)
    pred = np.asarray(pred, float)
    err = actual - pred
    mask = actual > 0
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE_%": float(np.mean(np.abs(err[mask] / actual[mask])) * 100),
    }


def _seasonal_naive(train, h):
    last = np.asarray(train[-4:], float)
    return np.array([last[i % 4] for i in range(h)])


def _holt_winters(train, h):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(
            np.asarray(train, float),
            trend="add",
            damped_trend=True,
            seasonal="add",
            seasonal_periods=4,
            initialization_method="estimated",
        ).fit()
        fc = np.asarray(fit.forecast(h), float)
        sd = float(np.std(np.asarray(fit.resid, float), ddof=1))
    return fc, sd


def predict(model, train, h):
    """Return (forecast array, residual standard deviation)."""
    train = np.asarray(train, float)
    if model == "Holt-Winters":
        fc, sd = _holt_winters(train, h)
    else:
        fc = _seasonal_naive(train, h)
        sd = float(np.std(train[4:] - train[:-4], ddof=1))
    return np.clip(fc, 0, None), sd


def evaluate_models(df, scope, test_quarters=8):
    """Hold out the last quarters, compare both models on them."""
    s = series_for(df, scope)
    y = s["Production_MT"].to_numpy(float)
    train, test = y[:-test_quarters], y[-test_quarters:]
    rows, preds = [], {}
    for name in MODELS:
        fc, _ = predict(name, train, test_quarters)
        preds[name] = fc
        rows.append({"Model": name, **metrics(test, fc)})
    return pd.DataFrame(rows), preds, s


def future_forecast(df, scope, model, h=8):
    """Refit on all data and forecast the next h quarters."""
    s = series_for(df, scope)
    y = s["Production_MT"].to_numpy(float)
    fc, sd = predict(model, y, h)
    last = pd.Period(f"{int(s['Year'].iloc[-1])}Q{int(s['Q'].iloc[-1])}", freq="Q")
    periods = [last + i for i in range(1, h + 1)]
    return pd.DataFrame(
        {
            "Period": [f"{p.year} Q{p.quarter}" for p in periods],
            "Date": [p.to_timestamp() for p in periods],
            "Forecast_MT": fc,
            "Lower_MT": np.clip(fc - 1.96 * sd, 0, None),
            "Upper_MT": fc + 1.96 * sd,
        }
    )


# ---------------------------------------------------- decision support
def province_indicators(df, recent_years=3, decline_threshold=5.0, cv_threshold=15.0):
    """Rule-based priority indicators. Thresholds are adjustable, not official."""
    prof = province_year_profiles(df)
    last_year = int(prof["Year"].max())
    rows = []
    for prov, g in prof.groupby("Province"):
        g = g.sort_values("Year")
        recent = g.loc[g["Year"] > last_year - recent_years, "Annual_MT"].mean()
        prior = g.loc[
            (g["Year"] <= last_year - recent_years) & (g["Year"] > last_year - 2 * recent_years),
            "Annual_MT",
        ].mean()
        change = (recent / prior - 1) * 100 if prior and prior > 0 else np.nan
        cv = g["Annual_MT"].std(ddof=1) / g["Annual_MT"].mean() * 100
        shares = g[[f"{q}_share" for q in QUARTERS]].mean()
        weakest = shares.idxmin().split("_")[0]
        declining = bool(change < -decline_threshold) if pd.notna(change) else False
        unstable = bool(cv > cv_threshold)
        score = int(declining) + int(unstable)
        priority = {2: "High", 1: "Medium", 0: "Low"}[score]
        actions = []
        if declining:
            actions.append(
                "Recent average is lower than the previous period. Review the possible causes "
                "with the provincial office (for example field validation) before planning support."
            )
        if unstable:
            actions.append(
                "Annual production varies a lot between years. Consider closer monitoring of each season."
            )
        if not actions:
            actions.append("No flag under the current thresholds. Continue routine monitoring.")
        actions.append(f"Weakest quarter on average: {weakest}. Consider this when timing support services.")
        rows.append(
            {
                "Province": prov,
                f"Avg last {recent_years} yrs (MT)": round(recent),
                f"Avg previous {recent_years} yrs (MT)": round(prior) if pd.notna(prior) else np.nan,
                "Change %": round(change, 1) if pd.notna(change) else np.nan,
                "Variation across years (CV %)": round(cv, 1),
                "Weakest quarter": weakest,
                "Priority": priority,
                "Suggested action": " ".join(actions),
            }
        )
    order = {"High": 0, "Medium": 1, "Low": 2}
    out = pd.DataFrame(rows)
    return out.sort_values("Priority", key=lambda c: c.map(order)).reset_index(drop=True)


# ----------------------------------------------------------------- report
def to_markdown_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.tolist()) + " |")
    return "\n".join(lines)


def build_report(df, indicators, cluster_k, clus_summary, silhouette, access_date=""):
    q = data_quality(df)
    lines = [
        "# Palay Production Summary Report: Caraga Region",
        "",
        f"Source: Philippine Statistics Authority (PSA) OpenSTAT. Access date: {access_date or '[add access date]'}.",
        f"Coverage: {int(df['Year'].min())}-{int(df['Year'].max())}, {q['provinces']} provinces, "
        f"{q['records']} records, {q['missing']} missing values.",
        "",
        "## Priority indicators",
        "These are rule-based flags with adjustable thresholds. They support decisions, they do not make them.",
        "",
        to_markdown_table(indicators),
        "",
        f"## Clusters (K-Means, k = {cluster_k}, silhouette = {silhouette:.2f})",
        "",
        to_markdown_table(clus_summary),
        "",
        "## Forecast accuracy on the last 8 quarters (held-out)",
        "",
    ]
    ev = []
    for scope in [REGION] + sorted(df["Province"].unique()):
        e, _, _ = evaluate_models(df, scope)
        e.insert(0, "Area", scope)
        ev.append(e.round(1))
    lines += [to_markdown_table(pd.concat(ev, ignore_index=True)), ""]
    lines += [
        "## Limitations",
        "- Only volume of production is used. Area, yield, weather, and prices are not included.",
        "- Recent PSA figures may be preliminary and may be revised.",
        "- Forecasts cannot anticipate typhoons, drought, pests, or other shocks.",
        "- Patterns found do not prove causes.",
    ]
    return "\n".join(lines)
