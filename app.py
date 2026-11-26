"""Caraga palay production dashboard (Streamlit).

Run locally:  streamlit run app.py
"""
import glob
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analysis as an

st.set_page_config(page_title="Caraga Palay Dashboard", page_icon="🌾", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def find_data_file():
    """Look for the cleaned CSV in data/ first, then in the main folder."""
    for folder in [os.path.join(BASE_DIR, "data"), BASE_DIR]:
        exact = os.path.join(folder, "clean_palay_caraga.csv")
        if os.path.exists(exact):
            return exact
        others = sorted(glob.glob(os.path.join(folder, "*palay*.csv")))
        if others:
            return others[0]
    return None


DATA_PATH = find_data_file()
if DATA_PATH is None:
    st.error(
        "The data file was not found. Upload clean_palay_caraga.csv to the 'data' folder "
        "of your GitHub repository (path: data/clean_palay_caraga.csv), then reboot the app."
    )
    st.stop()
COLORS = {
    "Agusan del Norte": "#2F6B3A",
    "Agusan del Sur": "#C98A1B",
    "Dinagat Islands": "#3A7CA5",
    "Surigao del Norte": "#8E4B6B",
    "Surigao del Sur": "#6B7F2A",
}


# ------------------------------------------------------------- cached
@st.cache_data
def get_data():
    return an.load_data(DATA_PATH)


@st.cache_data
def get_profiles():
    return an.province_year_profiles(get_data())


@st.cache_data
def get_silhouettes():
    return an.silhouette_by_k(get_profiles())


@st.cache_data
def get_clusters(k):
    return an.run_kmeans(get_profiles(), k)


@st.cache_data
def get_eval(scope):
    eval_df, preds, s = an.evaluate_models(get_data(), scope)
    return eval_df, preds, s


@st.cache_data
def get_future(scope, model, h):
    return an.future_forecast(get_data(), scope, model, h)


df_all = get_data()
provinces = sorted(df_all["Province"].unique())

# ------------------------------------------------------------ sidebar
st.sidebar.header("Filters")
sel_prov = st.sidebar.multiselect("Province", provinces, default=provinces)
y_min, y_max = int(df_all["Year"].min()), int(df_all["Year"].max())
sel_years = st.sidebar.slider("Years", y_min, y_max, (y_min, y_max))
sel_q = st.sidebar.multiselect("Quarter", an.QUARTERS, default=an.QUARTERS)
st.sidebar.caption(
    "Province and year filters apply to most charts. The quarter filter applies to quarterly views only. "
    "Clusters and forecasts always use all data."
)

if not sel_prov or not sel_q:
    st.warning("Select at least one province and one quarter in the sidebar.")
    st.stop()

in_scope = df_all["Province"].isin(sel_prov) & df_all["Year"].between(*sel_years)
pdf = df_all[in_scope]  # all quarters, for annual totals and shares
fdf = pdf[pdf["Quarter"].isin(sel_q)]  # quarter filter applied

# -------------------------------------------------------------- header
st.title("Palay Production in the Caraga Region")
st.write(
    "Quarterly palay production (metric tons) for five provinces, 2010-2025. "
    "Source: Philippine Statistics Authority (PSA) OpenSTAT. "
    "This dashboard supports planning decisions. It does not replace local knowledge."
)

tabs = st.tabs(
    [
        "Overview",
        "Trends",
        "Seasonality",
        "Provinces",
        "Clusters",
        "Forecast",
        "Recommendations",
        "Report and data",
    ]
)
t_over, t_trend, t_season, t_prov, t_clus, t_fore, t_rec, t_rep = tabs

# ------------------------------------------------------------ overview
with t_over:
    q = an.data_quality(df_all)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{q['records']:,}")
    c2.metric("Provinces", q["provinces"])
    c3.metric("Years covered", q["years"])
    c4.metric("Missing values", q["missing"])
    if q["records"] == q["expected"] and q["missing"] == 0 and q["duplicates"] == 0:
        st.success(
            f"Data check passed: {q['records']} records = {q['provinces']} provinces x {q['years']} years x 4 quarters, "
            "no missing values, no duplicates."
        )
    else:
        st.warning(
            f"Data check: {q['records']} records found, {q['expected']} expected, "
            f"{q['missing']} missing, {q['duplicates']} duplicates."
        )

    region_year = df_all.groupby("Year")["Production_MT"].sum()
    ly = int(region_year.index.max())
    delta = (region_year[ly] / region_year[ly - 1] - 1) * 100
    st.metric(
        f"Caraga total in {ly} (sum of 5 provinces, MT)",
        f"{region_year[ly]:,.0f}",
        f"{delta:+.1f}% vs {ly - 1}",
    )

    st.subheader("Summary statistics (selected filters)")
    if fdf.empty:
        st.info("No data for the selected filters.")
    else:
        stats = fdf.groupby("Province")["Production_MT"].describe().round(0)
        st.dataframe(stats)
        fig = px.box(
            fdf, x="Province", y="Production_MT", color="Province",
            color_discrete_map=COLORS, labels={"Production_MT": "Production (MT)"},
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, key="over_box")
        st.caption("Each box shows the spread of quarterly production. Dots are unusually high or low quarters.")

# -------------------------------------------------------------- trends
with t_trend:
    st.subheader("Annual production")
    annual = pdf.groupby(["Province", "Year"], as_index=False)["Production_MT"].sum()
    fig = px.line(
        annual, x="Year", y="Production_MT", color="Province", markers=True,
        color_discrete_map=COLORS, labels={"Production_MT": "Annual production (MT)"},
    )
    st.plotly_chart(fig, key="trend_annual")
    st.subheader("Quarterly production")
    if fdf.empty:
        st.info("No data for the selected filters.")
    else:
        fig = px.line(
            fdf, x="Date", y="Production_MT", color="Province",
            color_discrete_map=COLORS, labels={"Production_MT": "Production (MT)", "Date": "Quarter"},
        )
        st.plotly_chart(fig, key="trend_quarterly")
    st.caption(
        "Look for the repeating up and down pattern each year (seasonality) and for provinces whose "
        "level changes over time."
    )

# ---------------------------------------------------------- seasonality
with t_season:
    st.subheader("Average production by province and quarter (MT)")
    if fdf.empty:
        st.info("No data for the selected filters.")
    else:
        heat = fdf.pivot_table(index="Province", columns="Quarter", values="Production_MT", aggfunc="mean")
        fig = px.imshow(heat, text_auto=".0f", aspect="auto", color_continuous_scale="Greens")
        st.plotly_chart(fig, key="season_heat")
    st.subheader("Share of the yearly total by quarter (%)")
    prof_sel = an.province_year_profiles(pdf)
    shares = prof_sel.groupby("Province")[[f"{x}_share" for x in an.QUARTERS]].mean().round(1)
    shares.columns = an.QUARTERS
    long = shares.reset_index().melt(id_vars="Province", var_name="Quarter", value_name="Share_%")
    fig = px.bar(
        long, x="Quarter", y="Share_%", color="Province", barmode="group",
        color_discrete_map=COLORS, labels={"Share_%": "Average share of annual total (%)"},
    )
    st.plotly_chart(fig, key="season_share")
    st.dataframe(shares)
    st.caption("A higher share means that quarter contributes more to the year's production.")

# ------------------------------------------------------------ provinces
with t_prov:
    st.subheader("Province comparison")
    ydf = df_all[df_all["Year"].between(*sel_years)]
    tot = ydf.groupby("Province")["Production_MT"].sum()
    comp = pd.DataFrame(
        {
            "Total_MT": tot.round(0),
            "Share_of_region_%": (tot / tot.sum() * 100).round(1),
            "Mean_annual_MT": (tot / (sel_years[1] - sel_years[0] + 1)).round(0),
        }
    ).sort_values("Total_MT", ascending=False)
    comp = comp.loc[comp.index.isin(sel_prov)]
    st.dataframe(comp)
    fig = px.bar(
        comp.reset_index(), x="Province", y="Share_of_region_%", color="Province",
        color_discrete_map=COLORS, labels={"Share_of_region_%": "Share of Caraga total (%)"},
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, key="prov_share")
    st.subheader("Year-on-year change in annual production (%)")
    prof_all = get_profiles()
    yoy = prof_all[prof_all["Province"].isin(sel_prov) & prof_all["Year"].between(*sel_years)]
    yoy = yoy.pivot(index="Province", columns="Year", values="YoY_%")
    fig = px.imshow(
        yoy, text_auto=".0f", aspect="auto", color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0,
    )
    st.plotly_chart(fig, key="prov_yoy")
    st.caption("Green means production grew compared with the previous year. Red means it fell.")

# ------------------------------------------------------------- clusters
with t_clus:
    st.subheader("Groups of similar province-years (K-Means clustering)")
    st.write(
        "Each row is one province in one year (5 provinces x 16 years = 80 rows). "
        "The features are annual total, the share of the year produced in each quarter, and year-on-year growth. "
        "Features are standardized so large provinces do not dominate everything."
    )
    sil_df = get_silhouettes()
    k = st.slider("Number of clusters (k)", 2, 6, 3)
    cl1, cl2 = st.columns(2)
    with cl1:
        fig = px.line(sil_df, x="k", y="Silhouette", markers=True, title="Silhouette score (higher is better)")
        st.plotly_chart(fig, key="clus_sil")
    with cl2:
        fig = px.line(sil_df, x="k", y="Inertia", markers=True, title="Elbow plot (look for the bend)")
        st.plotly_chart(fig, key="clus_elbow")
    clustered, sil = get_clusters(k)
    c_sum = an.cluster_summary(clustered)
    st.metric("Silhouette score for the chosen k", f"{sil:.2f}")
    st.dataframe(c_sum)
    num_cols = ["Annual_MT", "Q1_share", "Q2_share", "Q3_share", "Q4_share", "YoY_%"]
    ax, ay = st.columns(2)
    xcol = ax.selectbox("X axis", num_cols, index=0)
    ycol = ay.selectbox("Y axis", num_cols, index=3)
    fig = px.scatter(
        clustered, x=xcol, y=ycol, color="Cluster_label", symbol="Province",
        hover_data=["Province", "Year"],
    )
    st.plotly_chart(fig, key="clus_scatter")
    st.caption(
        "How to read this: check the Provinces column. If a cluster is mostly one province, it mainly reflects "
        "that province's size. If a cluster mixes provinces, those province-years share a similar seasonal shape. "
        "Clusters describe patterns. They do not explain causes. The first year of each province has no growth value, "
        "so it is set to 0 for clustering."
    )
    show = clustered[clustered["Province"].isin(sel_prov)][
        ["Province", "Year", "Annual_MT", "Cluster_label"]
    ]
    st.dataframe(show.round(0), hide_index=True)

# ------------------------------------------------------------- forecast
with t_fore:
    st.subheader("Short-term forecast")
    f1, f2, f3 = st.columns(3)
    scope = f1.selectbox("Area", [an.REGION] + provinces)
    model_name = f2.radio("Model for the future forecast", an.MODELS, horizontal=True, index=1)
    horizon = f3.slider("Quarters ahead", 4, 8, 8)

    eval_df, preds, s = get_eval(scope)
    test_n = 8
    test_s = s.tail(test_n)
    first_test = f"{int(test_s['Year'].iloc[0])} Q{int(test_s['Q'].iloc[0])}"
    last_test = f"{int(test_s['Year'].iloc[-1])} Q{int(test_s['Q'].iloc[-1])}"

    st.markdown(f"**How accurate is it?** Models were trained on data before {first_test} and tested on {first_test} to {last_test}.")
    st.dataframe(eval_df.round(1), hide_index=True)
    best = eval_df.sort_values("MAPE_%").iloc[0]
    if best["Model"] == "Seasonal naive":
        st.info(
            "The simple seasonal baseline had the lower error for this area. "
            "This is a valid finding: a more complex model is not always better."
        )
    else:
        st.info(f"{best['Model']} had the lower error for this area on the held-out quarters (MAPE {best['MAPE_%']:.1f}%).")
    st.caption(
        "MAE and RMSE are in metric tons (lower is better). MAPE is the average percentage error. "
        "Seasonal naive means: each quarter equals the same quarter last year."
    )

    fut = get_future(scope, model_name, horizon)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s["Date"], y=s["Production_MT"], name="Actual", line=dict(color="#2F6B3A")))
    for name, dash in zip(an.MODELS, ["dot", "dash"]):
        fig.add_trace(
            go.Scatter(x=test_s["Date"], y=preds[name], name=f"Test: {name}", line=dict(dash=dash))
        )
    fig.add_trace(
        go.Scatter(
            x=list(fut["Date"]) + list(fut["Date"][::-1]),
            y=list(fut["Upper_MT"]) + list(fut["Lower_MT"][::-1]),
            fill="toself", fillcolor="rgba(201,138,27,0.2)", line=dict(width=0),
            name="Approximate range", hoverinfo="skip",
        )
    )
    fig.add_trace(go.Scatter(x=fut["Date"], y=fut["Forecast_MT"], name=f"Forecast: {model_name}", line=dict(color="#C98A1B")))
    fig.update_layout(yaxis_title="Production (MT)", xaxis_title="Quarter")
    st.plotly_chart(fig, key="fore_chart")

    st.markdown("**Forecast table**")
    st.dataframe(fut.drop(columns="Date").round(0), hide_index=True)
    st.caption(
        "The range is approximate (about 1.96 residual standard deviations around the forecast). It is not a guarantee. "
        "Forecasts cannot anticipate typhoons, drought, pests, or other shocks, so use them as one input among others."
    )

# ------------------------------------------------------ recommendations
with t_rec:
    st.subheader("Priority indicators and suggested actions")
    r1, r2, r3 = st.columns(3)
    recent_years = r1.slider("Years in the recent period", 2, 5, 3)
    decline_thr = r2.slider("Flag a decline larger than (%)", 1, 20, 5)
    cv_thr = r3.slider("Flag variation across years above (%)", 5, 40, 15)
    st.caption(
        "These thresholds are examples for demonstration. In the actual study they should be set "
        "together with the agricultural office."
    )
    ind = an.province_indicators(df_all, recent_years, float(decline_thr), float(cv_thr))
    st.dataframe(ind.drop(columns=["Suggested action"]), hide_index=True)
    for _, row in ind.iterrows():
        text = f"**{row['Province']}: {row['Priority']} priority.** {row['Suggested action']}"
        if row["Priority"] == "High":
            st.error(text)
        elif row["Priority"] == "Medium":
            st.warning(text)
        else:
            st.success(text)
    st.caption("Flags show where to look first. They do not explain causes and they do not make decisions.")

# --------------------------------------------------------- report / data
with t_rep:
    st.subheader("Download")
    access_date = st.text_input("Data access date (for the report)", "")
    report = an.build_report(df_all, ind, k, c_sum, sil, access_date)
    d1, d2, d3 = st.columns(3)
    d1.download_button("Summary report (.md)", report, file_name="palay_caraga_report.md", mime="text/markdown")
    d2.download_button(
        "Priority indicators (.csv)", ind.to_csv(index=False), file_name="priority_indicators.csv", mime="text/csv"
    )
    d3.download_button(
        "Cleaned data (.csv)",
        df_all[["Province", "Year", "Quarter", "Production_MT"]].to_csv(index=False),
        file_name="clean_palay_caraga.csv",
        mime="text/csv",
    )
    st.subheader("Data (selected filters)")
    st.dataframe(fdf[["Province", "Year", "Quarter", "Production_MT"]], hide_index=True)
    st.subheader("Data notes and limitations")
    st.markdown(
        "- Source: PSA OpenSTAT, volume of palay production in metric tons, 2010-2025.\n"
        "- Recent figures may be preliminary and may be revised by PSA.\n"
        "- There is no regional total row in the source file. The Caraga total here is the sum of the five provinces.\n"
        "- Agusan del Norte shows a change in its quarterly pattern in 2024-2025. The cause is not known from this data.\n"
        "- Only production volume is used. Area, yield, weather, and prices are not included.\n"
        "- Findings show patterns, not causes."
    )
