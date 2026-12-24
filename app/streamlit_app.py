"""
Streamlit explorer for the crop yield project.

    pip install -r app/requirements.txt
    streamlit run app/streamlit_app.py

Reads only files committed to the repository: docs/data.json,
docs/curves.json and docs/counties.geojson (written by
src/22_export_web.py) and the tables in results/. It needs none of the
gitignored data/ folder, which is what lets it run on Streamlit
Community Cloud straight from GitHub.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DOCS, RES = ROOT / "docs", ROOT / "results"
MONTHS = ["22 Mar", "7 Apr", "23 Apr", "9 May", "25 May", "10 Jun", "26 Jun", "12 Jul",
          "28 Jul", "13 Aug", "29 Aug", "14 Sep", "30 Sep", "16 Oct"]
SCHEME = {"random": "Random", "region": "District", "year": "Year",
          "region_buffer": "District and neighbours", "both": "Year and district",
          "state": "State", "both_state": "Year and state"}

st.set_page_config(page_title="County corn yield from satellites", layout="wide")


@st.cache_data
def load():
    d = json.loads((DOCS / "data.json").read_text())
    c = json.loads((DOCS / "curves.json").read_text())
    g = json.loads((DOCS / "counties.geojson").read_text())
    for ft in g["features"]:
        ft["id"] = ft["properties"]["fips"]
    rows = [(f, int(y), *v) for f, ys in d["y"].items() for y, v in ys.items()]
    y = pd.DataFrame(rows, columns=["fips", "year", "actual", "p1", "p2"])
    s2 = pd.DataFrame([(f, int(yr), *v) for f, ys in d["s2"].items() for yr, v in ys.items()],
                      columns=["fips", "year", "actual", "modis", "s2"])
    names = pd.DataFrame([(f, n, s) for f, (n, s) in d["counties"].items()],
                         columns=["fips", "county", "state"])
    return d, c, g, y.merge(names, on="fips"), s2.merge(names, on="fips"), names


D, C, G, Y, S2, NAMES = load()


def rmse(a, p):
    m = a.notna() & p.notna()
    return float(np.sqrt(np.mean((p[m] - a[m]) ** 2))) if m.any() else np.nan


def hold_labels(year):
    return (("Trained to 2021, all states", "Trained to 2021, state held out") if year >= 2022
            else ("Random split", "Year and state held out"))


def choropleth(df, value, title, scale, mid=None, rng=None, center=None, zoom=4.3):
    # choropleth_map (MapLibre), not choropleth_mapbox, which Plotly 7 removed.
    fig = px.choropleth_map(
        df, geojson=G, locations="fips", color=value, hover_name="county",
        hover_data={"state": True, "fips": False, value: ":.1f"},
        color_continuous_scale=scale, range_color=rng, color_continuous_midpoint=mid,
        map_style="carto-darkmatter", opacity=0.85,
        center=center or {"lat": 41.6, "lon": -93.5}, zoom=zoom)
    fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), height=560, title=title,
                      coloraxis_colorbar=dict(title="bu/acre"))
    fig.update_traces(marker_line_width=0.2)
    return fig


st.title("County corn yield from satellites")
st.markdown(
    f"Gradient boosting on MODIS NDVI, 721 Corn Belt counties, 2008 to 2024. Scored on random "
    f"folds its error is **{D['summary']['past_random']:.1f}** bushels per acre; with a whole year "
    f"and state held out, **{D['summary']['past_strict']:.1f}**. "
    "[Method and findings](https://github.com/sruthi-swathandran/crop-yield-modelling).")

tab_map, tab_county, tab_s2, tab_schemes = st.tabs(
    ["County map", "One county", "MODIS against Sentinel-2", "Holdout schemes"])

# --- map ---------------------------------------------------------------
with tab_map:
    c1, c2, c3 = st.columns([2, 2, 3])
    year = c1.slider("Season", int(Y.year.min()), int(Y.year.max()), 2012)
    show = c2.radio("Show", ["Error", "Prediction", "Actual yield"], horizontal=True)
    l1, l2 = hold_labels(year)
    hold = c3.radio("How the model was tested", [l1, l2], index=1, horizontal=True)
    d = Y[Y.year == year].copy()
    p = d.p1 if hold == l1 else d.p2
    if show == "Error":
        d["value"] = p - d.actual
        fig = choropleth(d, "value", f"{year}: prediction minus actual ({hold.lower()})",
                         "RdBu_r", mid=0, rng=(-40, 40))
    elif show == "Prediction":
        d["value"] = p
        fig = choropleth(d, "value", f"{year}: predicted yield ({hold.lower()})",
                         "Viridis", rng=(100, 220))
    else:
        d["value"] = d.actual
        fig = choropleth(d, "value", f"{year}: published yield", "Viridis", rng=(100, 220))
    st.plotly_chart(fig, width="stretch")
    m1, m2 = st.columns(2)
    m1.metric(f"RMSE, {l1.lower()}", f"{rmse(d.actual, d.p1):.1f}")
    m2.metric(f"RMSE, {l2.lower()}", f"{rmse(d.actual, d.p2):.1f}",
              delta=f"{rmse(d.actual, d.p2) - rmse(d.actual, d.p1):+.1f}", delta_color="inverse")
    st.caption(f"{d.actual.notna().sum()} counties with a published yield. "
               + ("Models trained on 2008 to 2021 only." if year >= 2022 else
                  "Out-of-fold predictions; the only difference between the two is what the model "
                  "saw while training."))

# --- one county ----------------------------------------------------------
with tab_county:
    opts = NAMES.assign(label=NAMES.county + ", " + NAMES.state).sort_values("label")
    pick = st.selectbox("County", opts.label, index=int(np.flatnonzero(opts.fips == "19169")[0]))
    f = opts.loc[opts.label == pick, "fips"].iloc[0]
    d = Y[Y.fips == f].sort_values("year")
    fig = go.Figure()
    fig.add_scatter(x=d.year, y=d.actual, name="Actual", mode="lines+markers",
                    line=dict(color="#e9eaec"))
    fig.add_scatter(x=d.year, y=d.p1, name="Random split / trained to 2021",
                    line=dict(color="#7fb3ff", dash="dash"))
    fig.add_scatter(x=d.year, y=d.p2, name="Year and state held out / state held out",
                    line=dict(color="#f0a35e"))
    fig.add_vline(x=2021.5, line_dash="dot", line_color="#666",
                  annotation_text="training ends", annotation_position="top left")
    fig.update_layout(height=380, template="plotly_dark", yaxis_title="bu/acre",
                      margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")
    # A list of the seasons this county has, not a slider: some counties
    # lack 2012 or have a single season, and a slider raises on both.
    seasons = [int(v) for v in d.year]
    yr = st.selectbox("NDVI curve for season", seasons,
                      index=int(np.argmin([abs(v - 2012) for v in seasons])))
    fig2 = go.Figure()
    m = C["modis"].get(f, {}).get(str(yr))
    s = C["s2"].get(f, {}).get(str(yr))
    if m:
        fig2.add_scatter(x=MONTHS, y=m, name="MODIS, 250 m", line=dict(color="#7fb3ff"))
    if s:
        fig2.add_scatter(x=MONTHS, y=s, name="Sentinel-2, 20 m", line=dict(color="#5ec98f"))
    fig2.update_layout(height=320, template="plotly_dark", yaxis=dict(range=[0.1, 1.0], title="NDVI"),
                       margin=dict(l=10, r=10, t=30, b=10), title=f"NDVI over corn, {yr}")
    st.plotly_chart(fig2, width="stretch")

# --- MODIS against Sentinel-2 -------------------------------------------
with tab_s2:
    st.markdown("Iowa, 2017 to 2024. Same county-years, features, model and folds for both "
                "sensors; a year and a district held out.")
    yr = st.slider("Season ", 2017, 2024, 2024)
    d = S2[S2.year == yr].copy()
    d["value"] = (d.s2 - d.actual).abs() - (d.modis - d.actual).abs()
    st.plotly_chart(choropleth(d, "value", f"{yr}: Sentinel-2 error minus MODIS error "
                               "(green, Sentinel-2 closer)", "PRGn_r", mid=0, rng=(-20, 20),
                               center={"lat": 42.0, "lon": -93.4}, zoom=5.6),
                    width="stretch")
    by = (S2.assign(em=(S2.modis - S2.actual) ** 2, es=(S2.s2 - S2.actual) ** 2)
          .groupby("year")[["em", "es"]].mean() ** 0.5).reset_index()
    fig = go.Figure([go.Bar(x=by.year, y=by.em, name="MODIS, 250 m", marker_color="#7fb3ff"),
                     go.Bar(x=by.year, y=by.es, name="Sentinel-2, 20 m", marker_color="#5ec98f")])
    fig.update_layout(barmode="group", height=340, template="plotly_dark", yaxis_title="RMSE, bu/acre",
                      margin=dict(l=10, r=10, t=30, b=10), title="Error by season")
    st.plotly_chart(fig, width="stretch")
    st.caption("Across 2017 to 2023 the sensors are within 0.7 bushels. 2024, a record crop above "
               "every training year, is where they part.")

# --- schemes -------------------------------------------------------------
with tab_schemes:
    r = pd.read_csv(RES / "robust_rmse.csv")
    models = {"gbm_detrended": "Gradient boosting", "ridge": "Ridge regression",
              "lue_1": "Light use efficiency", "peak_k": "k x peak NDVI", "trend_only": "Trend line"}
    r = r[r.model.isin(models)].assign(model=lambda x: x.model.map(models),
                                       scheme=lambda x: x.scheme.map(SCHEME))
    order = (r[r.model == "Gradient boosting"].sort_values("rmse").scheme.tolist())
    fig = px.scatter(r, x="rmse", y="scheme", color="model", error_x=r.hi95 - r.rmse,
                     error_x_minus=r.rmse - r.lo95, category_orders={"scheme": order},
                     labels={"rmse": "RMSE, bu/acre", "scheme": ""}, template="plotly_dark",
                     height=460)
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10),
                      title="Error under each holdout scheme, 95% interval from resampling seasons")
    st.plotly_chart(fig, width="stretch")
    st.caption("The gap between gradient boosting and ridge closes once neighbouring districts or "
               "whole states are held out.")
