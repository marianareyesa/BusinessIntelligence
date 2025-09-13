import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(page_title="Superstore Insights", layout="wide", page_icon="📊")

# --------------------------
# Helpers
# --------------------------
@st.cache_data
def load_df(file) -> pd.DataFrame:
    # Handle Excel files
    if hasattr(file, "name") and file.name.lower().endswith((".xls", ".xlsx")):
        file.seek(0)
        return pd.read_excel(file)

    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin1", "iso-8859-1"]
    last_err = None
    for enc in encodings:
        try:
            file.seek(0)
            # try fast C engine first
            return pd.read_csv(file, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            last_err = "bad encoding"
            continue
        except Exception as e:
            last_err = e
            # fallback to python engine (no low_memory allowed)
            try:
                file.seek(0)
                return pd.read_csv(file, encoding=enc, sep=None, engine="python")
            except Exception as e2:
                last_err = e2
                continue

    # last resort: decode manually replacing bad chars
    try:
        file.seek(0)
        raw = file.read()
        if isinstance(raw, (bytes, bytearray)):
            text = raw.decode("cp1252", errors="replace")
        else:
            text = raw
        return pd.read_csv(io.StringIO(text), sep=None, engine="python")
    except Exception as e:
        raise RuntimeError(f"Could not read the file with common encodings. Last error: {e}")

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "ORDERDATE": "order_date",
        "CUSTOMERNAME": "customer_id",
        "SALES": "sales",
        "ORDERNUMBER": "order_id",
        "PRODUCTLINE": "category",
        "DEALSIZE": "segment",
        "COUNTRY": "country",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    
    # Convert order_date
    if "order_date" in df.columns:
        df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    
    # If profit not present, make a simple proxy (optional)
    if "profit" not in df.columns and "sales" in df.columns:
        # crude assumption: profit margin 20%
        df["profit"] = df["sales"] * 0.2
    
    return df

def kpi_card(label, value, help=None):
    st.metric(label, value)
    if help:
        st.caption(help)

def rfm_segmentation(df: pd.DataFrame):
    # Use order_date if exists
    if "order_date" not in df.columns or "customer_id" not in df.columns:
        return None, None
    snap = df["order_date"].max() + pd.Timedelta(days=1)
    cust = df.groupby("customer_id").agg(
        recency=("order_date", lambda s: (snap - s.max()).days),
        frequency=("order_id", "nunique") if "order_id" in df.columns else ("order_date","count"),
        monetary=("sales","sum") if "sales" in df.columns else ("profit","sum")
    ).reset_index()

    feats = cust[["recency","frequency","monetary"]].copy()
    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    scaler = StandardScaler()
    X = scaler.fit_transform(feats)

    kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)
    cust["cluster"] = kmeans.fit_predict(X)
    # label clusters by monetary/recency heuristic
    summary = cust.groupby("cluster").agg(recency=("recency","median"),
                                          frequency=("frequency","median"),
                                          monetary=("monetary","median"),
                                          customers=("customer_id","count")).reset_index()
    # Rank clusters: champions have low recency (recent) and high monetary
    summary["score"] = (-summary["recency"].rank()) + summary["monetary"].rank() + summary["frequency"].rank()
    order = summary.sort_values("score", ascending=False)["cluster"].tolist()
    mapping = {order[0]:"🏆 Champions", order[1]:"💎 Leales", order[2]:"🌱 Potenciales", order[3]:"🧊 Riesgo"}
    cust["segment"] = cust["cluster"].map(mapping)
    return cust, summary

def pareto_product(df: pd.DataFrame):
    if "product_name" not in df.columns or "sales" not in df.columns:
        return None
    g = df.groupby("product_name")["sales"].sum().sort_values(ascending=False).reset_index()
    g["cum_sales"] = g["sales"].cumsum()
    g["cum_pct"] = g["cum_sales"] / g["sales"].sum()
    return g

# --------------------------
# Sidebar — data input
# --------------------------
st.title("📊 Business Insights")

uploaded = st.file_uploader("Sube el CSV", type=["csv"])
if uploaded is None:
    # tiny fallback synthetic sample if none uploaded
    data = {
        "order_id":[1,1,2,2,3,4],
        "order_date": pd.to_datetime(["2023-01-05","2023-01-05","2023-02-10","2023-02-10","2023-03-21","2023-04-03"]),
        "customer_id":["C1","C1","C2","C2","C3","C4"],
        "customer_name":["Alice","Alice","Bob","Bob","Chloe","David"],
        "country":["United States"]*6,
        "city":["NY","NY","SF","SF","LA","Miami"],
        "region":["East","East","West","West","West","South"],
        "category":["Furniture","Furniture","Office Supplies","Technology","Technology","Furniture"],
        "sub_category":["Chairs","Chairs","Paper","Phones","Accessories","Tables"],
        "product_name":["Chair A","Chair A","Paper Pack","Phone X","Cable C","Table T"],
        "sales":[500,200,30,900,25,700],
        "quantity":[2,1,5,1,3,1],
        "discount":[0,0.1,0,0.05,0,0.2],
        "profit":[80,30,8,200,5,60]
    }
    df = pd.DataFrame(data)
    df = normalize_columns(df)
else:
    df = load_df(uploaded)
    df = normalize_columns(df)

# --------------------------
# Filters
# --------------------------
with st.sidebar:
    st.header("Filtros")
    # Date range
    if "order_date" in df.columns:
        min_d, max_d = df["order_date"].min(), df["order_date"].max()
        dr = st.date_input("Rango de fechas", value=(min_d.date() if pd.notna(min_d) else None, max_d.date() if pd.notna(max_d) else None))
        if isinstance(dr, tuple) and dr[0] and dr[1]:
            df = df[(df["order_date"]>=pd.to_datetime(dr[0])) & (df["order_date"]<=pd.to_datetime(dr[1]))]

    region = st.multiselect("Región", sorted(df["region"].dropna().unique()) if "region" in df.columns else [], default=None)
    if region and "region" in df.columns: df = df[df["region"].isin(region)]
    segment = st.multiselect("Segmento", sorted(df["segment"].dropna().unique()) if "segment" in df.columns else [], default=None)
    if segment and "segment" in df.columns: df = df[df["segment"].isin(segment)]
    category = st.multiselect("Categoría", sorted(df["category"].dropna().unique()) if "category" in df.columns else [], default=None)
    if category and "category" in df.columns: df = df[df["category"].isin(category)]

# Guard rails
if df.empty:
    st.warning("No hay datos después de aplicar filtros.")
    st.stop()

# --------------------------
# KPI Row
# --------------------------
col1, col2, col3, col4 = st.columns(4)
total_sales = df["sales"].sum() if "sales" in df.columns else None
total_profit = df["profit"].sum() if "profit" in df.columns else None
orders = df["order_id"].nunique() if "order_id" in df.columns else len(df)
customers = df["customer_id"].nunique() if "customer_id" in df.columns else None

with col1:
    kpi_card("Ingresos", f"${total_sales:,.0f}" if total_sales is not None else "—")
with col2:
    margin = total_profit/total_sales*100 if (total_profit is not None and total_sales and total_sales>0) else None
    kpi_card("Beneficio", f"${total_profit:,.0f}" if total_profit is not None else "—")
with col3:
    kpi_card("Margen %", f"{margin:.1f}%" if margin is not None else "—")
with col4:
    aov = total_sales/orders if (total_sales is not None and orders>0) else None
    kpi_card("Ticket Promedio (AOV)", f"${aov:,.0f}" if aov is not None else "—")

st.divider()

# --------------------------
# Time Series
# --------------------------
if "order_date" in df.columns and "sales" in df.columns:
    ts = df.set_index("order_date").resample("MS")["sales"].sum().reset_index()
    fig_ts = px.line(ts, x="order_date", y="sales", markers=True, title="Ingresos por mes")
    st.plotly_chart(fig_ts, use_container_width=True)

# --------------------------
# Category / Sub-category Breakdown
# --------------------------
if all(c in df.columns for c in ["category","sales"]):
    gcat = df.groupby("category")["sales"].sum().sort_values(ascending=False).reset_index()
    fig_cat = px.bar(gcat, x="category", y="sales", text_auto=".2s", title="Ventas por categoría")
    st.plotly_chart(fig_cat, use_container_width=True)

if all(c in df.columns for c in ["sub_category","sales"]):
    gsub = df.groupby("sub_category")["sales"].sum().sort_values(ascending=False).head(15).reset_index()
    fig_sub = px.treemap(gsub, path=["sub_category"], values="sales", title="Top sub-categorías (Treemap)")
    st.plotly_chart(fig_sub, use_container_width=True)

# --------------------------
# Geo — Country/Region
# --------------------------
if "country" in df.columns and "sales" in df.columns:
    gco = df.groupby("country")["sales"].sum().reset_index()
    fig_geo = px.choropleth(gco, locations="country", locationmode="country names", color="sales",
                            title="Ventas por país", color_continuous_scale="Blues")
    st.plotly_chart(fig_geo, use_container_width=True)

# --------------------------
# Profitability by Product
# --------------------------
if all(c in df.columns for c in ["product_name","sales","profit"]):
    gprod = df.groupby("product_name").agg(sales=("sales","sum"), profit=("profit","sum")).reset_index()
    gprod["margin_pct"] = np.where(gprod["sales"]>0, gprod["profit"]/gprod["sales"]*100, 0)
    topn = st.slider("Top N productos por ventas", 5, 30, 15, 1)
    top = gprod.sort_values("sales", ascending=False).head(topn)
    fig_prod = px.scatter(top, x="sales", y="margin_pct", size="profit", hover_name="product_name",
                          title="Productos: Ventas vs Margen% (tamaño = Beneficio)")
    st.plotly_chart(fig_prod, use_container_width=True)

# --------------------------
# Pareto 80/20
# --------------------------
if "sales" in df.columns and "product_name" in df.columns:
    pareto = (df.groupby("product_name")["sales"].sum().sort_values(ascending=False)
                .reset_index())
    pareto["cum_sales"] = pareto["sales"].cumsum()
    pareto["cum_pct"] = pareto["cum_sales"]/pareto["sales"].sum()
    fig_par = go.Figure()
    fig_par.add_bar(x=pareto["product_name"].head(30), y=pareto["sales"].head(30), name="Ventas")
    fig_par.add_trace(go.Scatter(x=pareto["product_name"].head(30), y=pareto["cum_pct"].head(30),
                                 mode="lines+markers", name="Acumulado %", yaxis="y2"))
    fig_par.update_layout(title="Pareto 80/20 (Top 30 productos)",
                          yaxis=dict(title="Ventas"),
                          yaxis2=dict(title="Acumulado %", overlaying="y", side="right", rangemode="tozero"))
    st.plotly_chart(fig_par, use_container_width=True)

# --------------------------
# RFM Segmentation
# --------------------------
st.header("Segmentación de Clientes (RFM)")
rfm, rfm_summary = rfm_segmentation(df)
if rfm is None:
    st.info("Se requieren columnas: order_date, customer_id, sales/profit para RFM.")
else:
    colA, colB = st.columns((2,1))
    with colA:
        fig_rfm = px.scatter_3d(rfm, x="recency", y="frequency", z="monetary", color="segment",
                                title="Clientes por RFM (clusters)",
                                hover_data=["customer_id"])
        st.plotly_chart(fig_rfm, use_container_width=True)
        st.dataframe(rfm.sort_values("monetary", ascending=False).head(30), use_container_width=True)
    with colB:
        st.subheader("Resumen por segmento")
        st.dataframe(rfm_summary.drop(columns=["score"]).sort_values("monetary", ascending=False), use_container_width=True)

st.divider()
