from __future__ import annotations
import io, time
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from backend.pipeline import build_bundle, recommend, predict_segment, read_dataset
from backend.demo_data import make_demo_data

st.set_page_config(page_title="Shopper Spectrum | Intelligence Suite", page_icon="🛍️", layout="wide", initial_sidebar_state="expanded")

with open(Path(__file__).parent / "frontend" / "theme.css", encoding="utf-8") as _css_file:
    st.markdown("<style>" + _css_file.read() + "</style>", unsafe_allow_html=True)

if "bundle" not in st.session_state: st.session_state.bundle=None
if "source_name" not in st.session_state: st.session_state.source_name="Demo dataset"

with st.sidebar:
    st.markdown("<div style='font-family:Manrope;font-weight:800;font-size:20px;letter-spacing:-.04em'>◈ SHOPPER<span style='color:#52e0d0'>SPECTRUM</span></div><div style='font-size:10px;letter-spacing:.18em;color:#8298b8;margin:3px 0 20px'>RETAIL INTELLIGENCE SUITE</div>",unsafe_allow_html=True)
    page=st.radio("WORKSPACE",["Overview","Customer Segments","Product Intelligence","Data Explorer","Model Lab"],label_visibility="visible")
    st.markdown("---")
    st.markdown("<div class='section-kicker'>DATA SOURCE</div>",unsafe_allow_html=True)
    uploaded=st.file_uploader("Upload retail transactions",type=["csv","xlsx","xls"],help="Expected columns: InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country")
    use_demo=st.checkbox("Use built-in demo data",value=uploaded is None)
    if st.button("⚡ Process dataset",use_container_width=True):
        try:
            source=uploaded if uploaded is not None and not use_demo else make_demo_data()
            with st.spinner("Cleaning transactions · engineering RFM · training models..."):
                st.session_state.bundle=build_bundle(source)
                st.session_state.source_name=getattr(uploaded,"name","Demo dataset") if uploaded is not None and not use_demo else "Demo dataset"
            st.success("Analytics workspace is ready.")
        except Exception as e: st.error(str(e))
    st.markdown("---")
    st.markdown("<div style='font-size:11px;color:#8298b8;line-height:1.7'>MODEL STACK<br><b style='color:#dbe8fb'>K-Means · StandardScaler</b><br><b style='color:#dbe8fb'>Item-based CF · Cosine similarity</b><br><b style='color:#dbe8fb'>Pandas · Scikit-learn · Plotly</b></div>",unsafe_allow_html=True)

if st.session_state.bundle is None:
    try:
        with st.spinner("Initializing demo intelligence..."):
            st.session_state.bundle=build_bundle(make_demo_data())
    except Exception as e: st.error(f"Could not initialize demo dataset: {e}"); st.stop()
b=st.session_state.bundle


def hero(tag,title,subtitle):
    st.markdown(f"<div class='hero'><div class='eyebrow'>{tag}</div><h1>{title}</h1><p>{subtitle}</p></div>",unsafe_allow_html=True)
def kpi(label,value,foot):
    st.markdown(f"<div class='kpi'><div class='kpi-label'>{label}</div><div class='kpi-value'>{value}</div><div class='kpi-foot'>{foot}</div></div>",unsafe_allow_html=True)
def panel_head(kicker,title): st.markdown(f"<div class='section-kicker'>{kicker}</div><div class='section-title'>{title}</div>",unsafe_allow_html=True)
def chart_theme(fig):
    fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(family="DM Sans",color="#c8d7ec"),margin=dict(l=10,r=10,t=35,b=10),legend=dict(bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor="rgba(150,177,220,.09)",zerolinecolor="rgba(150,177,220,.12)")
    fig.update_yaxes(gridcolor="rgba(150,177,220,.09)",zerolinecolor="rgba(150,177,220,.12)")
    return fig

rfm=b.rfm; clean=b.clean
if page=="Overview":
    hero("CUSTOMER & PRODUCT ANALYTICS / LIVE WORKSPACE","Turn transactions into customer intelligence.","A unified view of customer value, buying patterns and product affinity — powered by RFM segmentation and item-based collaborative filtering.")
    cols=st.columns(4)
    with cols[0]: kpi("Customers",f"{len(rfm):,}","Unique customer profiles")
    with cols[1]: kpi("Net revenue",f"£{clean.Revenue.sum():,.0f}","After transaction cleaning")
    with cols[2]: kpi("Transactions",f"{clean.InvoiceNo.nunique():,}","Valid completed invoices")
    with cols[3]: kpi("Products",f"{clean.Description.nunique():,}","Distinct product descriptions")
    c1,c2=st.columns([1.35,1])
    with c1:
        st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("REVENUE MOMENTUM","Purchase activity over time")
        trend=clean.assign(Month=clean.InvoiceDate.dt.to_period("M").astype(str)).groupby("Month").agg(Revenue=("Revenue","sum"),Orders=("InvoiceNo","nunique")).reset_index()
        fig=px.area(trend,x="Month",y="Revenue",markers=True);fig.update_traces(line_color="#52e0d0",fillcolor="rgba(82,224,208,.12)");st.plotly_chart(chart_theme(fig),use_container_width=True)
        st.markdown("</div>",unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("CUSTOMER MIX","Segment distribution")
        seg=rfm.Segment.value_counts().rename_axis("Segment").reset_index(name="Customers")
        fig=px.pie(seg,names="Segment",values="Customers",hole=.68,color_discrete_sequence=["#52e0d0","#7097ff","#b18cff","#ffb86b"]);fig.update_traces(textposition="inside",textinfo="percent")
        st.plotly_chart(chart_theme(fig),use_container_width=True)
        st.markdown("</div>",unsafe_allow_html=True)
    c3,c4=st.columns(2)
    with c3:
        st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("TOP PERFORMERS","Best-selling products")
        top=clean.groupby("Description").agg(Units=("Quantity","sum"),Revenue=("Revenue","sum")).nlargest(8,"Units").reset_index()
        fig=px.bar(top.sort_values("Units"),x="Units",y="Description",orientation="h",color="Revenue",color_continuous_scale=["#243d62","#52e0d0"]);st.plotly_chart(chart_theme(fig),use_container_width=True);st.markdown("</div>",unsafe_allow_html=True)
    with c4:
        st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("GLOBAL REACH","Transaction volume by country")
        country=clean.groupby("Country").agg(Orders=("InvoiceNo","nunique"),Revenue=("Revenue","sum")).nlargest(10,"Orders").reset_index()
        fig=px.bar(country.sort_values("Orders"),x="Orders",y="Country",orientation="h",color="Orders",color_continuous_scale=["#273e68","#7097ff"]);st.plotly_chart(chart_theme(fig),use_container_width=True);st.markdown("</div>",unsafe_allow_html=True)
    st.caption(f"Active source: {st.session_state.source_name} · Latest transaction: {b.latest_date.date()} · Demo data is synthetic; upload your project dataset for final analysis.")

elif page=="Customer Segments":
    hero("RFM CUSTOMER SEGMENTATION","Know your customers. Prioritize your next move.","K-Means groups customers using recency, transaction frequency and lifetime monetary value. Segment names are assigned from observed cluster profiles.")
    cols=st.columns(4)
    for i,(name,desc) in enumerate([("High-Value","Recent, frequent, high spend"),("Regular","Steady purchasing behaviour"),("Occasional","Low-frequency buying"),("At-Risk","Long time since last purchase")]):
        count=int((rfm.Segment==name).sum())
        with cols[i]: kpi(name,f"{count:,}",desc)
    left,right=st.columns([1,1.35])
    with left:
        st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("LIVE PREDICTION","Classify a customer")
        rec=st.number_input("Recency · days since last purchase",min_value=0,value=30,step=1)
        freq=st.number_input("Frequency · completed invoices",min_value=1,value=5,step=1)
        mon=st.number_input("Monetary · total customer spend (£)",min_value=0.01,value=250.0,step=10.0)
        if st.button("Predict customer segment",use_container_width=True):
            cluster,label=predict_segment(b,rec,freq,mon)
            st.success(f"Predicted segment: {label}")
            st.caption(f"Model cluster ID: {cluster} · Prediction uses the trained scaler and K-Means model.")
        st.markdown("</div>",unsafe_allow_html=True)
    with right:
        st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("SEGMENT LANDSCAPE","RFM customer map")
        sample=rfm.sample(min(2500,len(rfm)),random_state=42)
        fig=px.scatter(sample,x="Recency",y="Monetary",size="Frequency",color="Segment",hover_data=["CustomerID"],color_discrete_map={"High-Value":"#52e0d0","Regular":"#7097ff","Occasional":"#b18cff","At-Risk":"#ffb86b"},opacity=.72)
        st.plotly_chart(chart_theme(fig),use_container_width=True);st.markdown("</div>",unsafe_allow_html=True)
    st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("CUSTOMER VALUE PROFILE","Average RFM by segment")
    profile=rfm.groupby("Segment")[ ["Recency","Frequency","Monetary"] ].mean().reset_index()
    st.dataframe(profile.style.format({"Recency":"{:.1f} days","Frequency":"{:.1f}","Monetary":"£{:,.2f}"}),use_container_width=True,hide_index=True);st.markdown("</div>",unsafe_allow_html=True)

elif page=="Product Intelligence":
    hero("ITEM-BASED COLLABORATIVE FILTERING","Find the next product customers will love.","Recommendations are generated from customer–product purchase behaviour using cosine similarity between product interaction vectors.")
    st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("PRODUCT DISCOVERY","Explore similar products")
    choices=sorted(b.product_names)
    query=st.selectbox("Choose a product",choices,index=0 if choices else None)
    if st.button("Generate 5 recommendations",use_container_width=True):
        results=recommend(b,query,5)
        if results:
            for i,item in enumerate(results,1):
                st.markdown(f"<div style='display:flex;align-items:center;gap:14px;padding:13px 15px;margin:8px 0;border:1px solid rgba(150,177,220,.14);border-radius:13px;background:rgba(23,39,62,.65)'><div style='font-size:12px;color:#52e0d0;font-weight:800'>0{i}</div><div style='flex:1;font-weight:700;color:#edf4ff'>{item['product'].title()}</div><div style='color:#9eb3ce;font-size:12px'>Similarity&nbsp; <b style='color:#52e0d0'>{item['similarity']:.3f}</b></div></div>",unsafe_allow_html=True)
        else: st.warning("No meaningful neighbours found for this product. Try another product from the catalogue.")
    st.markdown("</div>",unsafe_allow_html=True)
    st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("AFFINITY MATRIX","Product similarity heatmap")
    selected=choices[:min(24,len(choices))]
    if selected:
        idx=[b.product_index[x] for x in selected]
        mat=(b.product_matrix[idx] @ b.product_matrix[idx].T).toarray()
        fig=go.Figure(data=go.Heatmap(z=mat,x=[x[:24] for x in selected],y=[x[:24] for x in selected],colorscale=[[0,"#101d30"],[.5,"#315d82"],[1,"#52e0d0"]],zmin=0,zmax=1,hovertemplate="%{y}<br>%{x}<br>Similarity: %{z:.3f}<extra></extra>"))
        fig.update_layout(height=580);st.plotly_chart(chart_theme(fig),use_container_width=True)
    st.markdown("</div>",unsafe_allow_html=True)

elif page=="Data Explorer":
    hero("DATA QUALITY & EXPLORATION","Understand the signal before the model.","Inspect transaction quality, customer spend, product demand and temporal patterns after the required cleaning pipeline.")
    q1,q2,q3=st.columns(3)
    with q1: kpi("Rows removed",f"{len(b.raw)-len(clean):,}","Missing IDs · cancellations · invalid values")
    with q2: kpi("Countries",f"{clean.Country.nunique():,}","Distinct customer markets")
    with q3: kpi("Avg. order value",f"£{clean.groupby('InvoiceNo').Revenue.sum().mean():,.2f}","Revenue per invoice")
    a,c=st.columns(2)
    with a:
        st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("MONETARY DISTRIBUTION","Revenue per transaction")
        inv=clean.groupby("InvoiceNo").Revenue.sum().clip(upper=clean.groupby("InvoiceNo").Revenue.sum().quantile(.98))
        fig=px.histogram(inv,x="Revenue",nbins=45);fig.update_traces(marker_color="#7097ff");st.plotly_chart(chart_theme(fig),use_container_width=True);st.markdown("</div>",unsafe_allow_html=True)
    with c:
        st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("CUSTOMER SPEND","Monetary distribution")
        fig=px.histogram(rfm,x="Monetary",nbins=45);fig.update_traces(marker_color="#52e0d0");st.plotly_chart(chart_theme(fig),use_container_width=True);st.markdown("</div>",unsafe_allow_html=True)
    a,c=st.columns(2)
    with a:
        st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("RFM DISTRIBUTIONS","Customer behaviour spread")
        metric=st.selectbox("Select RFM metric",["Recency","Frequency","Monetary"])
        fig=px.histogram(rfm,x=metric,color="Segment",barmode="overlay",opacity=.72);st.plotly_chart(chart_theme(fig),use_container_width=True);st.markdown("</div>",unsafe_allow_html=True)
    with c:
        st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("TOP PRODUCTS","Demand by quantity")
        top=clean.groupby("Description").Quantity.sum().nlargest(12).sort_values().reset_index()
        fig=px.bar(top,x="Quantity",y="Description",orientation="h",color="Quantity",color_continuous_scale=["#273e68","#52e0d0"]);st.plotly_chart(chart_theme(fig),use_container_width=True);st.markdown("</div>",unsafe_allow_html=True)
    st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("CLEAN TRANSACTIONS","Sample of processed data")
    st.dataframe(clean.head(100),use_container_width=True,hide_index=True)
    st.download_button("Download cleaned transactions CSV",clean.to_csv(index=False).encode("utf-8"),"shopper_spectrum_cleaned.csv","text/csv")
    st.markdown("</div>",unsafe_allow_html=True)

elif page=="Model Lab":
    hero("MODEL PERFORMANCE & VALIDATION","Measure the model. Understand the trade-offs.","Compare candidate cluster counts using inertia and silhouette score, inspect segment profiles and export the trained model bundle.")
    c1,c2=st.columns(2)
    with c1:
        st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("ELBOW METHOD","Within-cluster sum of squares")
        fig=px.line(b.evaluation,x="k",y="inertia",markers=True);fig.update_traces(line_color="#52e0d0",marker_size=9);st.plotly_chart(chart_theme(fig),use_container_width=True);st.markdown("</div>",unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("SILHOUETTE ANALYSIS","Cluster separation quality")
        fig=px.bar(b.evaluation,x="k",y="silhouette",text_auto=".3f",color="silhouette",color_continuous_scale=["#263d64","#52e0d0"]);st.plotly_chart(chart_theme(fig),use_container_width=True);st.markdown("</div>",unsafe_allow_html=True)
    st.markdown("<div class='panel'>",unsafe_allow_html=True);panel_head("MODEL SCORECARD","Candidate evaluation")
    st.dataframe(b.evaluation.style.format({"inertia":"{:,.2f}","silhouette":"{:.4f}"}),use_container_width=True,hide_index=True)
    st.caption(f"Selected K-Means model: {b.model.n_clusters} clusters · random_state=42 · n_init=20 · StandardScaler with log1p transform on Frequency and Monetary.")
    st.markdown("</div>",unsafe_allow_html=True)
    import joblib
    artifact={"model":b.model,"scaler":b.scaler,"rfm":b.rfm,"evaluation":b.evaluation,"product_names":b.product_names,"product_matrix":b.product_matrix,"product_index":b.product_index,"latest_date":b.latest_date}
    buf=io.BytesIO();joblib.dump(artifact,buf)
    st.download_button("↓ Export trained model bundle",buf.getvalue(),"shopper_spectrum_model.joblib","application/octet-stream")

st.markdown("<div style='text-align:center;color:#60748f;font-size:11px;padding:22px 0 0;border-top:1px solid rgba(150,177,220,.1);margin-top:28px'>SHOPPER SPECTRUM · CUSTOMER INTELLIGENCE PLATFORM · BUILT WITH PYTHON & MACHINE LEARNING</div>",unsafe_allow_html=True)
