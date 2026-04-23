import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from analyzer import load_data, calculate_waste, generate_suggestions, get_summary
from carbon   import add_carbon_estimates
from ml_model import get_or_train, predict_anomalies
from utils    import format_currency, format_carbon, validate_uploaded_csv

st.set_page_config(
    page_title="GreenCloud Optimizer",
    page_icon="🌱",
    layout="wide"
)

# ── Custom theme overrides ──────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stMetricValue"] { font-size: 1.6rem; font-weight: 600; }
[data-testid="stMetricDelta"] { font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🌱 GreenCloud")
    st.caption("Cloud Cost & Carbon Optimizer")
    st.divider()

    mode = st.radio("Data source", ["Use sample data", "Upload my CSV"])

    if mode == "Upload my CSV":
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded:
            raw_df = pd.read_csv(uploaded)
            valid, msg = validate_uploaded_csv(raw_df)
            if not valid:
                st.error(msg)
                st.stop()
        else:
            st.info("Awaiting upload…")
            st.stop()
    else:
        raw_df = load_data("data/sample_data.csv")

    st.divider()
    st.caption("Made with Python · Scikit-learn · Streamlit")


# ── Pipeline ─────────────────────────────────────────────────────────────────
with st.spinner("Analyzing resources…"):
    df = calculate_waste(raw_df)
    model, scaler = get_or_train(df)
    df = predict_anomalies(df, model, scaler)
    df = add_carbon_estimates(df)
    summary = get_summary(df)
    suggestions = generate_suggestions(df)


# ── Header ───────────────────────────────────────────────────────────────────
st.title("GreenCloud Optimizer")
st.caption("Identify waste, cut costs, reduce carbon — powered by ML anomaly detection")
st.divider()


# ── KPI Row ──────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total instances",   summary['total_instances'])
k2.metric("Total cloud cost",  format_currency(summary['total_cost_usd']))
k3.metric("Estimated waste",   format_currency(summary['wasted_cost_usd']),
          delta=f"-{100*summary['wasted_cost_usd']/max(summary['total_cost_usd'],1):.0f}%",
          delta_color="inverse")
k4.metric("Total carbon",      format_carbon(df['carbon_kg'].sum()))
k5.metric("Idle instances",    f"{summary['idle_count']} / {summary['total_instances']}")


st.divider()
tab1, tab2, tab3, tab4 = st.tabs(["Dashboard", "Resource analysis", "ML anomalies", "Suggestions"])


# ── Tab 1: Dashboard ──────────────────────────────────────────────────────────
with tab1:
    c1, c2 = st.columns(2)

    with c1:
        status_counts = df['status'].value_counts().reset_index()
        status_counts.columns = ['Status', 'Count']
        fig_pie = px.pie(
            status_counts, names='Status', values='Count',
            title='Resource status breakdown',
            color='Status',
            color_discrete_map={
                'idle': '#E24B4A',
                'normal': '#1D9E75',
                'over-utilized': '#EF9F27'
            },
            hole=0.4
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        region_carbon = df.groupby('region')['carbon_kg'].sum().reset_index()
        fig_bar = px.bar(
            region_carbon, x='region', y='carbon_kg',
            title='Carbon emissions by region (kg CO₂)',
            color='carbon_kg',
            color_continuous_scale=['#1D9E75', '#EF9F27', '#E24B4A'],
            labels={'carbon_kg': 'Carbon (kg CO₂)', 'region': 'Region'}
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    fig_scatter = px.scatter(
        df, x='cpu_usage_pct', y='cost_usd',
        color='status', size='running_hours',
        hover_data=['instance_id', 'instance_type', 'region'],
        title='Cost vs CPU usage (bubble size = running hours)',
        color_discrete_map={
            'idle': '#E24B4A',
            'normal': '#1D9E75',
            'over-utilized': '#EF9F27'
        },
        labels={'cpu_usage_pct': 'CPU usage (%)', 'cost_usd': 'Cost (USD)'}
    )
    fig_scatter.add_vline(x=10, line_dash="dash", line_color="red",
                          annotation_text="Idle threshold (10%)")
    fig_scatter.add_vline(x=85, line_dash="dash", line_color="orange",
                          annotation_text="Over-utilization (85%)")
    st.plotly_chart(fig_scatter, use_container_width=True)


# ── Tab 2: Resource Analysis ──────────────────────────────────────────────────
with tab2:
    st.subheader("All resources")

    status_filter = st.multiselect(
        "Filter by status",
        options=['idle', 'normal', 'over-utilized'],
        default=['idle', 'normal', 'over-utilized']
    )

    filtered = df[df['status'].isin(status_filter)][[
        'instance_id', 'instance_type', 'region',
        'cpu_usage_pct', 'running_hours', 'cost_usd',
        'wasted_cost_usd', 'carbon_kg', 'status'
    ]].sort_values('wasted_cost_usd', ascending=False)

    st.dataframe(
        filtered.style.format({
            'cpu_usage_pct':  '{:.1f}%',
            'cost_usd':       '${:.2f}',
            'wasted_cost_usd':'${:.2f}',
            'carbon_kg':      '{:.3f} kg',
        }),
        use_container_width=True,
        height=400
    )

    st.download_button(
        "Download filtered results as CSV",
        data=filtered.to_csv(index=False),
        file_name="greencloud_analysis.csv",
        mime="text/csv"
    )


# ── Tab 3: ML Anomalies ───────────────────────────────────────────────────────
with tab3:
    st.subheader("ML anomaly detection — Isolation Forest")
    st.caption(
        "Instances flagged as anomalous based on the combined pattern of "
        "CPU usage, running hours, and cost. These may not be 'idle' by threshold "
        "but are statistically unusual across all three dimensions."
    )

    anomalies = df[df['is_anomaly'] == -1].sort_values('anomaly_score_pct', ascending=False)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric("Anomalies detected", len(anomalies))
        st.metric("Anomaly rate", f"{100*len(anomalies)/len(df):.1f}%")

    with col2:
        fig_anom = px.scatter(
            df, x='cpu_usage_pct', y='cost_usd',
            color=df['is_anomaly'].map({-1: 'Anomaly', 1: 'Normal'}),
            color_discrete_map={'Anomaly': '#E24B4A', 'Normal': '#1D9E75'},
            hover_data=['instance_id', 'anomaly_score_pct'],
            title='Anomaly detection result',
            labels={'cpu_usage_pct': 'CPU (%)', 'cost_usd': 'Cost (USD)',
                    'color': 'ML result'}
        )
        st.plotly_chart(fig_anom, use_container_width=True)

    st.dataframe(
        anomalies[['instance_id', 'instance_type', 'region',
                   'cpu_usage_pct', 'cost_usd', 'anomaly_score_pct', 'status']]
        .style.format({'cpu_usage_pct': '{:.1f}%', 'cost_usd': '${:.2f}',
                       'anomaly_score_pct': '{:.1f}'}),
        use_container_width=True
    )


# ── Tab 4: Suggestions ────────────────────────────────────────────────────────
with tab4:
    st.subheader("Optimization suggestions")

    total_saving = sum(s['saving_usd'] for s in suggestions)
    total_carbon_saving = df['carbon_saving_kg'].sum()

    sa1, sa2 = st.columns(2)
    sa1.metric("Potential cost saving",   format_currency(total_saving))
    sa2.metric("Potential carbon saving", format_carbon(total_carbon_saving))

    st.divider()

    for s in suggestions[:20]:   # show top 20
        with st.expander(f"{s['instance_id']} — {s['action']}"):
            st.write(f"**Instance type:** {s['type']}")
            st.write(f"**Reason:** {s['reason']}")
            if s['saving_usd'] > 0:
                st.success(f"Estimated saving: {format_currency(s['saving_usd'])}/month")