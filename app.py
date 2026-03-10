import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Sentiment Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI Sentiment Dashboard")
st.markdown("Analyze sentiment of reviews, tickets, or any text — powered by OpenAI GPT-4o mini.")
st.divider()

# ── Sidebar ──
with st.sidebar:
    st.header("Analysis Mode")
    mode = st.radio(
        "Choose mode:",
        ["Single Text", "Bulk Text", "CSV Upload", "OpenAI Batch API"],
        index=0
    )
    st.divider()
    st.markdown("**API Used:** OpenAI Chat Completions (`gpt-4o-mini`)")
    st.markdown("**Batch API:** 50% cheaper, async processing")
    st.markdown("**Max texts:** 100 per request")

# ── Load samples ──
try:
    samples_resp = requests.get(f"{API_URL}/sample-texts", timeout=3)
    sample_groups = samples_resp.json()["samples"] if samples_resp.status_code == 200 else []
except Exception:
    sample_groups = []


# ── Helper: render results ──
def render_results(data):
    results = data.get("results", [])
    summary = data.get("summary", {})

    if not results:
        st.warning("No results to display.")
        return

    # ── Summary metrics ──
    st.subheader("Summary")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Analyzed", summary.get("total_analyzed", len(results)))
    m2.metric("Overall Sentiment", summary.get("overall_sentiment", "—"))
    m3.metric("Avg Score", summary.get("average_score", "—"))

    breakdown = summary.get("breakdown", {})
    m4.metric("Positive", f"{breakdown.get('positive', 0)} ({breakdown.get('positive_pct', 0)}%)")
    m5.metric("Negative", f"{breakdown.get('negative', 0)} ({breakdown.get('negative_pct', 0)}%)")

    if summary.get("top_emotions"):
        st.markdown("**Top Emotions:** " + "  ".join([f"`{e}`" for e in summary["top_emotions"]]))

    st.divider()

    # ── Charts ──
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Sentiment Breakdown**")
        pie_data = {
            "Sentiment": ["Positive", "Neutral", "Negative"],
            "Count": [
                breakdown.get("positive", 0),
                breakdown.get("neutral", 0),
                breakdown.get("negative", 0)
            ]
        }
        fig_pie = px.pie(
            pie_data, values="Count", names="Sentiment",
            color="Sentiment",
            color_discrete_map={"Positive": "#27AE60", "Neutral": "#F39C12", "Negative": "#E74C3C"},
            hole=0.4
        )
        fig_pie.update_layout(margin=dict(t=0, b=0, l=0, r=0), height=280)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        st.markdown("**Score Distribution**")
        scores = [r.get("score", 0) for r in results]
        fig_hist = px.histogram(
            x=scores, nbins=20,
            color_discrete_sequence=["#2E86C1"],
            labels={"x": "Sentiment Score"}
        )
        fig_hist.update_layout(margin=dict(t=0, b=0, l=0, r=0), height=280, showlegend=False)
        st.plotly_chart(fig_hist, use_container_width=True)

    with col3:
        st.markdown("**Sentiment by Item**")
        df_bar = pd.DataFrame([{
            "id": r.get("id", str(i+1)),
            "score": r.get("score", 0),
            "sentiment": r.get("sentiment", "Neutral")
        } for i, r in enumerate(results)])
        fig_bar = px.bar(
            df_bar, x="id", y="score", color="sentiment",
            color_discrete_map={"Positive": "#27AE60", "Neutral": "#F39C12", "Negative": "#E74C3C"},
        )
        fig_bar.update_layout(margin=dict(t=0, b=0, l=0, r=0), height=280, showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # ── Results table ──
    st.subheader("Detailed Results")

    SENTIMENT_ICON = {"Positive": "🟢", "Neutral": "🟡", "Negative": "🔴"}

    for r in results:
        icon = SENTIMENT_ICON.get(r.get("sentiment"), "⚪")
        with st.expander(f"{icon} [{r.get('id', '?')}] {r.get('text', '')[:80]}..."):
            c1, c2, c3 = st.columns(3)
            c1.metric("Sentiment", r.get("sentiment", "—"))
            c2.metric("Score", r.get("score", "—"))
            c3.metric("Confidence", f"{r.get('confidence', 0)}%")
            st.markdown(f"**Summary:** {r.get('summary', '')}")
            st.markdown(f"**Key Phrase:** `{r.get('key_phrase', '')}`")
            if r.get("emotions"):
                st.markdown("**Emotions:** " + "  ".join([f"`{e}`" for e in r["emotions"]]))

    # ── Export ──
    st.divider()
    export_data = [{
        "id": r.get("id"),
        "text": r.get("text", ""),
        "sentiment": r.get("sentiment"),
        "score": r.get("score"),
        "confidence": r.get("confidence"),
        "key_phrase": r.get("key_phrase"),
        "emotions": ", ".join(r.get("emotions", [])),
        "summary": r.get("summary")
    } for r in results]
    df_export = pd.DataFrame(export_data)
    st.download_button(
        "⬇️ Export Results as CSV",
        df_export.to_csv(index=False),
        file_name="sentiment_results.csv",
        mime="text/csv"
    )


# ══════════════════════════════════════════
# MODE: Single Text
# ══════════════════════════════════════════
if mode == "Single Text":
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Input")
        text_input = st.text_area("Enter text to analyze:", height=200,
                                  placeholder="Paste any review, comment, or feedback here...")
        analyze_btn = st.button("Analyze Sentiment", type="primary",
                                disabled=not text_input.strip())

    with col2:
        st.subheader("Result")
        if analyze_btn and text_input.strip():
            with st.spinner("Analyzing with GPT-4o mini..."):
                try:
                    resp = requests.post(f"{API_URL}/analyze", json={"text": text_input})
                    if resp.status_code == 200:
                        r = resp.json()["result"]
                        SENTIMENT_COLOR = {"Positive": "green", "Neutral": "orange", "Negative": "red"}
                        color = SENTIMENT_COLOR.get(r.get("sentiment"), "gray")
                        st.markdown(f"### :{color}[{r.get('sentiment')}]")

                        c1, c2 = st.columns(2)
                        c1.metric("Score", r.get("score"))
                        c2.metric("Confidence", f"{r.get('confidence')}%")

                        # Gauge chart
                        fig_gauge = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=r.get("score", 0),
                            domain={"x": [0, 1], "y": [0, 1]},
                            title={"text": "Sentiment Score"},
                            gauge={
                                "axis": {"range": [-1, 1]},
                                "bar": {"color": "#2E86C1"},
                                "steps": [
                                    {"range": [-1, -0.2], "color": "#FADBD8"},
                                    {"range": [-0.2, 0.2], "color": "#FEF9E7"},
                                    {"range": [0.2, 1], "color": "#D5F5E3"},
                                ]
                            }
                        ))
                        fig_gauge.update_layout(height=250, margin=dict(t=30, b=0, l=20, r=20))
                        st.plotly_chart(fig_gauge, use_container_width=True)

                        st.markdown(f"**Summary:** {r.get('summary')}")
                        st.markdown(f"**Key Phrase:** `{r.get('key_phrase')}`")
                        if r.get("emotions"):
                            st.markdown("**Emotions:** " + "  ".join([f"`{e}`" for e in r["emotions"]]))
                        st.caption(f"Tokens used: {r.get('tokens_used', '—')}")
                    else:
                        st.error(f"Error: {resp.text}")
                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to API. Make sure FastAPI is running on port 8000.")
        else:
            st.info("Enter text on the left and click Analyze.")


# ══════════════════════════════════════════
# MODE: Bulk Text
# ══════════════════════════════════════════
elif mode == "Bulk Text":
    st.subheader("Bulk Text Analysis")

    if sample_groups:
        st.markdown("**Load sample texts:**")
        group_names = ["-- Select a sample group --"] + [g["label"] for g in sample_groups]
        selected_group = st.selectbox("", group_names)
        if selected_group != "-- Select a sample group --":
            group = next(g for g in sample_groups if g["label"] == selected_group)
            st.session_state["bulk_texts"] = "\n".join(group["texts"])

    bulk_input = st.text_area(
        "Enter one text per line:",
        value=st.session_state.get("bulk_texts", ""),
        height=250,
        placeholder="Enter each review or comment on a new line..."
    )
    analyze_btn = st.button("Analyze All", type="primary",
                            disabled=not bulk_input.strip())

    if analyze_btn and bulk_input.strip():
        lines = [l.strip() for l in bulk_input.strip().split("\n") if l.strip()]
        texts = [{"id": str(i+1), "text": t} for i, t in enumerate(lines)]

        with st.spinner(f"Analyzing {len(texts)} texts with GPT-4o mini..."):
            try:
                resp = requests.post(f"{API_URL}/analyze/batch",
                                     json={"texts": texts, "use_batch": False})
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(f"Analyzed {data['processed']} texts in {data['elapsed_seconds']}s")
                    render_results(data)
                else:
                    st.error(f"Error: {resp.text}")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to API. Make sure FastAPI is running on port 8000.")


# ══════════════════════════════════════════
# MODE: CSV Upload
# ══════════════════════════════════════════
elif mode == "CSV Upload":
    st.subheader("CSV Upload")
    st.markdown("Upload a CSV file with a **`text`** column. Up to 100 rows will be analyzed.")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file:
        st.info(f"File: {uploaded_file.name}")
        analyze_btn = st.button("Analyze CSV", type="primary")
        if analyze_btn:
            with st.spinner("Uploading and analyzing..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/analyze/csv",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        st.success(f"Analyzed {data['processed']} rows.")
                        render_results(data)
                    else:
                        st.error(f"Error: {resp.text}")
                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to API. Make sure FastAPI is running on port 8000.")


# ══════════════════════════════════════════
# MODE: OpenAI Batch API
# ══════════════════════════════════════════
elif mode == "OpenAI Batch API":
    st.subheader("OpenAI Batch API")
    st.info("The Batch API processes requests asynchronously at **50% lower cost**. Results are ready within 24 hours (usually much faster).")

    tab1, tab2 = st.tabs(["Submit Batch", "Check Status"])

    with tab1:
        bulk_input = st.text_area(
            "Enter one text per line:",
            height=200,
            placeholder="Enter texts to batch process..."
        )
        submit_btn = st.button("Submit Batch Job", type="primary",
                               disabled=not bulk_input.strip())
        if submit_btn and bulk_input.strip():
            lines = [l.strip() for l in bulk_input.strip().split("\n") if l.strip()]
            texts = [{"id": str(i+1), "text": t} for i, t in enumerate(lines)]
            with st.spinner("Submitting batch to OpenAI..."):
                try:
                    resp = requests.post(f"{API_URL}/analyze/batch",
                                         json={"texts": texts, "use_batch": True})
                    if resp.status_code == 200:
                        data = resp.json()
                        st.success(f"Batch submitted! ID: `{data['batch_id']}`")
                        st.json(data)
                    else:
                        st.error(f"Error: {resp.text}")
                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to API.")

    with tab2:
        batch_id = st.text_input("Enter Batch ID:", placeholder="batch_abc123...")
        check_btn = st.button("Check Status", disabled=not batch_id.strip())
        if check_btn and batch_id.strip():
            with st.spinner("Checking batch status..."):
                try:
                    resp = requests.get(f"{API_URL}/batch/status/{batch_id.strip()}")
                    if resp.status_code == 200:
                        data = resp.json()
                        st.markdown(f"**Status:** `{data['status']}`")
                        st.json(data.get("request_counts", {}))
                        if data.get("results"):
                            render_results(data)
                    else:
                        st.error(f"Error: {resp.text}")
                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to API.")
