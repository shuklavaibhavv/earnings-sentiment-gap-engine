import os
import json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Set page configuration first
st.set_page_config(
    layout="wide",
    page_title="Earnings Sentiment Gap Engine — Research Dashboard",
    page_icon="📈"
)

# Load data and regression results
@st.cache_data
def load_data():
    path = "data/final/regression_dataset.parquet"
    if not os.path.exists(path):
        st.error(f"Dataset not found at {path}. Please run Phase 4 first.")
        st.stop()
    df = pd.read_parquet(path)
    # Ensure display_name is present
    df["display_name"] = df["ticker"] + " (" + df["date"] + ")"
    return df

@st.cache_data
def load_regression_results():
    path = "data/final/regression_results.json"
    if not os.path.exists(path):
        st.error(f"Regression results JSON not found at {path}. Please run Phase 4 first.")
        st.stop()
    with open(path, "r") as f:
        return json.load(f)

# Helper function to render a Bloomberg-terminal-style metric tile
def metric_tile(label, value, subtext=None, border_color="#8a1f2d"):
    st.markdown(f"""
    <div style="background-color: #134074; border-left: 5px solid {border_color}; padding: 15px; border-radius: 4px; margin-bottom: 10px; height: 110px;">
        <div style="font-size: 0.85em; color: #a5b4fc; text-transform: uppercase; letter-spacing: 1px; font-weight: 500;">{label}</div>
        <div style="font-size: 1.8em; font-weight: bold; margin-top: 5px; color: #eef4f8; line-height: 1.2;">{value}</div>
        {f'<div style="font-size: 0.8em; color: #94a3b8; margin-top: 2px;">{subtext}</div>' if subtext else ''}
    </div>
    """, unsafe_allow_html=True)

df = load_data()
results = load_regression_results()

# Tab Layout
tab_overview, tab_explorer, tab_results, tab_methodology = st.tabs([
    "Overview", 
    "Company Explorer", 
    "Regression Results", 
    "Methodology & Limitations"
])

# ==========================================
# TAB 1: OVERVIEW
# ==========================================
with tab_overview:
    st.title("Earnings Sentiment Gap Engine")
    st.markdown(
        "**Core Finding:** Across 188 earnings calls (2016–2020), the sentiment divergence between "
        "prepared remarks and analyst Q&A predicts forward 3-day abnormal returns, with a "
        "statistically significant negative relationship ($p = 0.031$, outlier-excluded sample)."
    )
    
    st.markdown("---")
    
    # Four summary metric tiles
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_tile(
            label="Total Sample Size", 
            value=f"{results['sample_size']} Calls", 
            subtext=f"Excluded {results['dropped_null_sue']} calls with missing SUE",
            border_color="#1e3a8a"
        )
    with col2:
        mean_gap = df["Sentiment_Gap"].mean()
        metric_tile(
            label="Mean Sentiment Gap", 
            value=f"{mean_gap:.4f}", 
            subtext="QA NSS - Presentation NSS",
            border_color="#10b981"
        )
    with col3:
        mean_car = df["CAR"].mean()
        metric_tile(
            label="Mean 3-Day CAR", 
            value=f"{mean_car*100:.2f}%", 
            subtext="Market-Adjusted vs SPY",
            border_color="#1e3a8a"
        )
    with col4:
        # Find Sentiment Gap R^2 in Outlier-Excluded
        sg_res = next(x for x in results["outlier_excluded"] if x["predictor"] == "Sentiment_Gap")
        metric_tile(
            label="Best Predictor R²", 
            value=f"{sg_res['r_squared']:.4f}", 
            subtext="Sentiment_Gap (Outlier-Excluded)",
            border_color="#d97706"
        )

    st.markdown("### Dataset Distribution")
    
    # Histogram of Sentiment Gap
    fig_hist = px.histogram(
        df, 
        x="Sentiment_Gap", 
        nbins=25, 
        title="Distribution of Sentiment Gap (Q&A NSS - Presentation NSS) across all calls"
    )
    fig_hist.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#eef4f8"),
        xaxis=dict(gridcolor="#134074", title="Sentiment Gap (QA NSS - Presentation NSS)"),
        yaxis=dict(gridcolor="#134074", title="Frequency"),
        title_font=dict(size=16)
    )
    fig_hist.add_vline(x=mean_gap, line_dash="dash", line_color="#d97706")
    fig_hist.add_annotation(
        x=mean_gap, 
        y=15, 
        text=f"Mean: {mean_gap:.4f}", 
        showarrow=True, 
        arrowhead=1, 
        arrowcolor="#d97706",
        font=dict(color="#d97706")
    )
    st.plotly_chart(fig_hist, use_container_width=True)
    st.caption("Distribution of the Sentiment Gap across the dataset. The metric exhibits a slightly negative mean, indicating that on average, Q&A sections are slightly less optimistic than the prepared remarks.")

    st.markdown("---")
    st.markdown("### How to Read This Dashboard")
    st.info(
        "This dashboard allows you to explore how firms' internal sentiment dynamics correlate with "
        "market reactions. \n\n"
        "1. Use **Company Explorer** to inspect individual company transcripts, view their Presentation vs Q&A "
        "scores, and visualize where they lie relative to the fitted OLS regression line.\n"
        "2. Review the **Regression Results** tab to compare the predictive power of Sentiment Gap, QA NSS, and "
        "Overall NSS (naive baseline).\n"
        "3. Understand limitations and pipeline methodologies in the **Methodology & Limitations** tab."
    )

# ==========================================
# TAB 2: COMPANY EXPLORER
# ==========================================
with tab_explorer:
    st.subheader("Transcript Explorer")
    
    # Dropdown selector
    selected_name = st.selectbox("Select Earnings Call", df["display_name"].sort_values())
    call_row = df[df["display_name"] == selected_name].iloc[0]

    st.markdown("---")
    
    # Selected Call Metrics
    col_explorer_1, col_explorer_2, col_explorer_3 = st.columns(3)
    with col_explorer_1:
        metric_tile(
            label="Presentation NSS", 
            value=f"{call_row['Presentation_NSS']:.4f}", 
            subtext=f"Sentences: {call_row['Presentation_sentence_count']}",
            border_color="#1d4ed8"
        )
    with col_explorer_2:
        metric_tile(
            label="Q&A NSS", 
            value=f"{call_row['QA_NSS']:.4f}", 
            subtext=f"Sentences: {call_row['QA_sentence_count']}",
            border_color="#10b981"
        )
    with col_explorer_3:
        # Green if negative gap (safe direction), Amber/Red if positive gap (predicts lower returns)
        gap = call_row["Sentiment_Gap"]
        border_col = "#8a1f2d" if gap > 0 else "#10b981"
        direction_text = "Lower Returns Predicted" if gap > 0 else "Neutral/Positive Returns Predicted"
        metric_tile(
            label="Sentiment Gap", 
            value=f"{gap:.4f}", 
            subtext=direction_text,
            border_color=border_col
        )
        st.caption(
            "Sentiment Gap is colored Red if positive, since positive sentiment gaps predict lower "
            "post-earnings abnormal returns under the confirmed OLS regression model (spin correction effect)."
        )

    # Charts
    col_charts_1, col_charts_2 = st.columns([2, 3])
    
    with col_charts_1:
        # Bar Chart
        fig_bar = go.Figure(data=[
            go.Bar(name='Presentation NSS', x=['Presentation'], y=[call_row['Presentation_NSS']], marker_color='#1d4ed8'),
            go.Bar(name='Q&A NSS', x=['Q&A'], y=[call_row['QA_NSS']], marker_color='#10b981')
        ])
        fig_bar.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#eef4f8"),
            title=f"Net Sentiment Score: Prepared vs Q&A for {call_row.ticker}",
            xaxis=dict(title="Section"),
            yaxis=dict(title="NSS Score", range=[-1.0, 1.0]),
            title_font=dict(size=14)
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        st.caption("Comparison of Net Sentiment Score (NSS) between the prepared remarks (Presentation) and the Q&A session.")

    with col_charts_2:
        # Scatter Plot with Regression Line
        # Let the user choose outlier handling for the plot
        sample_opt = st.radio("OLS Line Specification", ["Outlier-Excluded Sample", "Winsorized Sample"])
        
        # Load correct coefficients
        spec_key = "outlier_excluded" if sample_opt == "Outlier-Excluded Sample" else "winsorized"
        sg_coeff = next(x for x in results[spec_key] if x["predictor"] == "Sentiment_Gap")
        
        beta = sg_coeff["beta"]
        intercept = sg_coeff["intercept"]
        beta_sue = sg_coeff["beta_sue"]
        mean_sue = df["SUE_winsorized"].mean()
        
        # Compute exact fitted line coordinates
        x_min = df["Sentiment_Gap"].min()
        x_max = df["Sentiment_Gap"].max()
        x_line = np.linspace(x_min, x_max, 100)
        # y = intercept + beta * x + beta_sue * mean_sue
        y_line = intercept + beta * x_line + beta_sue * mean_sue
        
        # Define scatter data
        scatter_df = df.copy()
        if spec_key == "outlier_excluded":
            q01 = df["CAR"].quantile(0.01)
            q99 = df["CAR"].quantile(0.99)
            scatter_df = scatter_df[(scatter_df["CAR"] > q01) & (scatter_df["CAR"] < q99)]
            y_col = "CAR"
        else:
            y_col = "CAR_winsorized"

        fig_scatter = go.Figure()
        
        # Background scatter
        fig_scatter.add_trace(go.Scatter(
            x=scatter_df["Sentiment_Gap"],
            y=scatter_df[y_col],
            mode='markers',
            name='Other Calls',
            marker=dict(color='#475569', size=6, opacity=0.7),
            text=scatter_df["display_name"]
        ))
        
        # Highlight selected call
        # Make sure the selected call is still in the sample
        highlight_df = scatter_df[scatter_df["display_name"] == selected_name]
        if not highlight_df.empty:
            fig_scatter.add_trace(go.Scatter(
                x=highlight_df["Sentiment_Gap"],
                y=highlight_df[y_col],
                mode='markers',
                name='Selected Call',
                marker=dict(color='#d97706', size=14, symbol='diamond', line=dict(color='#eef4f8', width=2))
            ))
            
        # OLS Line
        fig_scatter.add_trace(go.Scatter(
            x=x_line,
            y=y_line,
            mode='lines',
            name='Fitted OLS Line',
            line=dict(color='#8a1f2d', width=2, dash='dash')
        ))
        
        fig_scatter.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#eef4f8"),
            title=f"Sentiment Gap vs CAR ({sample_opt})",
            xaxis=dict(gridcolor="#134074", title="Sentiment Gap (QA NSS - Presentation NSS)"),
            yaxis=dict(gridcolor="#134074", title="Post-Earnings CAR"),
            title_font=dict(size=14)
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
        st.caption(f"Scatter plot showing all calls under the {sample_opt} specification. The OLS line demonstrates the negative relationship: higher sentiment gaps correlate with lower abnormal returns.")

# ==========================================
# TAB 3: REGRESSION RESULTS
# ==========================================
with tab_results:
    st.subheader("Ordinary Least Squares (OLS) Regressions Summary")
    
    st.markdown("These tables compare the predictive power of the sentiment indicators controlling for earnings surprise (SUE).")

    # Table 1: Winsorized Sample
    st.markdown("#### Specification 1: Winsorized Sample (N = 185)")
    df_win_tab = pd.DataFrame(results["winsorized"])
    df_win_tab = df_win_tab.rename(columns={
        "predictor": "Predictor",
        "beta": "Beta Coef",
        "t_stat": "t-statistic",
        "p_value": "p-value",
        "r_squared": "R²",
        "beta_sue": "SUE Coef",
        "t_stat_sue": "SUE t-stat"
    })
    st.dataframe(
        df_win_tab[["Predictor", "Beta Coef", "t-statistic", "p-value", "R²", "SUE Coef", "SUE t-stat"]],
        hide_index=True
    )
    
    # Table 2: Outlier-Excluded Sample
    st.markdown("#### Specification 2: Outlier-Excluded Sample (N = 181)")
    df_out_tab = pd.DataFrame(results["outlier_excluded"])
    df_out_tab = df_out_tab.rename(columns={
        "predictor": "Predictor",
        "beta": "Beta Coef",
        "t_stat": "t-statistic",
        "p_value": "p-value",
        "r_squared": "R²",
        "beta_sue": "SUE Coef",
        "t_stat_sue": "SUE t-stat"
    })
    st.dataframe(
        df_out_tab[["Predictor", "Beta Coef", "t-statistic", "p-value", "R²", "SUE Coef", "SUE t-stat"]],
        hide_index=True
    )

    st.markdown("---")
    st.markdown("### Explanatory Rationale")
    st.info(
        "A 'winning predictor' is the sentiment metric that explains the highest proportion of the "
        "variance in abnormal returns (highest $R^2$) and exhibits the most robust relationship (highest "
        "$|t\\text{-stat}|$). The fact that `Sentiment_Gap` consistently outperforms the other metrics in both "
        "winsorized and outlier-excluded specifications confirms the structural validity of splitting earnings "
        "calls into separate presentation and Q&A components."
    )

# ==========================================
# TAB 4: METHODOLOGY & LIMITATIONS
# ==========================================
with tab_methodology:
    st.subheader("Methodology Overview")
    
    st.markdown(
        "This project processes raw earnings transcripts to evaluate internal sentiment divergence. "
        "The pipeline runs as follows:"
    )
    
    col_meth1, col_meth2, col_meth3 = st.columns(3)
    with col_meth1:
        st.markdown("**1. Data & Preprocessing**")
        st.write(
            "Transcripts are split into 'Presentation' (prepared remarks) and 'Q&A' (analyst interaction) "
            "using high-precision text markers. Sentences are tokenized using spaCy to isolate granular clauses."
        )
    with col_meth2:
        st.markdown("**2. FinBERT Sentiment Engine**")
        st.write(
            "ProsusAI/FinBERT scores every sentence as Positive, Negative, or Neutral. We compute Net Sentiment "
            "Scores (NSS) for each section, and define Sentiment Gap as QA NSS - Presentation NSS."
        )
    with col_meth3:
        st.markdown("**3. Event Study & Regressions**")
        st.write(
            "Using ticker prices vs. SPY, we compute 3-day event-window Cumulative Abnormal Returns (CAR) around "
            "earnings releases. We run SUE-controlled robust regressions (HC3 standard errors) to backtest the signal."
        )
        
    st.markdown("---")
    
    st.subheader("Key Limitations")
    st.markdown(
        "As with any empirical quant research study, the findings are subject to several limitations:"
    )
    
    st.markdown(
        "- **Survivorship Bias**: The dataset comprises major S&P 500 technology firms (e.g. AAPL, AMZN, MSFT) that survived the 2016-2020 regime, which may skew return characteristics.\n"
        "- **Single Regime**: The analysis is restricted to the 2016-2020 period. Findings may not generalize to different market regimes (e.g. high-inflation or high-rate environments).\n"
        "- **Single Benchmark**: Market adjustments are calculated solely relative to SPY, rather than industry/sector-specific benchmarks.\n"
        "- **Small Sample Size**: The dataset spans 188 calls, which limits statistical power and makes significance levels highly sensitive to individual outliers.\n"
        "- **Signal-Discovery Framing**: This is an exploratory academic study, not a tradeable backtested execution strategy. Transaction costs, bid-ask spread, and execution delays are ignored.\n"
        "- **Marginal Significance**: While significant at the 5% level in the outlier-excluded sample ($p = 0.031$), the Sentiment Gap is only marginally significant in the winsorized sample ($p = 0.081$)."
    )
