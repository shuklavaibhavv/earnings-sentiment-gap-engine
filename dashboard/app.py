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
    page_title="Earnings Sentiment Gap Engine — Institutional Research",
    page_icon="📈"
)

# Inject custom CSS for serif header typography and clean light layout
st.markdown("""
<style>
    /* Headers typography (Serif, Navy) */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Georgia', 'Times New Roman', serif !important;
        color: #0B2545 !important;
        font-weight: 700 !important;
    }
    
    /* Body text typography (Clean Sans-Serif) */
    p, span, label, .stMarkdown {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif !important;
        color: #1A1A1A !important;
    }
    
    /* Remove default Streamlit border shadow elements */
    div[data-testid="metric-container"] {
        background-color: #F4F5F7 !important;
        border: 1px solid #D1D5DB !important;
        border-left: 4px solid #0B2545 !important;
        padding: 10px 15px !important;
        border-radius: 0px !important;
        box-shadow: none !important;
    }
    
    /* Tab border adjustments */
    button[data-baseweb="tab"] {
        font-family: 'Georgia', serif !important;
        font-size: 1.05em !important;
    }
</style>
""", unsafe_allow_html=True)

# Load data and regression results
@st.cache_data
def load_data():
    path = "data/final/regression_dataset.parquet"
    if not os.path.exists(path):
        st.error(f"Dataset not found at {path}. Please run Phase 4 first.")
        st.stop()
    df = pd.read_parquet(path)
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

# Helper function to render a Bloomberg-terminal-style flat metric tile
def metric_tile(label, value, subtext=None, border_color="#0B2545"):
    st.markdown(f"""
    <div style="background-color: #F4F5F7; border: 1px solid #D1D5DB; border-left: 4px solid {border_color}; padding: 12px 15px; border-radius: 0px; margin-bottom: 10px; height: 100px;">
        <div style="font-size: 0.8em; color: #6B7280; text-transform: uppercase; letter-spacing: 1px; font-family: sans-serif; font-weight: 600;">{label}</div>
        <div style="font-size: 1.7em; font-weight: bold; margin-top: 2px; color: #1A1A1A; font-family: 'Georgia', serif; line-height: 1.2;">{value}</div>
        {f'<div style="font-size: 0.75em; color: #6B7280; margin-top: 1px; font-family: sans-serif;">{subtext}</div>' if subtext else ''}
    </div>
    """, unsafe_allow_html=True)

# Helper function to render FT/WSJ style academic table
def render_html_table(df):
    html = '<table style="width: 100%; border-collapse: collapse; font-family: sans-serif; font-size: 0.9em; border-bottom: 2px solid #0B2545; border-top: 2px solid #0B2545; margin-bottom: 15px;">'
    html += '<tr style="border-bottom: 1.5px solid #0B2545; background-color: #F4F5F7; color: #0B2545; font-weight: bold;">'
    for col in df.columns:
        align = 'right' if col in ['Beta Coef', 't-statistic', 'p-value', 'R²', 'SUE Coef', 'SUE t-stat', 'nobs'] else 'left'
        html += f'<th style="padding: 10px; text-align: {align};">{col}</th>'
    html += '</tr>'
    for idx, row in enumerate(df.itertuples(index=False)):
        bg = '#FFFFFF' if idx % 2 == 0 else '#F4F5F7'
        html += f'<tr style="background-color: {bg}; border-bottom: 1px solid #E5E7EB; color: #1A1A1A;">'
        for val, col in zip(row, df.columns):
            align = 'right' if col in ['Beta Coef', 't-statistic', 'p-value', 'R²', 'SUE Coef', 'SUE t-stat', 'nobs'] else 'left'
            if isinstance(val, float):
                if col == 'R²':
                    val_str = f"{val:.6f}"
                elif col == 'p-value':
                    val_str = f"{val:.4f}"
                else:
                    val_str = f"{val:.4f}"
            else:
                val_str = str(val)
            html += f'<td style="padding: 8px 10px; text-align: {align};">{val_str}</td>'
        html += '</tr>'
    html += '</table>'
    return html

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
    # Masthead Header (Academic Style)
    st.markdown("""
    <div style="border-top: 2px solid #0B2545; border-bottom: 1px solid #6B7280; padding: 15px 0; margin-bottom: 25px; text-align: center;">
        <div style="font-family: 'Georgia', serif; font-size: 2.2em; font-weight: bold; color: #0B2545; letter-spacing: 2px; text-transform: uppercase;">EARNINGS SENTIMENT GAP ENGINE</div>
        <div style="font-family: 'Georgia', serif; font-size: 0.95em; color: #6B7280; margin-top: 5px; font-style: italic;">Institutional Equity Research Note | 188 Earnings Calls, 2016-2020</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown(
        "**Core Finding:** Across 188 corporate earnings calls, the sentiment divergence between "
        "prepared management presentations and analyst Q&A sessions predicts subsequent stock returns. "
        "We identify a statistically significant **negative relationship** ($p = 0.031$ in the outlier-excluded sample) "
        "between the Sentiment Gap and 3-day post-announcement abnormal returns, supporting the *spin correction* hypothesis."
    )
    
    st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
    
    # Four flat metric tiles
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_tile(
            label="Total Sample Size", 
            value=f"{results['sample_size']} Calls", 
            subtext=f"Excluded {results['dropped_null_sue']} null SUE",
            border_color="#0B2545"
        )
    with col2:
        mean_gap = df["Sentiment_Gap"].mean()
        metric_tile(
            label="Mean Sentiment Gap", 
            value=f"{mean_gap:.4f}", 
            subtext="QA NSS - Presentation NSS",
            border_color="#0B2545"
        )
    with col3:
        mean_car = df["CAR"].mean()
        metric_tile(
            label="Mean 3-Day CAR", 
            value=f"{mean_car*100:.2f}%", 
            subtext="Market-Adjusted vs SPY",
            border_color="#0B2545"
        )
    with col4:
        sg_res = next(x for x in results["outlier_excluded"] if x["predictor"] == "Sentiment_Gap")
        metric_tile(
            label="Best Predictor R²", 
            value=f"{sg_res['r_squared']:.4f}", 
            subtext="Sentiment_Gap (Outlier-Excluded)",
            border_color="#8A1F2D"
        )

    st.markdown("<div style='margin: 25px 0; border-top: 1px solid #D1D5DB;'></div>", unsafe_allow_html=True)
    
    # Histogram of Sentiment Gap
    fig_hist = px.histogram(
        df, 
        x="Sentiment_Gap", 
        nbins=25, 
        title="Distribution of Sentiment Gap (Q&A NSS - Presentation NSS)"
    )
    fig_hist.update_traces(marker_color='#0B2545')
    fig_hist.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#1A1A1A", family="sans-serif"),
        title_font=dict(size=16, family="Georgia, serif", color="#0B2545"),
        xaxis=dict(gridcolor="#E5E7EB", title="Sentiment Gap (QA NSS - Presentation NSS)", title_font=dict(family="Georgia, serif")),
        yaxis=dict(gridcolor="#E5E7EB", title="Frequency", title_font=dict(family="Georgia, serif")),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    fig_hist.add_vline(x=mean_gap, line_dash="dash", line_color="#8A1F2D")
    fig_hist.add_annotation(
        x=mean_gap, 
        y=15, 
        text=f"Mean Gap: {mean_gap:.4f}", 
        showarrow=True, 
        arrowhead=1, 
        arrowcolor="#8A1F2D",
        font=dict(color="#8A1F2D", family="Georgia, serif")
    )
    st.plotly_chart(fig_hist, use_container_width=True, config={'displayModeBar': False})
    st.markdown(
        "<div style='font-size: 0.85em; color: #6B7280; font-style: italic; margin-top: -5px;'>"
        "Note: The negative mean indicates that Q&A sections are on average less optimistic than prepared management monologues."
        "</div>", 
        unsafe_allow_html=True
    )

    st.markdown("<div style='margin: 25px 0; border-top: 1px solid #D1D5DB;'></div>", unsafe_allow_html=True)
    
    st.markdown("### How to Read This Dashboard")
    st.info(
        "This platform displays the quantitative results of our academic backtest. \n\n"
        "1. Open the **Company Explorer** tab to inspect metrics for individual firm transcripts, view Presentation vs Q&A scores, and trace fitted OLS regression lines.\n"
        "2. Open **Regression Results** to compare performance statistics (Betas, t-stats, R²) across specifications.\n"
        "3. Review pipeline structures and study limitations in the **Methodology & Limitations** tab."
    )

# ==========================================
# TAB 2: COMPANY EXPLORER
# ==========================================
with tab_explorer:
    st.subheader("Transcript Explorer")
    
    # Dropdown selector
    selected_name = st.selectbox("Select Earnings Call", df["display_name"].sort_values())
    call_row = df[df["display_name"] == selected_name].iloc[0]

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    
    # Selected Call Metrics
    col_explorer_1, col_explorer_2, col_explorer_3 = st.columns(3)
    with col_explorer_1:
        metric_tile(
            label="Presentation NSS", 
            value=f"{call_row['Presentation_NSS']:.4f}", 
            subtext=f"Total Sentences: {call_row['Presentation_sentence_count']}",
            border_color="#0B2545"
        )
    with col_explorer_2:
        metric_tile(
            label="Q&A NSS", 
            value=f"{call_row['QA_NSS']:.4f}", 
            subtext=f"Total Sentences: {call_row['QA_sentence_count']}",
            border_color="#6B7280"
        )
    with col_explorer_3:
        gap = call_row["Sentiment_Gap"]
        border_col = "#8A1F2D" if gap > 0 else "#0B2545"
        direction_text = "Lower Returns Predicted (Spin Corrected)" if gap > 0 else "Neutral/Positive Returns Predicted"
        metric_tile(
            label="Sentiment Gap", 
            value=f"{gap:.4f}", 
            subtext=direction_text,
            border_color=border_col
        )
        st.markdown(
            "<div style='font-size: 0.8em; color: #6B7280; margin-top: -5px; font-style: italic;'>"
            "A positive Sentiment Gap is highlighted in Crimson because it indicates Q&A optimism over prepared monologues, which is corrected downward by the market."
            "</div>", 
            unsafe_allow_html=True
        )

    st.markdown("<div style='margin: 20px 0; border-top: 1px solid #D1D5DB;'></div>", unsafe_allow_html=True)

    # Charts
    col_charts_1, col_charts_2 = st.columns([2, 3])
    
    with col_charts_1:
        # Bar Chart
        fig_bar = go.Figure(data=[
            go.Bar(name='Presentation NSS', x=['Presentation'], y=[call_row['Presentation_NSS']], marker_color='#0B2545'),
            go.Bar(name='Q&A NSS', x=['Q&A'], y=[call_row['QA_NSS']], marker_color='#6B7280')
        ])
        fig_bar.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(color="#1A1A1A", family="sans-serif"),
            title=f"Net Sentiment Score for {call_row.ticker}",
            title_font=dict(size=14, family="Georgia, serif", color="#0B2545"),
            xaxis=dict(title="Call Section"),
            yaxis=dict(title="NSS Score", range=[-1.0, 1.0], gridcolor="#E5E7EB"),
            margin=dict(l=40, r=40, t=60, b=40)
        )
        st.plotly_chart(fig_bar, use_container_width=True, config={'displayModeBar': False})
        st.markdown(
            "<div style='font-size: 0.85em; color: #6B7280; font-style: italic; margin-top: -5px;'>"
            "Side-by-side comparison of net sentiment scores across call sections."
            "</div>", 
            unsafe_allow_html=True
        )

    with col_charts_2:
        # Scatter Plot with Regression Line
        sample_opt = st.radio("OLS Specification Line", ["Outlier-Excluded Sample", "Winsorized Sample"])
        
        spec_key = "outlier_excluded" if sample_opt == "Outlier-Excluded Sample" else "winsorized"
        sg_coeff = next(x for x in results[spec_key] if x["predictor"] == "Sentiment_Gap")
        
        beta = sg_coeff["beta"]
        intercept = sg_coeff["intercept"]
        beta_sue = sg_coeff["beta_sue"]
        mean_sue = df["SUE_winsorized"].mean()
        
        x_min = df["Sentiment_Gap"].min()
        x_max = df["Sentiment_Gap"].max()
        x_line = np.linspace(x_min, x_max, 100)
        y_line = intercept + beta * x_line + beta_sue * mean_sue
        
        scatter_df = df.copy()
        if spec_key == "outlier_excluded":
            q01 = df["CAR"].quantile(0.01)
            q99 = df["CAR"].quantile(0.99)
            scatter_df = scatter_df[(scatter_df["CAR"] > q01) & (scatter_df["CAR"] < q99)]
            y_col = "CAR"
        else:
            y_col = "CAR_winsorized"

        fig_scatter = go.Figure()
        
        # Background scatter points (muted grey)
        fig_scatter.add_trace(go.Scatter(
            x=scatter_df["Sentiment_Gap"],
            y=scatter_df[y_col],
            mode='markers',
            name='Other Calls',
            marker=dict(color='#D1D5DB', size=5, line=dict(color='#9CA3AF', width=0.5)),
            text=scatter_df["display_name"]
        ))
        
        # Highlight selected call
        highlight_df = scatter_df[scatter_df["display_name"] == selected_name]
        if not highlight_df.empty:
            fig_scatter.add_trace(go.Scatter(
                x=highlight_df["Sentiment_Gap"],
                y=highlight_df[y_col],
                mode='markers',
                name='Selected Call',
                marker=dict(color='#8A1F2D', size=12, symbol='diamond', line=dict(color='#FFFFFF', width=1.5))
            ))
            
        # OLS Line
        fig_scatter.add_trace(go.Scatter(
            x=x_line,
            y=y_line,
            mode='lines',
            name='Fitted OLS Line',
            line=dict(color='#0B2545', width=1.5, dash='dash')
        ))
        
        fig_scatter.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(color="#1A1A1A", family="sans-serif"),
            title=f"Sentiment Gap vs CAR ({sample_opt})",
            title_font=dict(size=14, family="Georgia, serif", color="#0B2545"),
            xaxis=dict(gridcolor="#E5E7EB", title="Sentiment Gap (QA NSS - Presentation NSS)", title_font=dict(family="Georgia, serif")),
            yaxis=dict(gridcolor="#E5E7EB", title="Post-Earnings CAR", title_font=dict(family="Georgia, serif")),
            margin=dict(l=40, r=40, t=60, b=40)
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
        st.markdown(
            f"<div style='font-size: 0.85em; color: #6B7280; font-style: italic; margin-top: -5px;'>"
            f"Overlaid OLS line (slope: {beta:.4f}, p: {sg_coeff['p_value']:.4f}) evaluated at sample mean SUE."
            f"</div>", 
            unsafe_allow_html=True
        )

# ==========================================
# TAB 3: REGRESSION RESULTS
# ==========================================
with tab_results:
    st.subheader("Ordinary Least Squares (OLS) Regressions Summary")
    st.markdown("These tables evaluate predictability across three distinct models, controlling for SUE.")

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
    st.markdown(
        render_html_table(df_win_tab[["Predictor", "Beta Coef", "t-statistic", "p-value", "R²", "SUE Coef", "SUE t-stat"]]),
        unsafe_allow_html=True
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
    st.markdown(
        render_html_table(df_out_tab[["Predictor", "Beta Coef", "t-statistic", "p-value", "R²", "SUE Coef", "SUE t-stat"]]),
        unsafe_allow_html=True
    )

    st.markdown("### Explanatory Rationale")
    st.info(
        "A 'winning predictor' is the sentiment metric that explains the highest proportion of the "
        "variance in abnormal returns (highest R²) and exhibits the most robust relationship (highest "
        "|t-statistic|). The fact that Sentiment_Gap consistently outperforms the other metrics in both "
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
        
    st.markdown("<div style='margin: 25px 0; border-top: 1px solid #D1D5DB;'></div>", unsafe_allow_html=True)
    
    st.subheader("Key Limitations")
    st.markdown(
        "As with any empirical quant research study, the findings are subject to several limitations:"
    )
    
    st.markdown(
        "- **Survivorship Bias**: The sample only contains large, surviving tech stocks.\n"
        "- **Single Regime**: Restricted to 2016-2020.\n"
        "- **Single Benchmark**: Market adjustments are relative to SPY and do not account for sector-specific betas.\n"
        "- **Small Sample**: N = 188 is small for robust statistical generalizability.\n"
        "- **Signal Discovery Framing**: This is an exploratory study and does not evaluate transaction costs or liquidity.\n"
        "- **Marginal Significance**: While significant at the 5% level in the outlier-excluded specification (p = 0.031), the p-value increases to 0.081 (significant only at the 10% level) when winsorizing."
    )
