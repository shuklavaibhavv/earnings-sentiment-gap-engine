# Earnings Sentiment Gap Engine

The **Earnings Sentiment Gap Engine** is a quantitative research project that evaluates whether the divergence in sentiment between prepared presentation remarks and live Q&A sessions during corporate earnings calls holds predictive value for subsequent stock returns.

---

### Core Finding
Across 188 earnings calls (2016–2020), the sentiment divergence between prepared remarks and analyst Q&A (defined as **Sentiment Gap = QA NSS - Presentation NSS**) predicts post-earnings 3-day cumulative abnormal returns (CAR) with a **statistically significant negative relationship** ($\beta = -0.068$, $t = -2.16$, $p = 0.031$ in the outlier-excluded sample), showing that unscripted optimism in the Q&A section relative to the prepared remarks is corrected downward by the market (the "spin correction" effect).

---

## 1. Project Directory Structure

```text
.
├── README.md                           # Project documentation & deployment guide
├── requirements.txt                    # Pinned package requirements
├── run_phase3.py                       # Phase 3 Orchestrator
├── run_phase4.py                       # Phase 4 Orchestrator
├── data/
│   ├── raw/
│   │   ├── transcripts/                # Paragraph-level JSON transcripts (Phase 1)
│   │   └── prices/                     # Ticker and SPY price CSVs (Phase 1)
│   ├── processed/                      # Tokenized and split parquets (Phase 2 & 3)
│   └── final/                          # Merged regression and sentiment datasets
├── src/
│   ├── ingestion/                      # Transcript and price ingestion
│   ├── preprocessing/                  # Section splitting and sentence tokenization
│   ├── sentiment/                      # FinBERT inference and NSS calculation
│   ├── event_study/                    # CAR calculations and OLS regressions
│   └── utils/                          # Helper functions
├── dashboard/
│   └── app.py                          # Streamlit interactive research dashboard
├── research/
│   └── research_note.md                # 2-page empirical academic research note
└── tests/                              # Pytest test suite (14 test cases)
```

---

## 2. Environment Setup

To set up the environment and dependencies:

1. **Create a virtual environment**:
   ```bash
   python3 -m venv .venv
   ```

2. **Activate the virtual environment**:
   - On macOS/Linux:
     ```bash
     source .venv/bin/activate
     ```
   - On Windows:
     ```bash
     .venv\Scripts\activate
     ```

3. **Install the dependencies**:
   ```bash
   pip install --break-system-packages -r requirements.txt
   ```

---

## 3. Running the Pipeline End-to-End

To execute the entire quantitative pipeline in one command, run:

```bash
.venv/bin/python pipeline_runner.py
```

### Command Flags:
* **`--skip-existing [True/False]`** (default: `True`): Checks whether each phase's output already exists on disk and skips running it if so (since Phase 3 alone takes ~35 minutes).
* **`--force`**: Forces the pipeline to run all phases from scratch, overwriting existing files.
  ```bash
  .venv/bin/python pipeline_runner.py --force
  ```

<details>
<summary><b>Click to expand: Phase-by-Phase Execution (Debugging / Isolated Testing)</b></summary>

You can run individual phases manually from the project root using these commands:

1. **Phase 1: Ingestion & Verification**
   Loads and validates raw earnings transcripts and price CSVs:
   ```bash
   .venv/bin/python src/ingestion/load_transcripts.py
   .venv/bin/python src/ingestion/load_prices.py
   ```

2. **Phase 2: Preprocessing & Section Splitting**
   Splits transcripts into Presentation and Q&A sections, and performs sentence tokenization:
   ```bash
   .venv/bin/python src/preprocessing/section_splitter.py
   ```

3. **Phase 3: FinBERT Inference & Sentiment Engine**
   Runs FinBERT on every sentence, calculates Net Sentiment Scores, and merges with earnings surprise:
   ```bash
   .venv/bin/python run_phase3.py
   ```

4. **Phase 4: Quantitative Event Study & Regression Backtest**
   Calculates event-window CAR and executes robust SUE-controlled regressions:
   ```bash
   .venv/bin/python run_phase4.py
   ```

5. **Run Unit Tests**:
   Verifies pipeline correctness across all files:
   ```bash
   PYTHONPATH=. .venv/bin/pytest tests/
   ```
</details>

---

## 4. Running the Dashboard Locally

To launch the Bloomberg-terminal-style research dashboard locally:

```bash
.venv/bin/streamlit run dashboard/app.py
```
This will start the local server and automatically open a tab in your default web browser (typically at `http://localhost:8501`).

---

## 5. Deployment Checklist: Streamlit Community Cloud

Follow this checklist to deploy the interactive dashboard to the web for free hosting on Streamlit Community Cloud:

1. **Prepare the Repository**:
   - Make sure your local project is a Git repository:
     ```bash
     git init
     git add .
     git commit -m "Initial commit of Earnings Sentiment Gap Engine"
     ```
   - Push your code to a GitHub repository (either public or private).

2. **Access Streamlit Cloud**:
   - Go to [share.streamlit.io](https://share.streamlit.io) and log in using your GitHub account credentials.

3. **Deploy the App**:
   - Click the **New app** button.
   - Select your repository, branch (e.g. `main` or `master`), and set the main file path to:
     `dashboard/app.py`
   - Ensure `requirements.txt` is present at the repository root. Streamlit Cloud will automatically detect this file and install the necessary dependencies (including `plotly`, `statsmodels`, `pandas`, etc.) during container initialization.

4. **Accessing Your Live App**:
   - Streamlit will compile and spin up the dashboard, after which you will be redirected to your custom app URL.
   - **Note on Free Tier**: Streamlit Cloud applications will automatically "sleep" after a period of user inactivity. If this happens, visiting the URL will trigger a "wake up" request, and the container will redeploy in a few seconds (this is a standard characteristic of the free hosting tier, not a bug).
