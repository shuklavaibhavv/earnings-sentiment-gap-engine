import os
import logging
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy.stats.mstats import winsorize
from src.config import (
    MASTER_DATASET_PARQUET,
    FINAL_DIR,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

REGRESSION_DATASET_PARQUET = os.path.join(FINAL_DIR, "regression_dataset.parquet")

def run_regression_backtest(df_car: pd.DataFrame) -> dict:
    """
    Merges master dataset with CAR, winsorizes variables, and runs SUE-controlled regressions
    under both Winsorized and Outlier-Excluded specifications.
    """
    # 1. Load Master Dataset and Merge
    if not os.path.exists(MASTER_DATASET_PARQUET):
        raise FileNotFoundError(f"Master dataset missing: {MASTER_DATASET_PARQUET}. Run Phase 3 first.")
        
    df_master = pd.read_parquet(MASTER_DATASET_PARQUET)
    
    # Merge on ticker and date
    df_merged = pd.merge(df_master, df_car, on=["ticker", "date"], how="left")
    
    # Filter out records where CAR could not be calculated (missing returns/prices)
    missing_car = df_merged["CAR"].isna()
    if missing_car.any():
        logger.warning(f"Excluding {missing_car.sum()} rows due to missing price/return data.")
        
    df_regression = df_merged[~missing_car].copy()

    # 2. Winsorization
    # Winsorize CAR at 1st/99th percentile
    # Note: winsorize returns a MaskedArray, convert it to a standard float array
    df_regression["CAR_winsorized"] = np.asarray(winsorize(df_regression["CAR"], limits=[0.01, 0.01]))

    # Winsorize SUE at 1st/99th percentile for non-null values, preserving nulls
    null_sue_mask = df_regression["SUE"].isna()
    df_regression["SUE_winsorized"] = np.nan
    if not null_sue_mask.all():
        sue_non_null = df_regression.loc[~null_sue_mask, "SUE"]
        df_regression.loc[~null_sue_mask, "SUE_winsorized"] = np.asarray(winsorize(sue_non_null, limits=[0.01, 0.01]))

    # Save the regression dataset with winsorized columns
    df_regression.to_parquet(REGRESSION_DATASET_PARQUET, index=False)
    logger.info(f"Saved regression dataset to {REGRESSION_DATASET_PARQUET} ({len(df_regression)} rows).")

    # Drop null SUE values for the regression sample
    dropped_null_sue = null_sue_mask.sum()
    logger.info(f"Dropping {dropped_null_sue} rows due to null SUE values in regression sample.")
    df_reg_sample = df_regression[~null_sue_mask].copy()

    if len(df_reg_sample) < 5:
        raise ValueError(f"Insufficient data for regression. Only {len(df_reg_sample)} valid rows.")

    # Helper function to run robust OLS
    def run_ols(df, dep_var, predictor, control="SUE_winsorized"):
        X = df[[predictor, control]].copy()
        X = sm.add_constant(X)
        y = df[dep_var]
        
        model = sm.OLS(y, X)
        try:
            results = model.fit(cov_type='HC3')
            # Extract metrics
            beta_pred = results.params[predictor]
            t_pred = results.tvalues[predictor]
            p_pred = results.pvalues[predictor]
            
            beta_sue = results.params[control]
            t_sue = results.tvalues[control]
            
            r2 = results.rsquared
            intercept = results.params["const"]
            
            return {
                "predictor": predictor,
                "intercept": intercept,
                "beta": beta_pred,
                "t_stat": t_pred,
                "p_value": p_pred,
                "r_squared": r2,
                "beta_sue": beta_sue,
                "t_stat_sue": t_sue,
                "nobs": int(results.nobs)
            }
        except Exception as e:
            logger.error(f"Regression failed for {predictor}: {e}")
            return {
                "predictor": predictor,
                "intercept": np.nan,
                "beta": np.nan,
                "t_stat": np.nan,
                "p_value": np.nan,
                "r_squared": -1.0,
                "beta_sue": np.nan,
                "t_stat_sue": np.nan,
                "nobs": 0
            }

    # Run regressions for Winsorized Sample
    predictors = ["Overall_NSS", "QA_NSS", "Sentiment_Gap"]
    winsorized_results = []
    for pred in predictors:
        res = run_ols(df_reg_sample, "CAR_winsorized", pred, "SUE_winsorized")
        winsorized_results.append(res)
        
    df_winsorized_comparison = pd.DataFrame(winsorized_results).sort_values("r_squared", ascending=False)

    # Outlier-Excluded Sample definition: drop bottom 1% and top 1% of raw CAR
    car_q01 = df_reg_sample["CAR"].quantile(0.01)
    car_q99 = df_reg_sample["CAR"].quantile(0.99)
    df_outlier_sample = df_reg_sample[(df_reg_sample["CAR"] > car_q01) & (df_reg_sample["CAR"] < car_q99)].copy()
    
    outlier_excluded_results = []
    for pred in predictors:
        # Use raw CAR as dependent variable
        res = run_ols(df_outlier_sample, "CAR", pred, "SUE_winsorized")
        outlier_excluded_results.append(res)
        
    df_outlier_comparison = pd.DataFrame(outlier_excluded_results).sort_values("r_squared", ascending=False)

    return {
        "winsorized": df_winsorized_comparison,
        "outlier_excluded": df_outlier_comparison,
        "sample_size": len(df_reg_sample),
        "outlier_sample_size": len(df_outlier_sample),
        "dropped_null_sue": dropped_null_sue
    }

if __name__ == "__main__":
    from src.event_study.car_calculator import calculate_car_for_all_transcripts
    df_car = calculate_car_for_all_transcripts()
    results = run_regression_backtest(df_car)
    print("Winsorized:")
    print(results["winsorized"])
