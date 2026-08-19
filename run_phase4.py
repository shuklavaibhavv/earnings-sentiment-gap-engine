import os
import sys
import logging
import pandas as pd
import numpy as np
from src.event_study.car_calculator import calculate_car_for_all_transcripts
from src.event_study.regression import run_regression_backtest

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def main():
    print("\n" + "="*80)
    print("EARNINGS SENTIMENT GAP ENGINE — PHASE 4 EVENT STUDY & REGRESSION BACKTEST")
    print("="*80 + "\n")

    # Step 1: Calculate CAR for all transcripts
    logger.info("STEP 1: Calculating Cumulative Abnormal Returns (CAR)...")
    df_car = calculate_car_for_all_transcripts()
    
    # Step 2: Run regressions
    logger.info("STEP 2: Running regressions on winsorized and outlier-excluded samples...")
    results = run_regression_backtest(df_car)

    df_win = results["winsorized"]
    df_out = results["outlier_excluded"]

    # Step 3: Print tables
    print("\n" + "="*85)
    print("REGRESSION COMPARISON: WINSORIZED SAMPLE")
    print("="*85)
    print(df_win[["predictor", "beta", "t_stat", "p_value", "r_squared", "beta_sue", "t_stat_sue", "nobs"]].to_string(index=False))
    print("="*85 + "\n")

    print("="*85)
    print("REGRESSION COMPARISON: OUTLIER-EXCLUDED SAMPLE")
    print("="*85)
    print(df_out[["predictor", "beta", "t_stat", "p_value", "r_squared", "beta_sue", "t_stat_sue", "nobs"]].to_string(index=False))
    print("="*85 + "\n")

    # Determine Winners
    # Highest R^2 and Highest |t-stat| for Winsorized
    win_highest_r2_row = df_win.sort_values("r_squared", ascending=False).iloc[0]
    win_highest_t_row = df_win.assign(abs_t=df_win["t_stat"].abs()).sort_values("abs_t", ascending=False).iloc[0]

    win_winner_r2 = win_highest_r2_row["predictor"]
    win_winner_t = win_highest_t_row["predictor"]

    # Highest R^2 and Highest |t-stat| for Outlier-Excluded
    out_highest_r2_row = df_out.sort_values("r_squared", ascending=False).iloc[0]
    out_highest_t_row = df_out.assign(abs_t=df_out["t_stat"].abs()).sort_values("abs_t", ascending=False).iloc[0]

    out_winner_r2 = out_highest_r2_row["predictor"]
    out_winner_t = out_highest_t_row["predictor"]

    print("="*85)
    print("PHASE 4 FINAL SUMMARY & ROBUSTNESS REPORT")
    print("="*85)
    print(f"1. EVENT WINDOW METHODOLOGY CONFIRMATION:")
    print("   - The [-1, +2] event window is implemented using TRADING-DAY INDEX POSITIONS")
    print("     in the price series (event_idx - 1 to event_idx + 2), NOT calendar days.")
    print("     This avoids holiday/weekend misalignment.")
    
    print(f"\n2. DATASET SUMMARY:")
    print(f"   - Total valid regression sample (Winsorized Sample Size): {results['sample_size']} calls")
    print(f"   - Outlier-Excluded Sample Size: {results['outlier_sample_size']} calls")
    print(f"   - Dropped due to missing/null SUE: {results['dropped_null_sue']} calls")

    print(f"\n3. BEST PERFORMING PREDICTORS (HIGHEST EXPLANATORY POWER):")
    print(f"   - Winsorized Sample:")
    print(f"     * Highest R²     : {win_winner_r2} (R² = {win_highest_r2_row['r_squared']:.6f}, t-stat = {win_highest_r2_row['t_stat']:.4f})")
    print(f"     * Highest |t-stat|: {win_winner_t} (t-stat = {win_highest_t_row['t_stat']:.4f})")
    
    print(f"   - Outlier-Excluded Sample:")
    print(f"     * Highest R²     : {out_winner_r2} (R² = {out_highest_r2_row['r_squared']:.6f}, t-stat = {out_highest_r2_row['t_stat']:.4f})")
    print(f"     * Highest |t-stat|: {out_winner_t} (t-stat = {out_highest_t_row['t_stat']:.4f})")

    # Winner consistency check
    winner_differs = (win_winner_r2 != out_winner_r2) or (win_winner_t != out_winner_t)
    
    if winner_differs:
        print("\n⚠️ WARNING: THE WINNING PREDICTOR DIFFERS BETWEEN SPECIFICATIONS!")
        print(f"   - Winsorized Sample Winner (R²)        : {win_winner_r2}")
        print(f"   - Outlier-Excluded Sample Winner (R²)  : {out_winner_r2}")
        print("   This indicates that the choice of outlier handling has a material impact on model performance.")
    else:
        print("\n✅ ROBUSTNESS CONFIRMED: THE WINNING PREDICTOR IS CONSISTENT ACROSS SAMPLES.")
        print(f"   - Winning Predictor: {win_winner_r2}")
        print("   Both winsorized and outlier-excluded samples identify the same predictor as the most explanatory.")

    print("\n" + "="*85)
    print("PHASE 4 COMPLETE. STOPPING FOR USER REVIEW BEFORE PHASE 5.")
    print("="*85 + "\n")

if __name__ == "__main__":
    main()
