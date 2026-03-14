"""
Behavior Regime Training — Final Production Model (v10)

This script trains the official market regime classification model.
It utilizes LightGBM, a ±7 day smoothed target label (for robustness), 
and a set of base + enhanced volatility, return, and duration features.

Target Labels:
- Trending (1)
- Mean-Reverting (2)
- Noisy (0)

ML Framework

LightGBM — the core gradient boosting classifier
Optuna — Bayesian hyperparameter tuning (TPE sampler)
scikit-learn — RFECV feature selection, calibration, cross-validation, metrics

Model Techniques

Walk-forward validation (rolling train/test windows, not random splits)
TimeSeriesSplit with a 27-day gap to prevent leakage
RFECV — recursive feature elimination with cross-validation
CalibratedClassifierCV (isotonic regression) — probability calibration on top of the base model
±7 day label smoothing — majority vote in a sliding window to reduce label noise

Feature Engineering

Rolling t-stat trend detection (60 & 120 day)
Hurst exponent approximation (mean reversion vs trending signal)
Autocorrelation, sign-flip rate, drawdown velocity
Z-score normalization across 252-day rolling windows
Momentum quality ratios, volatility acceleration, VIX percentile gaps
Cross-features 

Target Labels (3-class)

Trending, Mean-Reverting, Noisy — derived from forward returns + path efficiency percentiles


 or toh kuch nhi h 
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
import os
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, precision_recall_curve, average_precision_score,
    accuracy_score
)
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.feature_selection import RFECV
from sklearn.calibration import CalibratedClassifierCV
import optuna
import warnings

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore')

os.makedirs('models', exist_ok=True)
os.makedirs('output', exist_ok=True)
os.makedirs('csvs', exist_ok=True)

EXCLUDE_COLS = [
    'Date', 'target_label', 'split', 'predicted_regime',
    'fwd_ret_20', 'path_efficiency_20', 'fwd_ret_5', 'fwd_ret_10',
    'path_efficiency_10', 'fwd_ret_15', 'path_efficiency_15',
    'Open', 'High', 'Low', 'Close', 'Volume'
]

def load_and_engineer_features():
    print("Loading base data & features...")
    df = pd.read_csv('csvs/market_data_historical.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)

    fast = pd.read_csv('csvs/fast_features_matrix.csv')
    fast['Date'] = pd.to_datetime(fast['Date'])
    slow = pd.read_csv('csvs/slow_features_matrix.csv')
    slow['Date'] = pd.to_datetime(slow['Date'])

    overlap = ['Open', 'High', 'Low', 'Close', 'Volume', 'VIX_Close', 'log_ret']
    fast_c = fast.drop(columns=[c for c in overlap if c in fast.columns])
    slow_c = slow.drop(columns=[c for c in overlap if c in slow.columns])

    df = pd.merge(df, fast_c, on='Date', how='left')
    df = pd.merge(df, slow_c, on='Date', how='left')

    print("Calculating advanced cross-features...")
    df['log_ret'] = np.log(df['Close'] / df['Close'].shift(1))

    def rolling_tstat(series, window):
        tstats = np.full(len(series), np.nan)
        y = series.values
        for i in range(window, len(y)):
            yw = y[(i-window):i]
            if not np.isnan(yw).any():
                x = np.arange(window)
                r = np.corrcoef(x, yw)[0, 1]
                t = r * np.sqrt((window-2) / (1-r**2)) if r**2 < 1 else 999.0 * np.sign(r)
                tstats[i] = t
        return tstats

    df['trend_slope_tstat_60'] = rolling_tstat(np.log(df['Close']), 60)
    df['trend_slope_tstat_120'] = rolling_tstat(np.log(df['Close']), 120)

    try:
        df['autocorr_ret_20'] = df['log_ret'].rolling(20).apply(lambda x: pd.Series(x).autocorr(lag=1))
    except:
        df['autocorr_ret_20'] = 0

    is_flip = np.sign(df['log_ret']) != np.sign(df['log_ret'].shift(1))
    df['sign_flip_rate_20'] = is_flip.astype(int).rolling(20).mean()
    df['rv_ratio_20_60'] = df['rv_20'] / df['rv_60']

    df['rv_20_x_vix'] = df['rv_20'] * df['vix_level']
    df['rv_20_minus_vix'] = df['rv_20'] - df['vix_level']
    df['ret_5_x_flip_rate'] = df['ret_5'] * df['sign_flip_rate_20']
    df['ret_20_div_rv_20'] = df['ret_20'] / df['rv_20'].replace(0, np.nan)
    df['ret_5_div_rv_20'] = df['ret_5'] / df['rv_20'].replace(0, np.nan)
    df['trend_tstat_ratio'] = df['trend_slope_tstat_60'] / df['trend_slope_tstat_120'].replace(0, np.nan)
    df['kurtosis_diff_60_126'] = df['kurtosis_60'] - df['kurtosis_126']
    df['skew_diff_60_126'] = df['skewness_60'] - df['skewness_126']
    df['downside_vol_ratio_20_60'] = df['downside_vol_20'] / df['downside_vol_60'].replace(0, np.nan)
    df['vix_pctile_gap'] = df['vix_percentile_60'] - df['vix_percentile_252']
    df['rv_change_20'] = df['rv_20'].pct_change(20)
    df['ret_accel'] = df['ret_5'] - df['ret_20']
    df['trend_vol_adj'] = df['trend_slope_tstat_60'] / (df['rv_20'].replace(0, np.nan) * 100)
    df['drawdown_velocity'] = df['max_drawdown_252'] - df['max_drawdown_126']
    df['mr_signal'] = df['autocorr_ret_20'] * df['sign_flip_rate_20']
    df['abs_ret_20'] = df['ret_20'].abs()

    for feat in ['rv_20', 'ret_20', 'vix_level', 'sign_flip_rate_20', 'trend_slope_tstat_60']:
        rm = df[feat].rolling(252, min_periods=60).mean()
        rs = df[feat].rolling(252, min_periods=60).std()
        df[f'{feat}_zscore'] = (df[feat] - rm) / rs.replace(0, np.nan)

    vol_mean = df['rv_20'].rolling(252, min_periods=60).mean()
    vol_std = df['rv_20'].rolling(252, min_periods=60).std()
    df['vol_regime_zscore'] = (df['rv_20'] - vol_mean) / vol_std.replace(0, np.nan)

    df['momentum_quality_20'] = df['ret_20'] / df['rv_20'].replace(0, np.nan)
    df['momentum_quality_60'] = df['ret_60'] / df['rv_60'].replace(0, np.nan)

    def approx_hurst(series, window=100):
        result = np.full(len(series), np.nan)
        vals = series.values
        for i in range(window, len(vals)):
            w = vals[i-window:i]
            if np.isnan(w).any(): continue
            mw = np.mean(w)
            cumdev = np.cumsum(w - mw)
            R = np.max(cumdev) - np.min(cumdev)
            S = np.std(w, ddof=1)
            if S > 0 and R > 0:
                result[i] = np.log(R / S) / np.log(window)
        return result
    df['hurst_200'] = approx_hurst(df['log_ret'], 200)

    rolling_max = df['Close'].rolling(252).max()
    df['drawdown_depth'] = (df['Close'] - rolling_max) / rolling_max
    df['drawdown_speed_5'] = df['drawdown_depth'].diff(5)

    rolling_min_20 = df['Close'].rolling(20).min()
    df['recovery_ratio_20'] = (df['Close'] - rolling_min_20) / rolling_min_20.replace(0, np.nan)
    df['vol_accel'] = df['rv_20'].diff(10)
  

    df['fwd_ret_20'] = (df['Close'].shift(-20) / df['Close']) - 1
    highs = df['Close'].rolling(20).max().shift(-20)
    lows = df['Close'].rolling(20).min().shift(-20)
    rng = (highs - lows) / df['Close']
    df['path_efficiency_20'] = df['fwd_ret_20'].abs() / rng.replace(0, np.nan)

    df = df.dropna().reset_index(drop=True)

    print("Generating ±7 day smoothed target labels (percentiles: 75/50/25)...")
    df['target_label'] = generate_labels(df, ret_pct=75, trend_eff_pct=50, mr_eff_pct=25, smoothing_window=7)

    df.to_csv('csvs/behavior_features.csv', index=False)
    
    return df

def generate_labels(df, ret_pct=75, trend_eff_pct=50, mr_eff_pct=25, smoothing_window=7):
    """Generate labels with configurable percentiles and ±7 day smoothing."""
    ret_thresh = np.percentile(df['fwd_ret_20'].abs(), ret_pct)
    eff_trend = np.percentile(df['path_efficiency_20'], trend_eff_pct)
    eff_mr = np.percentile(df['path_efficiency_20'], mr_eff_pct)

    def label(row):
        if abs(row['fwd_ret_20']) > ret_thresh and row['path_efficiency_20'] > eff_trend:
            return 'Trending'
        elif row['path_efficiency_20'] < eff_mr:
            return 'Mean-Reverting'
        else:
            return 'Noisy'
    
    raw_labels = df.apply(label, axis=1).values
    
    if smoothing_window > 0:
        smoothed = raw_labels.copy()
        w = smoothing_window
        for i in range(w, len(raw_labels) - w):
            window = raw_labels[i-w:i+w+1]
            vals, counts = np.unique(window, return_counts=True)
            smoothed[i] = vals[counts.argmax()]
        return smoothed
    return raw_labels


def undersample_noisy(X, y, ratio=2.0, random_state=42):
    """
    Undersample class 0 (Noisy) so its count is at most
    ratio * size_of_largest_minority_class.
    Keeps temporal order within each class (no shuffle within class).
    ratio=2.5 means Noisy can be at most 2x the size of Trending or MR.
    """
    rng = np.random.default_rng(random_state)
    idx = np.arange(len(y))
    noisy_idx     = idx[y == 0]
    trending_idx  = idx[y == 1]
    mr_idx        = idx[y == 2]

    minority_size = max(len(trending_idx), len(mr_idx))
    target_noisy  = min(len(noisy_idx), int(minority_size * ratio))

    # Sample without replacement, preserving approximate temporal spread
    chosen_noisy = np.sort(rng.choice(noisy_idx, size=target_noisy, replace=False))
    keep = np.sort(np.concatenate([chosen_noisy, trending_idx, mr_idx]))

    if hasattr(X, 'iloc'):
        return X.iloc[keep], y.iloc[keep]
    return X[keep], y[keep]

def main():
    print("="*60)
    print("BEHAVIOR REGIME MODEL PIPELINE (v8 / Iter 8 Optimal)")
    print("="*60)
    start_time = time.time()

    df = load_and_engineer_features()
    
    features = [c for c in df.columns if c not in EXCLUDE_COLS and df[c].dtype in ['float64', 'int64']]
    X = df[features]
    
    label_map = {'Noisy': 0, 'Trending': 1, 'Mean-Reverting': 2}
    y = df['target_label'].map(label_map)

    print(f"\nLabel Distribution: \n{df['target_label'].value_counts()}")
    
    print("\n--- STEP 1: RFECV Feature Selection ---")
    est = lgb.LGBMClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, num_leaves=7, 
                             class_weight='balanced', random_state=42, verbose=-1, n_jobs=-1)

    rfecv = RFECV(estimator=est, step=1, cv=TimeSeriesSplit(n_splits=5, gap=27),
                  scoring='accuracy', min_features_to_select=10, n_jobs=-1)
    rfecv.fit(X, y)
    
    features = [f for f, s in zip(features, rfecv.support_) if s]
    X = df[features]
    print(f"  Keeping {len(features)} valid features out of {len(rfecv.support_)}.")

    print("\n--- STEP 2: Walk-Forward Tuning & Evaluation ---")
    total_days = len(X)
    train_window = int(252 * 5)
    step_size = int(252 * 0.5)

    all_true, all_pred, all_prob = [], [], []
    fold_results = []
    
    def make_lgbm_objective(Xtr, ytr):
        def obj(trial):
            p = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 2, 6),
                'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.15, log=True),
                'num_leaves': trial.suggest_int('num_leaves', 4, 63),
                'min_child_samples': trial.suggest_int('min_child_samples', 20, 100),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 5.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 5.0, log=True),
                'class_weight': 'balanced', 'random_state': 42, 'verbose': -1, 'n_jobs': -1
            }
            return cross_val_score(lgb.LGBMClassifier(**p), Xtr, ytr, 
                                   cv=TimeSeriesSplit(n_splits=3, gap=27), scoring='accuracy').mean()
        return obj

    cur = train_window
    fold = 1

    last_study = None
    
    while cur < total_days:
        Xtr, ytr = X.iloc[:cur], y.iloc[:cur]
        te = min(cur + step_size, total_days)
        Xte, yte = X.iloc[cur:te], y.iloc[cur:te]

        # Undersample Noisy before tuning and fitting
        Xtr_s, ytr_s = undersample_noisy(Xtr, ytr, ratio=2.0)

        obj = make_lgbm_objective(Xtr_s, ytr_s)
        study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(obj, n_trials=50, show_progress_bar=False)
        last_study = study

        bp = study.best_params
        bp.update({'class_weight': 'balanced', 'random_state': 42, 'verbose': -1, 'n_jobs': -1})
        model = lgb.LGBMClassifier(**bp)
        model.fit(Xtr_s, ytr_s)

        preds = model.predict(Xte)
        probs = model.predict_proba(Xte)
        
        all_true.extend(yte.values)
        all_pred.extend(preds)
        all_prob.extend(probs)

        acc = accuracy_score(yte, preds)
        print(f"  Fold {fold:2d}: Tr: {len(Xtr):4d}d, Te: {len(Xte):3d}d | Acc={acc:.4f} | n={bp['n_estimators']}, lr={bp['learning_rate']:.3f}, depth={bp['max_depth']}")
        fold_results.append(acc)
        
        cur += step_size
        fold += 1

    final_acc = accuracy_score(all_true, all_pred)
    print("\n" + "="*60)
    print(f"AGGREGATED OUT-OF-SAMPLE ACCURACY: {final_acc*100:.1f}%")
    print("="*60)
    print("\n", classification_report(all_true, all_pred, target_names=['Noisy', 'Trending', 'Mean-Reverting'], zero_division=0))

    final_params = last_study.best_params
    final_params.update({'class_weight': 'balanced', 'random_state': 42, 'verbose': -1, 'n_jobs': -1})
    
    X_final, y_final = undersample_noisy(X, y, ratio=2.0)
    base_model = lgb.LGBMClassifier(**final_params)
    base_model.fit(X_final, y_final)


    cal_cv = TimeSeriesSplit(n_splits=3, gap=27)
    calibrated_model = CalibratedClassifierCV(base_model, method='isotonic', cv=cal_cv)
    calibrated_model.fit(X, y)

    joblib.dump(base_model, 'models/behavior_regime_lgbm.pkl')
    joblib.dump(calibrated_model, 'models/behavior_regime_lgbm_calibrated.pkl')

    y_pred_all = base_model.predict(X)
    df['predicted_regime'] = pd.Series(y_pred_all, index=df.index).map({0: 'Noisy', 1: 'Trending', 2: 'Mean-Reverting'})
    df['split'] = 'train'
    df.loc[df.index[train_window:], 'split'] = 'test'

    df[['Date', 'target_label', 'predicted_regime', 'split'] + features].to_csv('csvs/behavior_predictions.csv', index=False)

    # Feature Importance Plot
    plt.figure(figsize=(10, 8))
    importance = base_model.feature_importances_
    indices = np.argsort(importance)[::-1][:25] # Show top 25
    sns.barplot(x=importance[indices], y=np.array(features)[indices], palette='viridis')
    plt.title('Top 25 Feature Importances (Official Pipeline)')
    plt.tight_layout()
    plt.savefig('output/behavior_feature_importance.png', dpi=150)
    plt.close()

    # ------------------------------------------------------------------------
    # VALIDATION VISUALIZATIONS (Confusion Matrix, ROC, PR Curves)
    # ------------------------------------------------------------------------
    print("\nGenerating confusion matrix...")
    y_test_array = np.array(all_true)
    y_pred_array = np.array(all_pred)
    y_prob_array = np.array(all_prob)
    target_names = ['Noisy', 'Trending', 'Mean-Reverting']

    cm = confusion_matrix(y_test_array, y_pred_array, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    disp.plot(cmap='Blues', ax=ax, values_format='d')
    ax.set_title('Confusion Matrix — Test Set (Walk-Forward OOS)', fontsize=14)
    plt.tight_layout()
    plt.savefig('output/behavior_confusion_matrix.png', dpi=150)
    plt.close()

    print("Generating ROC curves...")
    classes = [0, 1, 2]
    y_test_bin = label_binarize(y_test_array, classes=classes)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ['#e74c3c', '#2ecc71', '#3498db']
    for i, (class_id, color) in enumerate(zip(classes, colors)):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob_array[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f'{target_names[i]} (AUC = {roc_auc:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Random (AUC = 0.500)')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves — Test Set (One-vs-Rest)', fontsize=14)
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('output/behavior_roc_curves.png', dpi=150)
    plt.close()

    print("Generating Precision-Recall curves...")
    fig, ax = plt.subplots(figsize=(10, 7))

    for i, (class_id, color) in enumerate(zip(classes, colors)):
        precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_prob_array[:, i])
        ap = average_precision_score(y_test_bin[:, i], y_prob_array[:, i])
        ax.plot(recall, precision, color=color, lw=2,
                label=f'{target_names[i]} (AP = {ap:.3f})')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curves — Test Set', fontsize=14)
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('output/behavior_pr_curves.png', dpi=150)
    plt.close()

    # Regime Distribution Pie Chart
    plt.figure(figsize=(8, 8))
    counts = df['predicted_regime'].value_counts()
    plt.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=140, colors=['#ff9999','#66b3ff','#99ff99'])
    plt.title('How often is the market in each Regime?')
    plt.savefig('output/behavior_regime_distribution.png', dpi=150)
    plt.close()
    
    # ------------------------------------------------------------------------

    total_time = time.time() - start_time
    print("\n" + "="*60)
    print("DONE! All outputs saved:")
    print("="*60)
    print(f"  Base Model:           models/behavior_regime_lgbm.pkl")
    print(f"  Calibrated Model:     models/behavior_regime_lgbm_calibrated.pkl")
    print(f"  Predictions CSV:      csvs/behavior_predictions.csv")
    print(f"  Feature Importance:   output/behavior_feature_importance.png")
    print(f"  Regime Pie Chart:     output/behavior_regime_distribution.png")
    print(f"  Confusion Matrix:     output/behavior_confusion_matrix.png")
    print(f"  ROC Curves:           output/behavior_roc_curves.png")
    print(f"  PR Curves:            output/behavior_pr_curves.png")
    print(f"\n  Pipeline finished in {total_time/60:.1f} minutes.")
    print("="*60)

if __name__ == '__main__':
    main()