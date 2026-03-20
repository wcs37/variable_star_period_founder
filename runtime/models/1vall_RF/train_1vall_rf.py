"""
1-vs-all Random Forest: one binary classifier per class (this class vs rest).
Same data/labels as All_XGB (rare_object mapping). Outputs unnormalized
per-class probabilities. Focal-style positive class weight tuned per model.
One figure for validation, one for test, one for training summary.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
import joblib

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
OUTPUT_DIR = os.path.dirname(__file__)
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
VAL_PATH = os.path.join(DATA_DIR, "val.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")

RARE_CLASSES = {
    "BE|GCAS|SDOR|WR", "EP", "SYST", "BCEP", "RCB",
    "MICROLENSING", "ACYG", "SPB",
}
EXCLUDE_COLS = {"objectid", "class", "field"}

# 与 select_features.py 输出一致的特征列（含 abbe, sfi, l, b）
_BASE_FEATURES = [
    "nepochs", "nFineObs", "max_mag", "min_mag", "amplitude", "median_mag",
    "q25_mag", "q75_mag", "p90_mag", "p10_mag", "p97.5_mag", "p2.5_mag",
    "mean_mag", "std_mag", "mean_magerr", "duration", "skew_mag", "kurtosis_mag",
    "super_variance_count", "peak_count", "j_mag", "k_mag", "abbe", "sfi",
    "period_1", "power_1", "fap_1", "ls_sde_top", "ls_amplitude_top",
]
FEATURE_COLUMNS = (
    [f"{f}_zg" for f in _BASE_FEATURES]
    + [f"{f}_zr" for f in _BASE_FEATURES]
    + [f"{f}_zi" for f in _BASE_FEATURES]
    + ["color_zg_zr", "color_zr_zi", "color_zg_zi", "l", "b"]
)

# Focal-style: try these positive_class_weight values per 1-vs-all (tune on val)
POSITIVE_WEIGHT_CANDIDATES = [1.0, 2.0, 5.0, 10.0, 15.0, 20.0]
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = 20
RF_MIN_SAMPLES_LEAF = 5
N_JOBS_RF = -1


def map_rare_class(y_series):
    return y_series.apply(lambda c: "rare_object" if c in RARE_CLASSES else c)


def get_feature_columns(df):
    """使用与 select_features.py 一致的特征列（prepare_xy 会对缺失列填 0）。"""
    return FEATURE_COLUMNS


def prepare_xy(df, feature_cols, le=None, fit_encoder=False):
    from sklearn.preprocessing import LabelEncoder
    if le is None:
        le = LabelEncoder()
    y_raw = map_rare_class(df["class"])
    if fit_encoder:
        le.fit(y_raw.astype(str))
    y = le.transform(y_raw.astype(str))
    # 按 FEATURE_COLUMNS 顺序，缺失列填 0
    X = df.reindex(columns=FEATURE_COLUMNS, fill_value=0)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    X = X.clip(lower=-1e15, upper=1e15)
    X = X.astype(np.float32, copy=False)
    return X, y, le


def sample_weights_for_focal(y_bin, positive_weight):
    w = np.ones(len(y_bin), dtype=np.float64)
    w[y_bin == 1] = positive_weight
    return w


def train_one_vs_all(X_train, y_train_bin, X_val, y_val_bin, positive_weight,
                     n_estimators, max_depth, min_samples_leaf, n_jobs):
    sw = sample_weights_for_focal(y_train_bin, positive_weight)
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        n_jobs=n_jobs,
        random_state=42,
    )
    clf.fit(X_train, y_train_bin, sample_weight=sw)
    return clf


def main():
    from sklearn.preprocessing import LabelEncoder
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading train/val/test...")
    df_train = pd.read_csv(TRAIN_PATH)
    df_val = pd.read_csv(VAL_PATH)
    df_test = pd.read_csv(TEST_PATH)

    feature_cols = get_feature_columns(df_train)
    le = LabelEncoder()
    X_train, y_train, le = prepare_xy(df_train, feature_cols, le, fit_encoder=True)
    X_val, y_val, _ = prepare_xy(df_val, feature_cols, le, fit_encoder=False)
    X_test, y_test, _ = prepare_xy(df_test, feature_cols, le, fit_encoder=False)

    class_names = list(le.classes_)
    n_classes = len(class_names)
    print("Classes:", class_names)

    # Per-class: tune positive_weight, train final model, save
    params_lines = []
    models = []
    train_accs = []
    val_accs = []
    val_balanced = []
    val_f1 = []
    test_accs = []
    test_balanced = []
    test_f1 = []

    for k in range(n_classes):
        y_train_bin = (y_train == k).astype(int)
        y_val_bin = (y_val == k).astype(int)
        y_test_bin = (y_test == k).astype(int)
        n_pos = y_train_bin.sum()
        n_neg = len(y_train_bin) - n_pos
        print("  Class {} ({}): pos={}, neg={}".format(
            class_names[k], k, n_pos, n_neg))

        best_weight = 1.0
        best_val_bal = 0.0
        for pw in POSITIVE_WEIGHT_CANDIDATES:
            clf = train_one_vs_all(
                X_train, y_train_bin, X_val, y_val_bin, pw,
                RF_N_ESTIMATORS, RF_MAX_DEPTH, RF_MIN_SAMPLES_LEAF, N_JOBS_RF,
            )
            pred_val = (clf.predict_proba(X_val)[:, 1] >= 0.5).astype(int)
            bal = balanced_accuracy_score(y_val_bin, pred_val)
            if bal > best_val_bal:
                best_val_bal = bal
                best_weight = pw

        clf_final = train_one_vs_all(
            X_train, y_train_bin, X_val, y_val_bin, best_weight,
            RF_N_ESTIMATORS, RF_MAX_DEPTH, RF_MIN_SAMPLES_LEAF, N_JOBS_RF,
        )
        models.append(clf_final)
        joblib.dump(clf_final, os.path.join(OUTPUT_DIR, "rf_class_{}.joblib".format(k)))

        pred_train = (clf_final.predict_proba(X_train)[:, 1] >= 0.5).astype(int)
        pred_val = (clf_final.predict_proba(X_val)[:, 1] >= 0.5).astype(int)
        pred_test = (clf_final.predict_proba(X_test)[:, 1] >= 0.5).astype(int)

        train_accs.append(accuracy_score(y_train_bin, pred_train))
        val_accs.append(accuracy_score(y_val_bin, pred_val))
        val_balanced.append(balanced_accuracy_score(y_val_bin, pred_val))
        val_f1.append(f1_score(y_val_bin, pred_val, zero_division=0))
        test_accs.append(accuracy_score(y_test_bin, pred_test))
        test_balanced.append(balanced_accuracy_score(y_test_bin, pred_test))
        test_f1.append(f1_score(y_test_bin, pred_test, zero_division=0))

        params_lines.append(
            "class_index={} class_name={} positive_weight={} "
            "n_estimators={} max_depth={} min_samples_leaf={}".format(
                k, class_names[k], best_weight,
                RF_N_ESTIMATORS, RF_MAX_DEPTH, RF_MIN_SAMPLES_LEAF,
            )
        )

    pd.Series(class_names).to_csv(
        os.path.join(OUTPUT_DIR, "class_labels.csv"), index=False, header=False,
    )

    with open(os.path.join(OUTPUT_DIR, "params.txt"), "w", encoding="utf-8") as f:
        f.write("# 1-vs-all RF: focal-style positive_class_weight per model\n")
        f.write("# Each line: class_index, class_name, positive_weight, n_estimators, max_depth, min_samples_leaf\n")
        f.write("\n".join(params_lines))

    # One figure: validation (val metrics per class)
    fig1, axes = plt.subplots(1, 3, figsize=(14, 5))
    x = np.arange(n_classes)
    w = 0.25
    axes[0].bar(x - w, val_accs, width=w, label="Accuracy")
    axes[0].bar(x, val_balanced, width=w, label="Balanced Acc")
    axes[0].bar(x + w, val_f1, width=w, label="F1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(class_names, rotation=45, ha="right")
    axes[0].set_ylabel("Score")
    axes[0].set_title("Validation: Accuracy / Balanced Acc / F1 per 1-vs-all")
    axes[0].legend()

    axes[1].plot(val_accs, "o-", label="Val Accuracy")
    axes[1].plot(val_balanced, "s-", label="Val Balanced Acc")
    axes[1].set_xticks(range(n_classes))
    axes[1].set_xticklabels(class_names, rotation=45, ha="right")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation metrics per class")
    axes[1].legend()

    axes[2].bar(range(n_classes), val_f1, color="steelblue")
    axes[2].set_xticks(range(n_classes))
    axes[2].set_xticklabels(class_names, rotation=45, ha="right")
    axes[2].set_ylabel("F1")
    axes[2].set_title("Validation F1 (1-vs-all) per class")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "validation_summary.png"), dpi=150)
    plt.close()
    print("Saved validation_summary.png")

    # One figure: test
    fig2, axes = plt.subplots(1, 3, figsize=(14, 5))
    axes[0].bar(x - w, test_accs, width=w, label="Accuracy")
    axes[0].bar(x, test_balanced, width=w, label="Balanced Acc")
    axes[0].bar(x + w, test_f1, width=w, label="F1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(class_names, rotation=45, ha="right")
    axes[0].set_ylabel("Score")
    axes[0].set_title("Test: Accuracy / Balanced Acc / F1 per 1-vs-all")
    axes[0].legend()

    axes[1].plot(test_accs, "o-", label="Test Accuracy")
    axes[1].plot(test_balanced, "s-", label="Test Balanced Acc")
    axes[1].set_xticks(range(n_classes))
    axes[1].set_xticklabels(class_names, rotation=45, ha="right")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Test metrics per class")
    axes[1].legend()

    axes[2].bar(range(n_classes), test_f1, color="darkgreen")
    axes[2].set_xticks(range(n_classes))
    axes[2].set_xticklabels(class_names, rotation=45, ha="right")
    axes[2].set_ylabel("F1")
    axes[2].set_title("Test F1 (1-vs-all) per class")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "test_summary.png"), dpi=150)
    plt.close()
    print("Saved test_summary.png")

    # One figure: training summary (train vs val accuracy per class)
    fig3, ax = plt.subplots(figsize=(max(10, n_classes * 0.4), 5))
    xx = np.arange(n_classes)
    ax.bar(xx - 0.2, train_accs, width=0.4, label="Train Accuracy")
    ax.bar(xx + 0.2, val_accs, width=0.4, label="Val Accuracy")
    ax.set_xticks(xx)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_title("Training summary: Train vs Val Accuracy per 1-vs-all model")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "training_summary.png"), dpi=150)
    plt.close()
    print("Saved training_summary.png")

    print("Params written to params.txt")
    print("Done.")


if __name__ == "__main__":
    main()
