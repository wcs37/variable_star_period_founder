"""
XGBoost 多分类模型 + Optuna 调参。
特征：除 objectid, class, field 外的全部列。
稀有类合并为 rare_object，用 train 训练、val 验证、test 测试。
输出：val/test 混淆矩阵、特征重要性、训练 accuracy/loss 曲线。
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# All plot text in English only; use default sans-serif to avoid CJK fonts
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
import xgboost as xgb
import optuna
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

# 路径
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
OUTPUT_DIR = os.path.dirname(__file__)
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
VAL_PATH = os.path.join(DATA_DIR, "val.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")

# 合并为 rare_object 的类别（小样本）
RARE_CLASSES = {
    "BE|GCAS|SDOR|WR",
    "EP",
    "SYST",
    "BCEP",
    "RCB",
    "MICROLENSING",
    "ACYG",
    "SPB",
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

# Use GPU for training (set True only if XGBoost is built with CUDA; current build only supports hist)
USE_GPU = False
# Optuna parallel trials (1 = sequential; >1 = multi-process, each trial uses cpu_count()//N threads for XGBoost)
OPTUNA_N_JOBS = 4

# Cached result: None = not probed yet, True = use gpu_hist, False = use hist (GPU not available)
_XGB_GPU_AVAILABLE = None


def _xgb_tree_params():
    """tree_method and optional device for XGBoost (GPU or CPU). Auto-fallback to hist if gpu_hist not supported."""
    global _XGB_GPU_AVAILABLE
    if not USE_GPU:
        return {"tree_method": "hist"}
    if _XGB_GPU_AVAILABLE is None:
        try:
            probe = xgb.XGBClassifier(
                n_estimators=1, max_depth=1, tree_method="gpu_hist",
                objective="multi:softmax", num_class=2, verbosity=0,
            )
            X_probe = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
            y_probe = np.array([0, 1])
            probe.fit(X_probe, y_probe, verbose=False)
            _XGB_GPU_AVAILABLE = True
        except Exception as e:
            err_msg = str(e).lower()
            if "gpu_hist" in err_msg or "valid values" in err_msg:
                _XGB_GPU_AVAILABLE = False
            else:
                raise
    if _XGB_GPU_AVAILABLE:
        out = {"tree_method": "gpu_hist"}
        try:
            ver = str(getattr(xgb, "__version__", "0"))
            if ver.split(".")[0] == "2":
                out["device"] = "cuda:0"
        except Exception:
            pass
        return out
    return {"tree_method": "hist"}


def load_and_prepare(path):
    df = pd.read_csv(path)
    return df


def map_rare_class(y_series):
    return y_series.apply(lambda c: "rare_object" if c in RARE_CLASSES else c)


def get_feature_columns(df):
    """使用与 select_features.py 一致的特征列（prepare_xy 会对缺失列填 0）。"""
    return FEATURE_COLUMNS


def prepare_xy(df, feature_cols, le: LabelEncoder, fit_encoder=False):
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
    return X, y


def objective(trial, X_train, y_train, X_val, y_val, num_class, n_jobs_xgb=-1):
    params = {
        "objective": "multi:softmax",
        "num_class": num_class,
        "eval_metric": "mlogloss",
        "verbosity": 0,
        "n_jobs": n_jobs_xgb,
        **_xgb_tree_params(),
        "max_depth": trial.suggest_int("max_depth", 8, 18),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 800, 2500),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 6),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 2.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 2.0, log=True),
        "random_state": 42,
    }
    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
    )
    pred_val = model.predict(X_val)
    return accuracy_score(y_val, pred_val)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    tree_params = _xgb_tree_params()
    if USE_GPU and _XGB_GPU_AVAILABLE:
        print("XGBoost 设备: GPU (gpu_hist)", tree_params)
    else:
        print("XGBoost 设备: CPU (hist)", "(GPU not supported in this build)" if USE_GPU else "", tree_params)

    print("加载 train/val/test...")
    df_train = load_and_prepare(TRAIN_PATH)
    df_val = load_and_prepare(VAL_PATH)
    df_test = load_and_prepare(TEST_PATH)

    feature_cols = get_feature_columns(df_train)
    print(f"特征数: {len(feature_cols)}")

    le = LabelEncoder()
    X_train, y_train = prepare_xy(df_train, feature_cols, le, fit_encoder=True)
    X_val, y_val = prepare_xy(df_val, feature_cols, le, fit_encoder=False)
    X_test, y_test = prepare_xy(df_test, feature_cols, le, fit_encoder=False)

    num_class = len(le.classes_)
    print(f"类别数（含 rare_object）: {num_class}")
    print("类别:", list(le.classes_))

    # Optuna 调参（多进程时每个 trial 的 XGBoost 用较少线程，避免总线程过多）
    n_cpu = os.cpu_count() or 4
    n_jobs_xgb = max(1, n_cpu // OPTUNA_N_JOBS) if OPTUNA_N_JOBS > 1 else -1
    print("\nOptuna 调参... (Optuna n_jobs={}, XGBoost n_jobs per trial={})".format(OPTUNA_N_JOBS, n_jobs_xgb))
    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda t: objective(t, X_train, y_train, X_val, y_val, num_class, n_jobs_xgb),
        n_trials=50,
        n_jobs=OPTUNA_N_JOBS,
        show_progress_bar=True,
    )
    best_params = study.best_params
    print("最佳参数:", best_params)

    # 最终模型（带 eval 用于画曲线）
    final_params = {
        "objective": "multi:softmax",
        "num_class": num_class,
        "eval_metric": ["mlogloss", "merror"],
        "verbosity": 0,
        "n_jobs": -1,
        "random_state": 42,
        **_xgb_tree_params(),
        **best_params,
    }
    model = xgb.XGBClassifier(**final_params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
    )
    try:
        evals_result = model.evals_result()
    except Exception:
        evals_result = {}

    # 训练曲线：loss (mlogloss) 与 accuracy (1 - merror)
    evals = evals_result.get("validation_0") or evals_result.get("Validation_0") or {}
    evals1 = evals_result.get("validation_1") or evals_result.get("Validation_1") or {}
    train_mlogloss = evals.get("mlogloss", [])
    val_mlogloss = evals1.get("mlogloss", [])
    train_merror = evals.get("merror", [])
    val_merror = evals1.get("merror", [])
    train_acc = [1 - e for e in train_merror]
    val_acc = [1 - e for e in val_merror]

    if train_mlogloss:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        epochs = range(1, len(train_mlogloss) + 1)
        ax1.plot(epochs, train_mlogloss, label="Train Loss (mlogloss)")
        ax1.plot(epochs, val_mlogloss, label="Val Loss (mlogloss)")
        ax1.set_xlabel("Boosting Round")
        ax1.set_ylabel("Loss")
        ax1.legend()
        ax1.set_title("Training & Validation Loss")
        ax2.plot(epochs, train_acc, label="Train Accuracy")
        ax2.plot(epochs, val_acc, label="Val Accuracy")
        ax2.set_xlabel("Boosting Round")
        ax2.set_ylabel("Accuracy")
        ax2.legend()
        ax2.set_title("Training & Validation Accuracy")
        plt.tight_layout()
        curve_path = os.path.join(OUTPUT_DIR, "train_accuracy_loss.png")
        plt.savefig(curve_path, dpi=150)
        plt.close()
        print(f"训练曲线已保存: {curve_path}")
    else:
        print("未获取到 evals_result，跳过训练曲线图")

    # 预测与混淆矩阵
    pred_val = model.predict(X_val)
    pred_test = model.predict(X_test)
    acc_val = accuracy_score(y_val, pred_val)
    acc_test = accuracy_score(y_test, pred_test)
    print(f"\nVal Accuracy:  {acc_val:.4f}")
    print(f"Test Accuracy: {acc_test:.4f}")

    cm_val = confusion_matrix(y_val, pred_val, labels=np.arange(num_class))
    cm_test = confusion_matrix(y_test, pred_test, labels=np.arange(num_class))
    labels = le.classes_

    def save_cm(cm, path, title):
        fig, ax = plt.subplots(figsize=(max(8, num_class * 0.5), max(6, num_class * 0.4)))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(np.arange(num_class))
        ax.set_yticks(np.arange(num_class))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticklabels(labels)
        for i in range(num_class):
            for j in range(num_class):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()

    save_cm(cm_val, os.path.join(OUTPUT_DIR, "confusion_matrix_val.png"), "Validation Confusion Matrix")
    save_cm(cm_test, os.path.join(OUTPUT_DIR, "confusion_matrix_test.png"), "Test Confusion Matrix")
    np.savetxt(os.path.join(OUTPUT_DIR, "confusion_matrix_val.csv"), cm_val, delimiter=",", fmt="%d")
    np.savetxt(os.path.join(OUTPUT_DIR, "confusion_matrix_test.csv"), cm_test, delimiter=",", fmt="%d")
    print("混淆矩阵已保存: confusion_matrix_val.png/test.png, .csv")

    # 特征重要性
    imp = model.get_booster().get_score(importance_type="gain")
    importance_df = pd.DataFrame([
        {"feature": k, "importance": v} for k, v in imp.items()
    ]).sort_values("importance", ascending=False)
    importance_df.to_csv(os.path.join(OUTPUT_DIR, "feature_importance.csv"), index=False)
    print("特征重要性已保存: feature_importance.csv")

    fig, ax = plt.subplots(figsize=(10, max(6, len(feature_cols) * 0.15)))
    top_n = min(50, len(importance_df))
    top = importance_df.head(top_n)
    ax.barh(range(len(top)), top["importance"].values[::-1], tick_label=top["feature"].values[::-1])
    ax.set_xlabel("Importance (gain)")
    ax.set_title("Feature Importance (top {})".format(top_n))
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
    plt.close()
    print("特征重要性图已保存: feature_importance.png")

    # 保存模型
    model_path = os.path.join(OUTPUT_DIR, "xgb_model.json")
    model.save_model(model_path)
    pd.Series(le.classes_).to_csv(os.path.join(OUTPUT_DIR, "class_labels.csv"), index=False, header=False)
    model_size_bytes = os.path.getsize(model_path)
    model_size_mb = model_size_bytes / (1024 * 1024)
    print(f"模型与类别标签已保存: xgb_model.json, class_labels.csv")
    print(f"模型大小: {model_size_mb:.4f} MB ({model_size_bytes:,} bytes)")


if __name__ == "__main__":
    main()
