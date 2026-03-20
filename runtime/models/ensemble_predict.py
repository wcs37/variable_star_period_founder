# -*- coding: utf-8 -*-
"""
集成策略：融合 All_XGB、1vall_RF、All_ResNet 与 periodic_XGB，
按 analysis/ensemble_report.txt 中优化得到的权重输出每个类别的组合概率。

策略：
  1) 对 1vall_RF 概率按行归一化
  2) 三路多分类模型加权平均 + periodic 否决（可选）
  3) 最终预测 = argmax(融合概率)
  4) 输出：field, objectid, class, ensemble_pred, ensemble_prob_<类别> ...

默认权重（来自 report 在 val 上的最优）：
  w_xgb=0.4, w_rf=0.1, w_rn=0.5, veto_strength=0.0, veto_thresh=0.7
"""
import os
import numpy as np
import pandas as pd

_MODELS_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.join(_MODELS_DIR, "data")
TRAIN_PRED = os.path.join(_DATA_DIR, "train_predictions.csv")
VAL_PRED = os.path.join(_DATA_DIR, "val_predictions.csv")
TEST_PRED = os.path.join(_DATA_DIR, "test_predictions.csv")
OUT_DIR = _DATA_DIR  # 输出到 models/data/

# 与 analysis/ensemble_strategy 一致：periodic 类别用于 veto
PERIODIC_CLASSES = {
    "CEP", "DSCT|GDOR|SXPHE", "ECL", "ELL",
    "LPV", "RR", "RS", "SOLAR_LIKE",
}

# 报告中的最优参数（VAL 上 grid search）
DEFAULT_PARAMS = {
    "w_xgb": 0.4,
    "w_rf": 0.1,
    "w_rn": 0.5,
    "veto_strength": 0.0,
    "veto_thresh": 0.7,
}


def _get_class_labels_from_df(df):
    """从 All_XGB_prob_* 列名解析类别顺序（保持 CSV 列顺序，与 All_XGB 一致）。"""
    pref = "All_XGB_prob_"
    cols = [c for c in df.columns if c.startswith(pref)]
    return [c[len(pref) :] for c in cols]


def _get_probs(df, prefix, class_labels):
    cols = [f"{prefix}_prob_{c}" for c in class_labels]
    return df[cols].values.astype(np.float64)


def _normalize_rows(p):
    s = p.sum(axis=1, keepdims=True)
    s = np.where(s == 0, 1, s)
    return p / s


def ensemble_fuse(
    probs_xgb,
    probs_rf_raw,
    periodic_prob,
    probs_rn=None,
    w_xgb=0.4,
    w_rf=0.1,
    w_rn=0.5,
    veto_strength=0.0,
    veto_thresh=0.7,
    class_labels=None,
):
    """
    融合三路多分类概率 + periodic 否决，返回预测下标与融合概率矩阵。

    Returns
    -------
    pred_idx : (N,) int
    fused : (N, n_classes) float，每个类别的组合概率
    """
    n, n_cls = probs_xgb.shape
    if class_labels is None:
        class_labels = [str(i) for i in range(n_cls)]
    periodic_idx = np.array(
        [i for i, c in enumerate(class_labels) if c in PERIODIC_CLASSES]
    )
    nonperiodic_idx = np.array(
        [i for i, c in enumerate(class_labels) if c not in PERIODIC_CLASSES]
    )

    probs_rf = _normalize_rows(probs_rf_raw)

    if probs_rn is not None:
        total_w = w_xgb + w_rf + w_rn
        fused = (
            w_xgb * probs_xgb + w_rf * probs_rf + w_rn * probs_rn
        ) / total_w
    else:
        total_w = w_xgb + w_rf
        fused = (w_xgb * probs_xgb + w_rf * probs_rf) / total_w

    if veto_strength > 0 and len(periodic_idx) > 0 and len(nonperiodic_idx) > 0:
        non_per_conf = periodic_prob < (1.0 - veto_thresh)
        per_conf = periodic_prob > veto_thresh
        suppress = veto_strength
        for i in range(n):
            if non_per_conf[i]:
                fused[i, periodic_idx] *= 1.0 - suppress
            elif per_conf[i]:
                fused[i, nonperiodic_idx] *= 1.0 - suppress

    pred_idx = np.argmax(fused, axis=1)
    return pred_idx, fused


def run_ensemble_on_df(df, params=None, class_labels=None):
    """
    对一张预测表做集成，返回带 ensemble_pred 与各 ensemble_prob_<class> 的 DataFrame。
    """
    if params is None:
        params = DEFAULT_PARAMS.copy()
    if class_labels is None:
        class_labels = _get_class_labels_from_df(df)

    probs_xgb = _get_probs(df, "All_XGB", class_labels)
    probs_rf = _get_probs(df, "1vall_RF", class_labels)
    periodic_prob = df["periodic_XGB_prob_periodic"].values

    has_rn = "All_ResNet_pred" in df.columns
    probs_rn = _get_probs(df, "All_ResNet", class_labels) if has_rn else None

    pred_idx, fused = ensemble_fuse(
        probs_xgb,
        probs_rf,
        periodic_prob,
        probs_rn=probs_rn,
        w_xgb=params.get("w_xgb", DEFAULT_PARAMS["w_xgb"]),
        w_rf=params.get("w_rf", DEFAULT_PARAMS["w_rf"]),
        w_rn=params.get("w_rn", DEFAULT_PARAMS["w_rn"]),
        veto_strength=params.get("veto_strength", DEFAULT_PARAMS["veto_strength"]),
        veto_thresh=params.get("veto_thresh", DEFAULT_PARAMS["veto_thresh"]),
        class_labels=class_labels,
    )

    out = df[["field", "objectid", "class"]].copy()
    out["ensemble_pred"] = [class_labels[i] for i in pred_idx]
    for j, c in enumerate(class_labels):
        out[f"ensemble_prob_{c}"] = fused[:, j]
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    if not os.path.isfile(VAL_PRED) or not os.path.isfile(TEST_PRED):
        print("Missing val_predictions.csv or test_predictions.csv in models/data/")
        print("Run run_all_classifiers.py first.")
        return

    # 与 val/test 一致，对 train/val/test 统一做集成
    datasets = [
        ("train", TRAIN_PRED, "ensemble_predictions_train.csv"),
        ("val", VAL_PRED, "ensemble_predictions_val.csv"),
        ("test", TEST_PRED, "ensemble_predictions_test.csv"),
    ]
    to_process = []
    for tag, path, out_name in datasets:
        if os.path.isfile(path):
            to_process.append((tag, path, out_name))
    if not to_process:
        return
    class_labels = _get_class_labels_from_df(pd.read_csv(VAL_PRED))
    print(f"Classes: {len(class_labels)}")
    print("Loading predictions ...")
    loaded = []
    for tag, path, out_name in to_process:
        df = pd.read_csv(path)
        print(f"  {tag}: {len(df)} rows")
        loaded.append((tag, df, out_name))

    print("\nApplying ensemble (default params from ensemble_report.txt) ...")
    for tag, df, out_name in loaded:
        out = run_ensemble_on_df(df, class_labels=class_labels)
        out_path = os.path.join(OUT_DIR, out_name)
        out.to_csv(out_path, index=False)
        print(f"  {tag.capitalize()} -> {out_path}")

    if not any(tag == "train" for tag, _, _ in loaded):
        print("  (train_predictions.csv not found, train skipped)")

    print("  Columns: field, objectid, class, ensemble_pred, ensemble_prob_<class> ...")
    print("Done.")


if __name__ == "__main__":
    main()
