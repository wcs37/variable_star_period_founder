"""
Predictor for periodic_XGB model: input all features, output predicted class
(periodic or non-periodic). 特征列与 select_features.py 输出一致（含 abbe, sfi, l, b）。
"""
import os
import numpy as np
import pandas as pd
import xgboost as xgb

EXCLUDE_COLS = {"objectid", "class", "field"}
# 与 select_features.py 输出一致的特征列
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
_MODEL_DIR = os.path.dirname(__file__)


class periodic_XGB:
    """Predict class (periodic / non-periodic) from full features."""

    def __init__(self, model_dir=None):
        if model_dir is None:
            model_dir = _MODEL_DIR
        self.model_dir = os.path.abspath(model_dir)
        self.model_ = None
        self.class_labels_ = None
        self._load()

    def _load(self):
        model_path = os.path.join(self.model_dir, "xgb_model.json")
        labels_path = os.path.join(self.model_dir, "class_labels.csv")
        if not os.path.isfile(model_path) or not os.path.isfile(labels_path):
            raise FileNotFoundError(
                "Missing xgb_model.json or class_labels.csv in %s" % self.model_dir
            )
        self.model_ = xgb.XGBClassifier()
        self.model_.load_model(model_path)
        self.class_labels_ = (
            pd.read_csv(labels_path, header=None).iloc[:, 0].tolist()
        )

    def _prepare_X(self, X):
        if isinstance(X, pd.DataFrame):
            # 按 FEATURE_COLUMNS 顺序，缺失列填 0
            X = X.reindex(columns=FEATURE_COLUMNS, fill_value=0)
        X = np.asarray(X, dtype=np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        X = np.clip(X, -1e15, 1e15)
        return X.astype(np.float32)

    def predict(self, X):
        """
        X: (n_samples, n_features) or DataFrame; same feature order as training.
        Returns: list of labels ('periodic' or 'non-periodic').
        """
        X = self._prepare_X(X)
        proba = self.model_.predict_proba(X)[:, 1]
        idx = (proba >= 0.5).astype(int)
        return [self.class_labels_[i] for i in idx]

    def predict_proba(self, X):
        """
        Returns: (n_samples, n_classes) array of class proba.
        Column order matches self.class_labels_.
        """
        X = self._prepare_X(X)
        return self.model_.predict_proba(X)
