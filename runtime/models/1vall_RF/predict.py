"""
1-vs-all RF: one class Predict. Input features -> per-class probabilities
(unnormalized). Each column k = P(sample belongs to class k) from the k-th model.
特征列与 select_features.py 输出一致（含 abbe, sfi, l, b）。
"""
import os
import numpy as np
import pandas as pd
import joblib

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


class Predict:
    """Load all 1-vs-all RF models; input features, output per-class probabilities."""

    def __init__(self, model_dir=None):
        if model_dir is None:
            model_dir = _MODEL_DIR
        self.model_dir = os.path.abspath(model_dir)
        self.models_ = []
        self.class_labels_ = []
        self._load()

    def _load(self):
        class_path = os.path.join(self.model_dir, "class_labels.csv")
        if not os.path.isfile(class_path):
            raise FileNotFoundError(
                "Run train_1vall_rf.py first; missing class_labels.csv in %s"
                % self.model_dir
            )
        self.class_labels_ = (
            pd.read_csv(class_path, header=None).iloc[:, 0].tolist()
        )
        n_classes = len(self.class_labels_)
        for k in range(n_classes):
            path = os.path.join(self.model_dir, "rf_class_%d.joblib" % k)
            if not os.path.isfile(path):
                raise FileNotFoundError("Missing model: %s" % path)
            self.models_.append(joblib.load(path))

    def _prepare_X(self, X):
        if isinstance(X, pd.DataFrame):
            # 按 FEATURE_COLUMNS 顺序，缺失列填 0
            X = X.reindex(columns=FEATURE_COLUMNS, fill_value=0)
        X = np.asarray(X, dtype=np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        X = np.clip(X, -1e15, 1e15)
        return X.astype(np.float32)

    def predict_proba(self, X):
        """
        X: (n_samples, n_features) or DataFrame with all feature columns.
        Returns: (n_samples, n_classes) array; column k = P(belongs to class k),
                 unnormalized. Order of columns = self.class_labels_.
        """
        X = self._prepare_X(X)
        n_samples = X.shape[0]
        n_classes = len(self.models_)
        out = np.zeros((n_samples, n_classes), dtype=np.float64)
        for k, clf in enumerate(self.models_):
            out[:, k] = clf.predict_proba(X)[:, 1]
        return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python predict.py <features.csv> [model_dir]")
        sys.exit(1)
    csv_path = sys.argv[1]
    model_dir = sys.argv[2] if len(sys.argv) > 2 else None
    df = pd.read_csv(csv_path)
    pred = Predict(model_dir=model_dir)
    proba = pred.predict_proba(df)
    out_df = pd.DataFrame(proba, columns=pred.class_labels_)
    out_path = csv_path.rsplit(".", 1)[0] + "_1vall_proba.csv"
    out_df.to_csv(out_path, index=False)
    print("Saved", out_path)
