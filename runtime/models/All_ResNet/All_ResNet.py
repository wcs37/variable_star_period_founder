"""
Predictor for All_ResNet model: input all features, output predicted class label.
Interface mirrors All_XGB for drop-in replacement.
特征列与 select_features.py 输出一致（含 abbe, sfi, l, b）。
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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


# ── 网络结构（与 train_resnet.py 保持一致） ──
class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x):
        residual = x
        out = self.act(self.bn1(self.fc1(x)))
        out = self.dropout(out)
        out = self.bn2(self.fc2(out))
        out = self.dropout(out)
        return self.act(out + residual)


class TabularResNet(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dim=256,
                 num_blocks=3, dropout=0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        return self.head(x)


class All_ResNet:
    """Load All_ResNet model and predict class from full features."""

    def __init__(self, model_dir=None, device=None):
        if model_dir is None:
            model_dir = _MODEL_DIR
        self.model_dir = os.path.abspath(model_dir)
        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)
        self.model_ = None
        self.scaler_ = None
        self.class_labels_ = None
        self._load()

    def _load(self):
        model_path = os.path.join(self.model_dir, "resnet_model.pt")
        scaler_path = os.path.join(self.model_dir, "scaler.pkl")
        labels_path = os.path.join(self.model_dir, "class_labels.csv")
        for p in [model_path, scaler_path, labels_path]:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Missing {os.path.basename(p)} in {self.model_dir}")

        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model_ = TabularResNet(
            input_dim=ckpt["input_dim"],
            num_classes=ckpt["num_classes"],
            hidden_dim=ckpt["hidden_dim"],
            num_blocks=ckpt["num_blocks"],
            dropout=ckpt["dropout"],
        )
        self.model_.load_state_dict(ckpt["model_state_dict"])
        self.model_.to(self.device)
        self.model_.eval()

        self.scaler_ = joblib.load(scaler_path)
        self.class_labels_ = pd.read_csv(
            labels_path, header=None
        ).iloc[:, 0].tolist()

    def _prepare_X(self, X):
        if isinstance(X, pd.DataFrame):
            # 按 FEATURE_COLUMNS 顺序，缺失列填 0
            X = X.reindex(columns=FEATURE_COLUMNS, fill_value=0)
        X = np.asarray(X, dtype=np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        X = np.clip(X, -1e15, 1e15)
        X = self.scaler_.transform(X).astype(np.float32)
        return X

    @torch.no_grad()
    def predict(self, X):
        """
        X: (n_samples, n_features) or DataFrame; same feature order as training.
        Returns: list of predicted class labels (strings).
        """
        X = self._prepare_X(X)
        X_t = torch.from_numpy(X).float().to(self.device)
        logits = self.model_(X_t)
        idx = logits.argmax(1).cpu().numpy()
        return [self.class_labels_[int(i)] for i in idx]

    @torch.no_grad()
    def predict_proba(self, X):
        """
        Returns: (n_samples, n_classes) array of class proba.
        Column order matches self.class_labels_.
        """
        X = self._prepare_X(X)
        X_t = torch.from_numpy(X).float().to(self.device)
        logits = self.model_(X_t)
        proba = torch.softmax(logits, dim=1).cpu().numpy()
        return proba
