"""
ResNet 多分类模型 + Optuna 调参（表格数据上的小型 1D-ResNet）。
特征：除 objectid, class, field 外的全部列。
稀有类合并为 rare_object，用 train 训练、val 验证、test 测试。
输出：val/test 混淆矩阵、特征重要性（基于梯度）、训练 accuracy/loss 曲线。

输入/输出格式与 All_XGB 完全对齐。
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import optuna
import joblib

# ───────────── 路径 ─────────────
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

# ───────────── 训练超参 ─────────────
OPTUNA_N_TRIALS = 40
FINAL_EPOCHS = 150
BATCH_SIZE = 2048
PATIENCE = 20          # early-stopping patience for final training
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================================
# 数据加载
# =====================================================================
def load_and_prepare(path):
    return pd.read_csv(path)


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
    return X.values, y


# =====================================================================
# 小型 1D-ResNet（表格数据）
# =====================================================================
class ResidualBlock(nn.Module):
    """两层全连接 + 残差连接 + BN + Dropout"""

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
    """
    轻量表格 ResNet：
      input_dim -> hidden_dim (Linear+BN) -> N 个 ResidualBlock -> num_classes
    """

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


# =====================================================================
# 训练辅助
# =====================================================================
def make_loader(X, y, batch_size, shuffle=True):
    ds = TensorDataset(
        torch.from_numpy(X).float(),
        torch.from_numpy(y).long(),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=(DEVICE.type == "cuda"))


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
        total += xb.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += loss.item() * xb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
        total += xb.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds = []
    for xb, _ in loader:
        xb = xb.to(device)
        logits = model(xb)
        preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds)


# =====================================================================
# 特征重要性（梯度 × 输入）
# =====================================================================
def compute_feature_importance(model, X_np, y_np, device, feature_names):
    """
    平均绝对梯度作为特征重要性，类似于 gradient-based saliency。
    """
    model.eval()
    X_t = torch.from_numpy(X_np).float().to(device)
    X_t.requires_grad_(True)
    y_t = torch.from_numpy(y_np).long().to(device)
    logits = model(X_t)
    loss = nn.CrossEntropyLoss()(logits, y_t)
    loss.backward()
    # mean |grad| over all samples
    importance = X_t.grad.abs().mean(dim=0).cpu().numpy()
    df = pd.DataFrame({"feature": feature_names, "importance": importance})
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    return df


# =====================================================================
# Optuna 调参
# =====================================================================
def optuna_objective(trial, X_train, y_train, X_val, y_val,
                     input_dim, num_classes, scaler):
    hidden_dim = trial.suggest_categorical("hidden_dim", [128, 192, 256, 384])
    num_blocks = trial.suggest_int("num_blocks", 2, 5)
    dropout = trial.suggest_float("dropout", 0.05, 0.4)
    lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)

    model = TabularResNet(input_dim, num_classes, hidden_dim,
                          num_blocks, dropout).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    train_loader = make_loader(X_train, y_train, BATCH_SIZE, shuffle=True)
    val_loader = make_loader(X_val, y_val, BATCH_SIZE, shuffle=False)

    best_val_acc = 0.0
    no_improve = 0
    for epoch in range(60):  # 调参阶段少跑几轮
        train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        _, val_acc = evaluate(model, val_loader, criterion, DEVICE)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= 10:
            break
        trial.report(val_acc, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return best_val_acc


# =====================================================================
# 画图辅助
# =====================================================================
def save_cm(cm, path, title, labels, num_class):
    fig, ax = plt.subplots(
        figsize=(max(8, num_class * 0.5), max(6, num_class * 0.4))
    )
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(num_class))
    ax.set_yticks(np.arange(num_class))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    for i in range(num_class):
        for j in range(num_class):
            ax.text(j, i, int(cm[i, j]),
                    ha="center", va="center", color="black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# =====================================================================
# main
# =====================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Device: {DEVICE}")

    # ── 1. 加载数据 ──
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
    input_dim = X_train.shape[1]
    print(f"类别数（含 rare_object）: {num_class}")
    print("类别:", list(le.classes_))

    # ── 2. 标准化 ──
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    # ── 3. Optuna 调参 ──
    print(f"\nOptuna 调参 ({OPTUNA_N_TRIALS} trials)...")
    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=10),
    )
    study.optimize(
        lambda t: optuna_objective(
            t, X_train, y_train, X_val, y_val,
            input_dim, num_class, scaler
        ),
        n_trials=OPTUNA_N_TRIALS,
        show_progress_bar=True,
    )
    best_params = study.best_params
    print("最佳参数:", best_params)

    # ── 4. 用最佳参数做最终训练 ──
    print(f"\n最终训练 (max {FINAL_EPOCHS} epochs, patience={PATIENCE})...")
    model = TabularResNet(
        input_dim, num_class,
        hidden_dim=best_params["hidden_dim"],
        num_blocks=best_params["num_blocks"],
        dropout=best_params["dropout"],
    ).to(DEVICE)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=best_params["lr"],
        weight_decay=best_params["weight_decay"],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=FINAL_EPOCHS, eta_min=1e-6
    )
    criterion = nn.CrossEntropyLoss()

    train_loader = make_loader(X_train, y_train, BATCH_SIZE, shuffle=True)
    val_loader = make_loader(X_val, y_val, BATCH_SIZE, shuffle=False)
    test_loader = make_loader(X_test, y_test, BATCH_SIZE, shuffle=False)

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
    }
    best_val_acc = 0.0
    best_state = None
    no_improve = 0

    for epoch in range(1, FINAL_EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE
        )
        va_loss, va_acc = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}  "
                  f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
                  f"val_loss={va_loss:.4f}  val_acc={va_acc:.4f}")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= PATIENCE:
            print(f"  Early stopping at epoch {epoch} (patience={PATIENCE})")
            break

    # 恢复最佳权重
    model.load_state_dict(best_state)
    model.to(DEVICE)

    # ── 5. 训练曲线 ──
    epochs_range = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs_range, history["train_loss"], label="Train Loss")
    ax1.plot(epochs_range, history["val_loss"], label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.set_title("Training & Validation Loss")
    ax2.plot(epochs_range, history["train_acc"], label="Train Accuracy")
    ax2.plot(epochs_range, history["val_acc"], label="Val Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.set_title("Training & Validation Accuracy")
    plt.tight_layout()
    curve_path = os.path.join(OUTPUT_DIR, "train_accuracy_loss.png")
    plt.savefig(curve_path, dpi=150)
    plt.close()
    print(f"训练曲线已保存: {curve_path}")

    # ── 6. 预测与混淆矩阵 ──
    pred_val = predict(model, val_loader, DEVICE)
    pred_test = predict(model, test_loader, DEVICE)
    acc_val = accuracy_score(y_val, pred_val)
    acc_test = accuracy_score(y_test, pred_test)
    print(f"\nVal Accuracy:  {acc_val:.4f}")
    print(f"Test Accuracy: {acc_test:.4f}")

    cm_val = confusion_matrix(y_val, pred_val, labels=np.arange(num_class))
    cm_test = confusion_matrix(y_test, pred_test, labels=np.arange(num_class))
    labels = le.classes_

    save_cm(cm_val,
            os.path.join(OUTPUT_DIR, "confusion_matrix_val.png"),
            "Validation Confusion Matrix", labels, num_class)
    save_cm(cm_test,
            os.path.join(OUTPUT_DIR, "confusion_matrix_test.png"),
            "Test Confusion Matrix", labels, num_class)
    np.savetxt(os.path.join(OUTPUT_DIR, "confusion_matrix_val.csv"),
               cm_val, delimiter=",", fmt="%d")
    np.savetxt(os.path.join(OUTPUT_DIR, "confusion_matrix_test.csv"),
               cm_test, delimiter=",", fmt="%d")
    print("混淆矩阵已保存: confusion_matrix_val.png/test.png, .csv")

    # ── 7. 特征重要性（基于梯度） ──
    # 用一个子集计算以节省内存
    n_subset = min(50000, len(X_train))
    idx = np.random.RandomState(42).choice(len(X_train), n_subset, replace=False)
    importance_df = compute_feature_importance(
        model, X_train[idx], y_train[idx], DEVICE, feature_cols
    )
    importance_df.to_csv(
        os.path.join(OUTPUT_DIR, "feature_importance.csv"), index=False
    )
    print("特征重要性已保存: feature_importance.csv")

    fig, ax = plt.subplots(
        figsize=(10, max(6, len(feature_cols) * 0.15))
    )
    top_n = min(50, len(importance_df))
    top = importance_df.head(top_n)
    ax.barh(range(len(top)),
            top["importance"].values[::-1],
            tick_label=top["feature"].values[::-1])
    ax.set_xlabel("Importance (mean |gradient|)")
    ax.set_title(f"Feature Importance (top {top_n})")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
    plt.close()
    print("特征重要性图已保存: feature_importance.png")

    # ── 8. 保存模型 ──
    save_dict = {
        "model_state_dict": model.state_dict(),
        "input_dim": input_dim,
        "num_classes": num_class,
        "hidden_dim": best_params["hidden_dim"],
        "num_blocks": best_params["num_blocks"],
        "dropout": best_params["dropout"],
        "best_params": best_params,
    }
    model_path = os.path.join(OUTPUT_DIR, "resnet_model.pt")
    torch.save(save_dict, model_path)
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.pkl"))
    pd.Series(le.classes_).to_csv(
        os.path.join(OUTPUT_DIR, "class_labels.csv"),
        index=False, header=False,
    )
    model_size_bytes = os.path.getsize(model_path)
    model_size_mb = model_size_bytes / (1024 * 1024)
    print("模型与类别标签已保存: resnet_model.pt, scaler.pkl, class_labels.csv")
    print(f"模型大小: {model_size_mb:.4f} MB ({model_size_bytes:,} bytes)")


if __name__ == "__main__":
    main()
