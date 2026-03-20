# -*- coding: utf-8 -*-
"""
Ensemble prediction + physical-filter classification + light-curve plots
for gaia_criteria sources.

Pipeline:
  1. Load 4 classifiers → predict on feature CSV
  2. Ensemble fusion → ensemble_pred + ensemble_prob_*
  3. Apply physical filters (from filter_analysis) → confirmed / candidate
  4. For each source: plot light curve (+ phase-folded if periodic),
     annotate title with filter results or key feature values.

Output structure:
  classification/<CLASS>/confirmed/<objectid>.png
  classification/<CLASS>/candidate/<objectid>.png
"""

# 必须在 numpy/scipy/astropy 导入前设置：避免 OpenBLAS 默认起 64/128 线程导致 pthread_create 失败
import os

_respect_threads = os.environ.get("ZTF_RESPECT_THREAD_ENV", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "y",
)
_blas_threads_s = os.environ.get("ZTF_BLAS_THREADS", "1").strip()
try:
    _blas_threads = max(1, int(float(_blas_threads_s)))
except (ValueError, TypeError):
    _blas_threads = 1

_thread_env_keys = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
for _k in _thread_env_keys:
    if _respect_threads:
        os.environ.setdefault(_k, str(_blas_threads))
    else:
        os.environ[_k] = str(_blas_threads)

# 关闭动态线程调整，避免多进程 + BLAS/OpenMP 嵌套并行时过度抢核
if _respect_threads:
    os.environ.setdefault("OMP_DYNAMIC", "FALSE")
    os.environ.setdefault("MKL_DYNAMIC", "FALSE")
else:
    os.environ["OMP_DYNAMIC"] = "FALSE"
    os.environ["MKL_DYNAMIC"] = "FALSE"

import importlib
import re
import shutil
import sys
import textwrap
import warnings
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    import astropy.units as u  # noqa: E402
    from astropy.coordinates import SkyCoord  # noqa: E402

    _HAS_ASTROPY_COORDS = True
except Exception:
    _HAS_ASTROPY_COORDS = False

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

_STATUSES = ("confirmed", "candidate", "ambiguous")

# 星表写盘开关（默认开启）
_WRITE_CATALOG = os.environ.get("ZTF_WRITE_CATALOG", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "y",
)

# ========================= paths（服务器写死）=========================
# 脚本路径：/data/ZTF_DR23_3/field000260/classify_and_plot.py
# 以下路径需在服务器上可访问；本地无 /data 时 path_index 会为空，refine 与画图将无光变。

# 模型目录
_MODELS = "/data/ZTF_models/"
if _MODELS not in sys.path:
    sys.path.insert(0, _MODELS)

# 0260 天区：特征表、输出目录、光变根目录
FEATURES_CSV = (
    "/data/ZTF_DR23_3/field000260/sources_features_multi_band_gaia_criteria_update.csv"
)
OUTPUT_DIR = "/data/ZTF_DR23_3/field000260/classification"
# 光变扫描：LIGHTCURVE_ROOT 下 ztf_000260_c16_q4_dr23 等子目录，再找其中的 *.csv
LIGHTCURVE_ROOT = "/data/ZTF_DR23_3/field000260"

# ensemble_predict 使用（与 models 同级）
_ZTF_MODELS = "/data/ZTF_models"
if os.path.isdir(_ZTF_MODELS) and _ZTF_MODELS not in sys.path:
    sys.path.insert(0, _ZTF_MODELS)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def _get_n_jobs():
    """
    并行进程数：默认用 3/4 CPU（满足“默认应用 3/4 CPU 资源”），可用环境变量覆盖：
      - ZTF_N_JOBS: 直接指定进程数
      - ZTF_CPU_FRACTION: 指定 CPU 比例（默认 0.75）
    """
    cpu = os.cpu_count() or 1
    override = os.environ.get("ZTF_N_JOBS", "").strip()
    if override:
        try:
            return max(1, int(override))
        except (ValueError, TypeError):
            pass
    frac_s = os.environ.get("ZTF_CPU_FRACTION", "0.75")
    try:
        frac = float(frac_s)
    except (ValueError, TypeError):
        frac = 0.75
    frac = min(max(frac, 0.1), 1.0)
    return max(1, int(cpu * frac))


# 画图/Refine 并行进程数（默认 3/4 CPU）
N_JOBS = _get_n_jobs()


def _build_path_index_from_root(lightcurve_root):
    """
    扫描 LIGHTCURVE_ROOT 下 ztf_000260_c16_q4_dr23 这类子目录，取其中的 *.csv，
    建立 (objectid, field, ccdid, qid) -> 绝对路径。
    objectid 来自 csv 文件名：stem.split("_")[0]，即文件名需为 <objectid>.csv 或 <objectid>_xxx.csv。
    """
    from pathlib import Path

    root = Path(lightcurve_root)
    if not root.is_dir():
        print(f"  [WARN] LIGHTCURVE_ROOT 不存在或非目录: {lightcurve_root}")
        return {}
    pat = re.compile(r"ztf_(\d+)_c(\d+)_q(\d+)_dr23", re.I)
    index = {}
    for p in root.iterdir():
        if not p.is_dir():
            continue
        m = pat.match(p.name)
        if not m:
            continue
        f, c, q = m.group(1), m.group(2), m.group(3)
        for csv_path in p.glob("*.csv"):
            try:
                objectid = csv_path.stem.split("_")[0]
            except Exception:
                continue
            key = (str(objectid), str(int(f)), str(int(c)), str(int(q)))
            if key not in index:
                index[key] = str(csv_path)
    return index


def _png_exists_any(output_dir, dir_name, objectid):
    """断点续传：不管上次落在 confirmed/candidate/ambiguous 哪个目录，只要已有 PNG 就跳过。"""
    for st in _STATUSES:
        p = os.path.join(output_dir, dir_name, st, f"{objectid}.png")
        if os.path.exists(p):
            return True, p
    return False, None


def _purge_classification_subdirs(output_dir):
    """
    清空 classification 根目录下的所有子目录（类别目录），保留根目录中的 csv/txt 文件。
    返回 (removed_dirs, removed_png)。
    """
    if not os.path.isdir(output_dir):
        return 0, 0
    removed_dirs = 0
    removed_png = 0
    for name in os.listdir(output_dir):
        p = os.path.join(output_dir, name)
        if not os.path.isdir(p):
            continue
        try:
            for root, _, files in os.walk(p):
                removed_png += sum(1 for f in files if f.endswith(".png"))
            shutil.rmtree(p)
            removed_dirs += 1
        except Exception:
            # 清理失败时继续，后续流程仍可运行
            pass
    return removed_dirs, removed_png


# ========================= constants =========================

BAND_COLORS = {"zg": "#2ca02c", "zr": "#d62728", "zi": "#9467bd"}
BAND_LABELS = {"zg": "g", "zr": "r", "zi": "i"}

# Schlafly & Finkbeiner (2011) 近似系数
R_G = 3.17
R_R = 2.31
E_GR_PER_EBV = R_G - R_R

PERIODIC_CLASSES = {
    "CEP",
    "DSCT|GDOR|SXPHE",
    "ECL",
    "ELL",
    "LPV",
    "RR",
    "RS",
    "SOLAR_LIKE",
}
AMBIGUOUS_MIN_PROB = 0.5
CONFIRMED_MIN_PROB = 0.6
try:
    # “有数据 band”判定阈值：默认按 >=10 个有效观测点。
    _BAND_MIN_OBS = max(1, int(os.environ.get("ZTF_BAND_MIN_OBS", "10")))
except (ValueError, TypeError):
    _BAND_MIN_OBS = 10

# ICRS -> Galactic (J2000) 常数（无 astropy 坐标时的后备）
_AG_DEG = 192.85948120653494
_DG_DEG = 27.12825118070422
_LNCP_DEG = 122.9319185680026
_DEG2RAD = np.pi / 180.0


def _icrs_to_galactic_b_numpy(ra_deg, dec_deg):
    """纯 numpy 计算银纬 b（deg）。"""
    if not (np.isfinite(ra_deg) and np.isfinite(dec_deg)):
        return np.nan
    ra = float(ra_deg) * _DEG2RAD
    dec = float(dec_deg) * _DEG2RAD
    ag = _AG_DEG * _DEG2RAD
    dg = _DG_DEG * _DEG2RAD
    lncp = _LNCP_DEG * _DEG2RAD

    sin_b = np.cos(dec) * np.cos(dg) * np.cos(ra - ag) + np.sin(dec) * np.sin(dg)
    sin_b = np.clip(sin_b, -1.0, 1.0)
    b_rad = np.arcsin(sin_b)
    _ = lncp  # keep constants explicit for consistency
    return float(np.degrees(b_rad))


def _get_b_from_radec(ra_deg, dec_deg):
    """优先 astropy 计算 b，失败时回退 numpy 实现。"""
    if not (np.isfinite(ra_deg) and np.isfinite(dec_deg)):
        return np.nan
    if _HAS_ASTROPY_COORDS:
        try:
            c = SkyCoord(ra=float(ra_deg) * u.deg, dec=float(dec_deg) * u.deg, frame="icrs")
            return float(c.galactic.b.deg)
        except Exception:
            pass
    return _icrs_to_galactic_b_numpy(ra_deg, dec_deg)


def _parse_radec_from_lc_filename(lc_path):
    """
    从 ZTF 光变文件名中解析 ra/dec：
    .../<objectid>_..._<ra>_<dec>_xxx.csv
    """
    try:
        stem = Path(lc_path).stem
        parts = stem.split("_")
        if len(parts) < 5:
            return np.nan, np.nan
        ra = float(parts[-3])
        dec = float(parts[-2])
        return ra, dec
    except Exception:
        return np.nan, np.nan


def _stetson_j(mag_array, magerr_array):
    """Stetson J，公式与特征提取脚本保持一致。"""
    mag = np.asarray(mag_array, dtype=float)
    magerr = np.asarray(magerr_array, dtype=float)
    valid = np.isfinite(mag) & np.isfinite(magerr) & (magerr > 0)
    mag = mag[valid]
    magerr = magerr[valid]
    n = len(mag)
    if n < 2:
        return np.nan
    w = 1.0 / (magerr**2)
    wmean = np.sum(w * mag) / np.sum(w)
    delta = np.sqrt(n / (n - 1.0)) * (mag - wmean) / magerr
    if n < 1000:
        total = 0.0
        count = 0
        for i in range(n):
            for j in range(i + 1, n):
                p = delta[i] * delta[j]
                total += np.sign(p) * np.sqrt(np.abs(p))
                count += 1
        return total / count if count > 0 else np.nan
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    products = (delta[:, np.newaxis] * delta[np.newaxis, :])[mask]
    return np.nanmean(np.sign(products) * np.sqrt(np.abs(products)))


def _calc_abbe(time_array, mag_array):
    """Gaia 风格 Abbe：mean(|Δm|) / std(m)。"""
    t = np.asarray(time_array, dtype=float)
    m = np.asarray(mag_array, dtype=float)
    valid = np.isfinite(t) & np.isfinite(m)
    t = t[valid]
    m = m[valid]
    if len(m) < 2:
        return np.nan
    order = np.argsort(t)
    m = m[order]
    denom = np.std(m)
    if denom <= 0:
        return np.nan
    return float(np.mean(np.abs(np.diff(m))) / denom)


def _calc_sfi(time_array, mag_array):
    """结构函数指数 SFI（与 extract_features_multi_band.py 同口径）。"""
    t = np.asarray(time_array, dtype=float)
    m = np.asarray(mag_array, dtype=float)
    valid = np.isfinite(t) & np.isfinite(m)
    t = t[valid]
    m = m[valid]
    if len(m) < 4:
        return np.nan

    max_pts = 250
    if len(t) > max_pts:
        idx = np.linspace(0, len(t) - 1, max_pts, dtype=int)
        t = t[idx]
        m = m[idx]

    tau = []
    dm2 = []
    n = len(t)
    for i in range(n):
        for j in range(i + 1, n):
            dt = abs(t[i] - t[j])
            if dt <= 0:
                continue
            tau.append(dt)
            dm2.append((m[i] - m[j]) ** 2)
    if len(tau) < 10:
        return np.nan

    tau = np.asarray(tau, dtype=float)
    dm2 = np.asarray(dm2, dtype=float)
    bin_edges = np.array([1, 3, 10, 30, 100, 300, 1000], dtype=float)
    log_tau = []
    log_sf = []
    for k in range(len(bin_edges) - 1):
        lo, hi = bin_edges[k], bin_edges[k + 1]
        mask = (tau >= lo) & (tau < hi)
        if np.sum(mask) < 5:
            continue
        sf = np.median(dm2[mask])
        if sf <= 0:
            continue
        log_tau.append(np.log10(np.sqrt(lo * hi)))
        log_sf.append(np.log10(sf))
    if len(log_tau) < 2:
        return np.nan
    slope, _ = np.polyfit(np.asarray(log_tau), np.asarray(log_sf), 1)
    return float(slope)


def _normalize_class_token(tok):
    """把环境变量里的类别别名统一到 ensemble_pred 名称。"""
    if tok is None:
        return []
    t = str(tok).strip().upper()
    if not t:
        return []

    if t in ("DSCT", "DSCT_GDOR_SXPHE", "DSCTGDORSXPHE"):
        return ["DSCT|GDOR|SXPHE"]
    if t in ("CEPECL", "CEP+ECL", "CEP&ECL", "CEP_ECL"):
        return ["CEP", "ECL"]

    candidates = {
        "CEP": "CEP",
        "CV": "CV",
        "DSCT|GDOR|SXPHE": "DSCT|GDOR|SXPHE",
        "ECL": "ECL",
        "ELL": "ELL",
        "LPV": "LPV",
        "RR": "RR",
        "RS": "RS",
        "SOLAR_LIKE": "SOLAR_LIKE",
        "AGN": "AGN",
        "S": "S",
        "YSO": "YSO",
    }
    if t in candidates:
        return [candidates[t]]
    return []


def _parse_class_env_set(env_name):
    """
    解析类别集合环境变量，支持逗号/分号/空格分隔：
      - ZTF_INCLUDE_CLASSES
      - ZTF_EXCLUDE_CLASSES
    示例：RR,DSCT,CEPECL
    """
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return set()
    parts = [p for p in re.split(r"[,\s;]+", raw) if p.strip()]
    out = set()
    for p in parts:
        for c in _normalize_class_token(p):
            out.add(c)
    return out


PRED_TO_FILTER_CLS = {
    "AGN": "AGN",
    "CEP": "CEP",
    "CV": "CV",
    "DSCT|GDOR|SXPHE": "DSCT",
    "ECL": "ECL",
    "LPV": "LPV",
    "RR": "RR",
    "RS": "RS",
    "S": "S",
    "SOLAR_LIKE": "SOLAR_LIKE",
    "YSO": "YSO",
}


# ========================= filter logic (inlined from analysis/filter_analysis) ===

CLASS_CFG = {
    "AGN": {"label": "AGN", "prob": "ensemble_prob_AGN"},
    "CEP": {"label": "CEP", "prob": "ensemble_prob_CEP"},
    "CV": {"label": "CV", "prob": "ensemble_prob_CV"},
    "DSCT": {"label": "DSCT|GDOR|SXPHE", "prob": "ensemble_prob_DSCT|GDOR|SXPHE"},
    "ECL": {"label": "ECL", "prob": "ensemble_prob_ECL"},
    "LPV": {"label": "LPV", "prob": "ensemble_prob_LPV"},
    "RR": {"label": "RR", "prob": "ensemble_prob_RR"},
    "RS": {"label": "RS", "prob": "ensemble_prob_RS"},
    "S": {"label": "S", "prob": "ensemble_prob_S"},
    "SOLAR_LIKE": {"label": "SOLAR_LIKE", "prob": "ensemble_prob_SOLAR_LIKE"},
    "YSO": {"label": "YSO", "prob": "ensemble_prob_YSO"},
}


def add_fvar(df):
    """计算 g 波段分数变率 F_var ≈ 1.086 * sqrt(σ²_mag − <σ_err>²)。"""
    if "std_mag_zg" not in df.columns:
        return df
    df = df.copy()
    var_mag = df["std_mag_zg"].values ** 2
    if "mean_magerr_zg" in df.columns:
        sig2 = df["mean_magerr_zg"].fillna(0).values ** 2
        df["fractional_variability_g"] = 1.086 * np.sqrt(np.maximum(0, var_mag - sig2))
    else:
        df["fractional_variability_g"] = df["std_mag_zg"] / 1.086
    return df


def add_amplitude_ratio_features(df):
    """新增振幅比特征：amplitude_zg / amplitude_zr。"""
    if "amplitude_zg" not in df.columns or "amplitude_zr" not in df.columns:
        return df
    df = df.copy()
    df["amplitude_ratio_zg_zr"] = np.nan
    valid = (
        df["amplitude_zg"].notna()
        & df["amplitude_zr"].notna()
        & (pd.to_numeric(df["amplitude_zr"], errors="coerce") > 0)
    )
    if np.any(valid.to_numpy()):
        amp_g = pd.to_numeric(df.loc[valid, "amplitude_zg"], errors="coerce")
        amp_r = pd.to_numeric(df.loc[valid, "amplitude_zr"], errors="coerce")
        ratio = amp_g.to_numpy(dtype=float) / amp_r.to_numpy(dtype=float)
        df.loc[valid, "amplitude_ratio_zg_zr"] = ratio
    return df


def _fallback_ebv_from_lb(l_deg, b_deg):
    """最简单的 2D 消光近似：仅依赖银河纬度 b 的 cosecant law。"""
    b_arr = np.asarray(b_deg, dtype=float)
    ebv = np.full(b_arr.shape, np.nan, dtype=float)
    valid = np.isfinite(b_arr)
    if not np.any(valid):
        return ebv
    b_abs = np.clip(np.abs(b_arr[valid]), 1e-3, 90.0)
    sin_b = np.sin(np.deg2rad(b_abs))
    a_v = np.zeros_like(b_abs)
    low_lat_mask = b_abs < 50.0
    a_v[low_lat_mask] = 0.165 * (
        1.0 / np.maximum(sin_b[low_lat_mask], 1e-4) - 1.0
    )
    ebv[valid] = np.clip(a_v / 3.1, 0.0, None)
    return ebv


def _build_ebv_estimator():
    """优先使用银河坐标 (l, b) 的 SFD 2D；失败则退回简单 2D 近似。"""
    try:
        from dustmaps.sfd import SFDQuery

        query = SFDQuery()

        def _estimate_with_sfd(l_deg, b_deg):
            l_arr = np.asarray(l_deg, dtype=float)
            b_arr = np.asarray(b_deg, dtype=float)
            ebv = np.full(l_arr.shape, np.nan, dtype=float)
            valid = np.isfinite(l_arr) & np.isfinite(b_arr)
            if not np.any(valid):
                return ebv
            if not _HAS_ASTROPY_COORDS:
                raise RuntimeError("astropy 坐标不可用")
            coords = SkyCoord(
                l=l_arr[valid] * u.deg,
                b=b_arr[valid] * u.deg,
                frame="galactic",
            )
            ebv[valid] = np.clip(
                np.asarray(query(coords), dtype=float),
                0.0,
                None,
            )
            return ebv

        print("  g-r 卡控消光: dustmaps SFD 2D（银经 l / 银纬 b）")
        return _estimate_with_sfd, "SFD_2D"
    except Exception as exc:  # noqa: BLE001
        print(f"  g-r 卡控消光: 简化 2D 近似（原因: {exc}）")
        return _fallback_ebv_from_lb, "Simple2D_b"


def apply_dereddened_gr_for_filters(df):
    """
    用银河坐标 l/b 估计 2D E(B-V)，并把筛选使用的 color_zg_zr
    替换为去消光后的 g-r0。
    """
    if "color_zg_zr" not in df.columns:
        return df

    df = df.copy()
    df["color_zg_zr_obs"] = df["color_zg_zr"]
    df["ebv_2d"] = np.nan
    df["color_zg_zr_dered"] = np.nan
    df["color_zg_zr"] = np.nan

    if "l" not in df.columns or "b" not in df.columns:
        print("  缺少 l/b，g-r 条件将按缺失处理")
        return df

    valid = (
        df["color_zg_zr_obs"].notna()
        & df["l"].notna()
        & df["b"].notna()
    )
    if not np.any(valid.to_numpy()):
        print("  无可用于去消光的 g-r + l/b 数据，g-r 条件将按缺失处理")
        return df

    estimator, ebv_method = _build_ebv_estimator()
    ebv = estimator(
        df.loc[valid, "l"].to_numpy(dtype=float),
        df.loc[valid, "b"].to_numpy(dtype=float),
    )
    gr0 = (
        df.loc[valid, "color_zg_zr_obs"].to_numpy(dtype=float)
        - E_GR_PER_EBV * ebv
    )
    df.loc[valid, "ebv_2d"] = ebv
    df.loc[valid, "color_zg_zr_dered"] = gr0
    df.loc[valid, "color_zg_zr"] = gr0
    print(f"  g-r 去消光完成: {int(valid.sum())} rows, method={ebv_method}")
    return df


def _build_filters(cls, prob):
    """返回 [(filter_name, conditions | 'yso_exc'), ...]。conditions: [(col, op, v1 [,v2]), ...]。"""
    if cls == "CEP":
        return [
            ("P(CEP) > 0.5", [(prob, ">", 0.5)]),
            (
                "FAP < 1e-3 (any band)",
                [
                    ("fap_1_zg", "<", 1e-3),
                    ("fap_1_zr", "<", 1e-3),
                    ("fap_1_zi", "<", 1e-3),
                ],
            ),
        ]
    if cls == "AGN":
        return [
            ("P(AGN) > 0.7", [(prob, ">", 0.7)]),
            (
                "Stetson J (g>0.00 | r>0.03 | i>0.01)",
                [
                    ("j_mag_zg", ">", 0.00),
                    ("j_mag_zr", ">", 0.03),
                    ("j_mag_zi", ">", 0.01),
                ],
            ),
            ("g-r in -0.2~0.8", [("color_zg_zr", "range", -0.2, 0.8)]),
            (
                "Abbe (g<0.895 | r<0.921 | i<1.006)",
                [
                    ("abbe_zg", "<", 0.8946),
                    ("abbe_zr", "<", 0.9207),
                    ("abbe_zi", "<", 1.0056),
                ],
            ),
            (
                "SFI (g>0.118 | r>0.084 | i>0.093)",
                [
                    ("sfi_zg", ">", 0.1183),
                    ("sfi_zr", ">", 0.0838),
                    ("sfi_zi", ">", 0.0925),
                ],
            ),
            (
                "Amplitude ratio zg/zr < 2",
                [("amplitude_ratio_zg_zr", "<", 2.0)],
            ),
            ("|b| > 22.25", [("b", "abs>", 22.2535)]),
            ("F_var(g) > 0.087", [("fractional_variability_g", ">", 0.0871)]),
        ]
    if cls == "CV":
        return [
            ("P(CV) > 0.5", [(prob, ">", 0.5)]),
            ("g-r in -1~1", [("color_zg_zr", "range", -1.0, 1.0)]),
        ]
    if cls == "DSCT":
        return [
            ("P(DSCT) > 0.5", [(prob, ">", 0.5)]),
            (
                "FAP < 1e-3 (any band)",
                [
                    ("fap_1_zg", "<", 1e-3),
                    ("fap_1_zr", "<", 1e-3),
                    ("fap_1_zi", "<", 1e-3),
                ],
            ),
            (
                "Period (g<0.699 | r<0.3)",
                [("period_1_zg", "<", 0.6988), ("period_1_zr", "<", 0.3)],
            ),
            (
                "Amplitude < 0.2 (any band)",
                [
                    ("amplitude_zg", "<", 0.2),
                    ("amplitude_zr", "<", 0.2),
                    ("amplitude_zi", "<", 0.2),
                ],
            ),
            (
                "Amplitude ratio zg/zr in 0.5~1.9",
                [("amplitude_ratio_zg_zr", "range", 0.5, 1.9)],
            ),
            ("g-r < 0.5", [("color_zg_zr", "<", 0.5)]),
            (
                "Stetson J (g<0.003 | r<0.005 | i<-0.003)",
                [
                    ("j_mag_zg", "<", 0.0034),
                    ("j_mag_zr", "<", 0.0046),
                    ("j_mag_zi", "<", -0.0031),
                ],
            ),
            (
                "Abbe (g>0.941 | r>0.903 | i>1.042)",
                [
                    ("abbe_zg", ">", 0.9405),
                    ("abbe_zr", ">", 0.9027),
                    ("abbe_zi", ">", 1.0416),
                ],
            ),
            (
                "SFI (g<0.091 | r<0.083 | i<0.067)",
                [
                    ("sfi_zg", "<", 0.0910),
                    ("sfi_zr", "<", 0.0834),
                    ("sfi_zi", "<", 0.0668),
                ],
            ),
            ("R21 (precise) in 0.1~0.3", [("R21_precise", "range", 0.1, 0.3)]),
            ("R²_adj (precise) > 0.4", [("R2_adj_precise", ">", 0.4)]),
        ]
    if cls == "ECL":
        return [
            (
                "FAP < 1e-3 (any band)",
                [
                    ("fap_1_zg", "<", 1e-3),
                    ("fap_1_zr", "<", 1e-3),
                    ("fap_1_zi", "<", 1e-3),
                ],
            ),
            ("g-r in -1~1.4", [("color_zg_zr", "range", -1.0, 1.4)]),
            (
                "Abbe (g:0.4~1.6 | r:0.4~1.5 | i:0.5~1.6)",
                [
                    ("abbe_zg", "range", 0.4, 1.6),
                    ("abbe_zr", "range", 0.4, 1.5),
                    ("abbe_zi", "range", 0.5, 1.6),
                ],
            ),
            (
                "|Stetson J| < 0.2 (all bands)",
                [
                    ("j_mag_zg", "abs<", 0.2),
                    ("j_mag_zr", "abs<", 0.2),
                    ("j_mag_zi", "abs<", 0.2),
                ],
            ),
            (
                "|SFI| < 0.2 (all bands)",
                [
                    ("sfi_zg", "abs<", 0.2),
                    ("sfi_zr", "abs<", 0.2),
                    ("sfi_zi", "abs<", 0.2),
                ],
            ),
            ("phi12 (precise) in -2~2", [("phi12_precise", "range", -2, 2)]),
        ]
    if cls == "LPV":
        return [
            (
                "FAP < 1e-3 (any band)",
                [
                    ("fap_1_zg", "<", 1e-3),
                    ("fap_1_zr", "<", 1e-3),
                    ("fap_1_zi", "<", 1e-3),
                ],
            ),
            (
                "Amplitude > 0.1 (any band)",
                [
                    ("amplitude_zg", ">", 0.1),
                    ("amplitude_zr", ">", 0.1),
                    ("amplitude_zi", ">", 0.1),
                ],
            ),
            (
                "Period > 35 (any band)",
                [
                    ("period_1_zg", ">", 35),
                    ("period_1_zr", ">", 35),
                    ("period_1_zi", ">", 35),
                ],
            ),
            ("g-r > -1", [("color_zg_zr", ">", -1.0)]),
            ("R²_adj (precise) > 0.4", [("R2_adj_precise", ">", 0.4)]),
        ]
    if cls == "RR":
        return [
            ("P(RR) > 0.5", [(prob, ">", 0.5)]),
            (
                "FAP < 1e-3 (any band)",
                [
                    ("fap_1_zg", "<", 1e-3),
                    ("fap_1_zr", "<", 1e-3),
                    ("fap_1_zi", "<", 1e-3),
                ],
            ),
            (
                "Amplitude (g:0.2~1.82 | r:0.15~1.4)",
                [
                    ("amplitude_zg", "range", 0.2, 1.82),
                    ("amplitude_zr", "range", 0.15, 1.4),
                ],
            ),
            (
                "Amplitude ratio zg/zr in 0.7~1.8",
                [("amplitude_ratio_zg_zr", "range", 0.7, 1.8)],
            ),
            (
                "Period in 0.2~1 (any band)",
                [
                    ("period_1_zg", "range", 0.2, 1),
                    ("period_1_zr", "range", 0.2, 1),
                    ("period_1_zi", "range", 0.2, 1),
                ],
            ),
            ("g-r in -0.2~0.8", [("color_zg_zr", "range", -0.2, 0.8)]),
            (
                "|Stetson J| < 0.5 (any band)",
                [
                    ("j_mag_zg", "abs<", 0.5),
                    ("j_mag_zr", "abs<", 0.5),
                    ("j_mag_zi", "abs<", 0.5),
                ],
            ),
            (
                "Abbe (g:0.7~1.3 | r:0.7~1.2 | i:0.9~1.3)",
                [
                    ("abbe_zg", "range", 0.7, 1.3),
                    ("abbe_zr", "range", 0.7, 1.2),
                    ("abbe_zi", "range", 0.9, 1.3),
                ],
            ),
            ("phi21 (precise) in 1~4", [("phi21_precise", "range", 1, 4)]),
        ]
    if cls == "RS":
        return [
            ("P(RS) > 0.5", [(prob, ">", 0.5)]),
            (
                "FAP < 1e-3 (any band)",
                [
                    ("fap_1_zg", "<", 1e-3),
                    ("fap_1_zr", "<", 1e-3),
                    ("fap_1_zi", "<", 1e-3),
                ],
            ),
            (
                "Amplitude (g:0.05~0.5 | r:0.05~0.4 | i:0.05~0.3)",
                [
                    ("amplitude_zg", "range", 0.05, 0.5),
                    ("amplitude_zr", "range", 0.05, 0.4),
                    ("amplitude_zi", "range", 0.05, 0.3),
                ],
            ),
            (
                "Period in 0.5~100 (any band)",
                [
                    ("period_1_zg", "range", 0.5, 100),
                    ("period_1_zr", "range", 0.5, 100),
                    ("period_1_zi", "range", 0.5, 100),
                ],
            ),
            ("g-r in -1~1.2", [("color_zg_zr", "range", -1.0, 1.2)]),
            (
                "|Stetson J| < 0.2 (any band)",
                [
                    ("j_mag_zg", "abs<", 0.2),
                    ("j_mag_zr", "abs<", 0.2),
                    ("j_mag_zi", "abs<", 0.2),
                ],
            ),
            (
                "Abbe (g:0.7~1.1 | r:0.6~1.0 | i:0.8~1.2)",
                [
                    ("abbe_zg", "range", 0.7, 1.1),
                    ("abbe_zr", "range", 0.6, 1.0),
                    ("abbe_zi", "range", 0.8, 1.2),
                ],
            ),
            ("R²_adj (precise) > 0.4", [("R2_adj_precise", ">", 0.4)]),
        ]
    if cls == "SOLAR_LIKE":
        return [
            ("P(SOLAR_LIKE) > 0.5", [(prob, ">", 0.5)]),
            (
                "FAP < 1e-5 (any band)",
                [
                    ("fap_1_zg", "<", 1e-5),
                    ("fap_1_zr", "<", 1e-5),
                    ("fap_1_zi", "<", 1e-5),
                ],
            ),
            (
                "Amplitude < 0.2 (any band)",
                [
                    ("amplitude_zg", "<", 0.2),
                    ("amplitude_zr", "<", 0.2),
                    ("amplitude_zi", "<", 0.2),
                ],
            ),
            (
                "Period in 0~50 (any band)",
                [
                    ("period_1_zg", "range", 0, 50),
                    ("period_1_zr", "range", 0, 50),
                    ("period_1_zi", "range", 0, 50),
                ],
            ),
            ("g-r in -1~1.6", [("color_zg_zr", "range", -1.0, 1.6)]),
            (
                "|Stetson J| < 0.1 (any band)",
                [
                    ("j_mag_zg", "abs<", 0.1),
                    ("j_mag_zr", "abs<", 0.1),
                    ("j_mag_zi", "abs<", 0.1),
                ],
            ),
            (
                "Abbe (g:0.7~1.2 | r:0.75~1.2 | i:0.8~1.3)",
                [
                    ("abbe_zg", "range", 0.7, 1.2),
                    ("abbe_zr", "range", 0.75, 1.2),
                    ("abbe_zi", "range", 0.8, 1.3),
                ],
            ),
        ]
    if cls == "YSO":
        return [
            (
                "Period in 0.1~100 (any band)",
                [
                    ("period_1_zg", "range", 0.1, 100),
                    ("period_1_zr", "range", 0.1, 100),
                    ("period_1_zi", "range", 0.1, 100),
                ],
            ),
            ("g-r > -1", [("color_zg_zr", ">", -1.0)]),
            ("Excl FAP<1e-3 unless P~1d/~30d", "yso_exc"),
        ]
    return []


# ========================= precise period (inlined, no external period_test) ===

from scipy.signal import find_peaks  # noqa: E402

try:
    from astropy.timeseries import LombScargle as _LombScargle
except (ImportError, AttributeError):
    _LombScargle = None

_FREQ_STEP = 0.0001
_P_MIN = 0.025
_CADENCE_PERIODS = [0.5, 1.0, 2.0, 3.0, 30.0, 120.0, 180.0, 360.0]
# 服务器上若 astropy 版本不同导致 FAP 偏大，可设环境变量 ZTF_FAP_THRESHOLD=0.01 放宽
try:
    _FAP_THRESHOLD = float(os.environ.get("ZTF_FAP_THRESHOLD", "0.001"))
except (ValueError, TypeError):
    _FAP_THRESHOLD = 0.001

# 限制 Lomb-Scargle 频率网格点数，避免极端长基线/高 Nyquist 导致单个源跑几天
try:
    _MAX_FREQ_STEPS = int(os.environ.get("ZTF_MAX_FREQ_STEPS", "2000000"))
except (ValueError, TypeError):
    _MAX_FREQ_STEPS = 2000000

# 长周期采用“按周期步长”的稀疏网格（用户要求）
try:
    _P_STEP_GT10 = float(os.environ.get("ZTF_P_STEP_GT10", "0.05"))
except (ValueError, TypeError):
    _P_STEP_GT10 = 0.05
try:
    _P_STEP_GT50 = float(os.environ.get("ZTF_P_STEP_GT50", "0.1"))
except (ValueError, TypeError):
    _P_STEP_GT50 = 0.1
_P_BREAK_1 = 10.0
_P_BREAK_2 = 50.0
_ECLIPSING_CLASSES = ("ECL", "EA", "EW", "RSCVN")
_N_HALVES_BINS = 20
_HALVES_MEAN_CLOSE_FACTOR = 3.0


def _fwhm_count(freq, power, peak_idx):
    half_max = power[peak_idx] / 2.0
    left = peak_idx
    while left > 0 and power[left] > half_max:
        left -= 1
    right = peak_idx
    while right < len(power) - 1 and power[right] > half_max:
        right += 1
    return right - left


def _lomb_scargle_search(t, mag, magerr=None):
    order = np.argsort(t)
    t = t[order]
    mag = mag[order]
    if magerr is not None:
        magerr = magerr[order]
    baseline = np.ptp(t)
    if baseline <= 0 or len(t) < 10:
        return None
    dt_sorted = np.diff(t)
    dt_sorted = dt_sorted[dt_sorted > 0]
    if len(dt_sorted) == 0:
        return None
    dt_med = np.median(dt_sorted)
    if dt_med <= 0:
        dt_med = 0.5
    f_nyq = 0.5 / dt_med
    f_max = max(2.0 * f_nyq, 1.0 / _P_MIN)
    f_min = 2.0 / baseline
    if f_max <= f_min:
        return None

    # 频率网格：短周期段用等频率步长；长周期段用按周期步长的稀疏取样（P>10:0.05d, P>50:0.1d）
    # 这样能显著减少长周期端的采样点数，避免长尾源卡住数天。
    p_min = 1.0 / f_max
    p_max = 1.0 / f_min
    if not (np.isfinite(p_min) and np.isfinite(p_max) and p_max > p_min > 0):
        return None

    # 1) 短周期（P <= 10d）：等频率步长（不做点数上限/自适应加粗）
    f_break_1 = 1.0 / _P_BREAK_1
    f_hi_min = max(f_min, f_break_1)
    if f_max <= f_hi_min:
        freq_hi = np.array([], dtype=float)
    else:
        freq_hi = np.arange(f_hi_min, f_max, _FREQ_STEP)

    # 2) 中/长周期：按周期步长构造 period 网格，再转为频率数组
    p_start_mid = max(_P_BREAK_1, p_min)
    p_end_mid = min(_P_BREAK_2, p_max)
    if p_end_mid > p_start_mid and _P_STEP_GT10 > 0:
        periods_mid = np.arange(
            p_start_mid, p_end_mid + 0.5 * _P_STEP_GT10, _P_STEP_GT10
        )
        freq_mid = 1.0 / periods_mid
    else:
        freq_mid = np.array([], dtype=float)

    p_start_long = max(_P_BREAK_2, p_min)
    if p_max > p_start_long and _P_STEP_GT50 > 0:
        periods_long = np.arange(p_start_long, p_max + 0.5 * _P_STEP_GT50, _P_STEP_GT50)
        freq_long = 1.0 / periods_long
    else:
        freq_long = np.array([], dtype=float)

    freq = np.concatenate([freq_hi, freq_mid, freq_long])
    if freq.size == 0:
        return None
    freq = np.unique(freq[np.isfinite(freq) & (freq > 0)])
    freq.sort()
    if _MAX_FREQ_STEPS > 0 and len(freq) > _MAX_FREQ_STEPS:
        # 频率点数上限保护：均匀抽稀，避免极端源把单任务拖到很长
        pick = np.linspace(0, len(freq) - 1, _MAX_FREQ_STEPS, dtype=int)
        freq = np.unique(freq[pick])
    if len(freq) < 20:
        return None
    if _LombScargle is None:
        return None
    ls = _LombScargle(t, mag, dy=magerr)
    power = ls.power(freq)
    mean_pwr = np.mean(power)
    mask = np.ones(len(freq), dtype=bool)
    for pc in _CADENCE_PERIODS:
        fc = 1.0 / pc
        half_w = max(0.015 / pc, 0.005)
        mask &= np.abs(freq - fc) > half_w
    freq_m = freq[mask]
    power_m = power[mask]
    if len(freq_m) == 0:
        freq_m, power_m = freq, power
    peak_idx, _ = find_peaks(
        power_m,
        height=0.05 * np.max(power_m),
        # 网格非均匀时，用最小 Δf 估计峰间距；过小则退化为 1
        distance=max(
            1,
            int(
                0.001
                / max(
                    float(np.min(np.diff(freq_m))) if len(freq_m) > 1 else _FREQ_STEP,
                    1e-12,
                )
            ),
        ),
    )
    if len(peak_idx) == 0:
        peak_idx = np.array([np.argmax(power_m)])
    sorted_peaks = peak_idx[np.argsort(-power_m[peak_idx])]
    n_cand = min(10, len(sorted_peaks))
    candidates = []
    for idx in sorted_peaks[:n_cand]:
        pf = freq_m[idx]
        pp = float(power_m[idx])
        try:
            fap_val = float(
                ls.false_alarm_probability(
                    pp,
                    method="baluev",
                    minimum_frequency=f_min,
                    maximum_frequency=f_max,
                )
            )
            if not np.isfinite(fap_val):
                fap_val = 1.0
        except Exception:
            fap_val = 1.0
        candidates.append(
            {
                "period": 1.0 / pf,
                "freq": pf,
                "power": pp,
                "fap": fap_val,
                "fwhm": _fwhm_count(freq_m, power_m, idx),
            }
        )
    return {
        "frequency": freq,
        "power": power,
        "freq_masked": freq_m,
        "power_masked": power_m,
        "candidates": candidates,
        "mean_power": float(mean_pwr),
        "f_min": f_min,
        "f_max": f_max,
        "ls": ls,
    }


def _fourier_fit(t, mag, magerr, period, n_harm=4):
    if period <= 0 or len(t) < 2 * n_harm + 2:
        return None
    phase = 2.0 * np.pi * t / period
    n = len(t)
    p = 2 * n_harm + 1
    X = np.ones((n, p))
    for k in range(1, n_harm + 1):
        X[:, 2 * k - 1] = np.sin(k * phase)
        X[:, 2 * k] = np.cos(k * phase)
    if magerr is not None and len(magerr) == n:
        w = 1.0 / np.maximum(magerr, 1e-6) ** 2
    else:
        w = np.ones(n)
    W = np.diag(w)
    try:
        XtW = X.T @ W
        coeffs = np.linalg.solve(XtW @ X, XtW @ mag)
    except np.linalg.LinAlgError:
        return None
    fitted = X @ coeffs
    residuals = mag - fitted
    ss_res = np.sum(w * residuals**2)
    ss_tot = np.sum(w * (mag - np.average(mag, weights=w)) ** 2)
    if ss_tot == 0:
        return None
    r2 = 1.0 - ss_res / ss_tot
    r2_adj = 1.0 - (1.0 - r2) * (n - 1) / max(n - p - 1, 1)
    f_bar = np.mean(mag)
    sst = np.sum((mag - f_bar) ** 2)
    sse = np.sum((mag - fitted) ** 2)
    if sst > 0 and n > p + 1:
        r2_adj_paper = 1.0 - (sse / (n - p - 1)) / (sst / (n - 1))
    else:
        r2_adj_paper = np.nan
    amplitudes = []
    phases = []
    for k in range(1, n_harm + 1):
        ak = coeffs[2 * k - 1]
        bk = coeffs[2 * k]
        A = np.sqrt(ak**2 + bk**2)
        phi = np.arctan2(ak, bk)
        amplitudes.append(A)
        phases.append(phi)
    phi21 = np.nan
    phi12 = np.nan
    R21 = np.nan
    if n_harm >= 2:
        raw21 = phases[1] - 2.0 * phases[0]
        phi21 = (raw21 + np.pi) % (2.0 * np.pi) - np.pi
        raw12 = phases[0] - 2.0 * phases[1]
        phi12 = (raw12 + np.pi) % (2.0 * np.pi) - np.pi
        if amplitudes[0] > 0:
            R21 = amplitudes[1] / amplitudes[0]
    return {
        "r_squared": r2,
        "r_squared_adj": r2_adj,
        "R2_adj": r2_adj_paper,
        "phi21": phi21,
        "phi12": phi12,
        "R21": R21,
        "amplitudes": amplitudes,
        "phases": phases,
        "coeffs": coeffs,
        "fitted": fitted,
        "residuals": residuals,
    }


def _expand_with_alias_candidates(period, f_min, f_max, freq_arr, power_arr):
    out = []
    f0 = 1.0 / period
    for pc in _CADENCE_PERIODS:
        fc = 1.0 / pc
        for sign in [1, -1]:
            f_alt = abs(f0 + sign * fc)
            if f_min < f_alt < f_max and f_alt > 0:
                idx = np.argmin(np.abs(freq_arr - f_alt))
                out.append((1.0 / f_alt, float(power_arr[idx])))
    return out


def _get_all_valid_candidates(ls_res, t, mag, magerr):
    freq_arr = ls_res["frequency"]
    power_arr = ls_res["power"]
    f_min, f_max = ls_res["f_min"], ls_res["f_max"]
    out = []
    for cand in ls_res["candidates"]:
        p0 = cand["period"]
        is_cadence = any(abs(p0 - pc) / pc < 0.03 for pc in _CADENCE_PERIODS)
        if is_cadence:
            continue
        pool = [(p0, cand["power"])]
        pool += _expand_with_alias_candidates(p0, f_min, f_max, freq_arr, power_arr)
        best_r2, best_p, best_ff = -999, p0, None
        for p_try, _ in pool:
            if p_try <= 0:
                continue
            ff = _fourier_fit(t, mag, magerr, p_try)
            if ff and ff["r_squared"] > best_r2:
                best_r2 = ff["r_squared"]
                best_p = p_try
                best_ff = ff
        if best_ff is None:
            continue
        near_alias = any(abs(best_p - pc) / pc < 0.03 for pc in _CADENCE_PERIODS)
        if near_alias and best_r2 < 0.8:
            continue
        r2_adj = best_ff.get("R2_adj", np.nan)
        out.append(
            {
                "period": best_p,
                "fap": cand["fap"],
                "power": cand["power"],
                "r2": best_r2,
                "r2_adj": r2_adj,
                "phi21": best_ff["phi21"],
                "phi12": best_ff["phi12"],
                "R21": best_ff["R21"],
                "fwhm": cand["fwhm"],
            }
        )
    return out


def _select_with_phi21_check(cands_g, cands_r, phi_tol=0.2):
    for cg in cands_g[:5]:
        for cr in cands_r[:5]:
            pg = cg["phi21"]
            pr = cr["phi21"]
            if not (np.isfinite(pg) and np.isfinite(pr)):
                continue
            dp = abs(pr - pg)
            dp = min(dp, 2 * np.pi - dp)
            if dp <= phi_tol:
                return cg if cg["r2"] >= cr["r2"] else cr
    return None


def _phase_fold_halves_fourier_residual(
    t, mag, period_2p, n_harm=2, n_bins=20, mean_close_factor=2.0
):
    """
    先用 2P 相位折叠：
    1) 前半段拟合二阶傅里叶，并用前半段各 bin 残差均值散布定义阈值；
    2) 后半段若存在 bin 残差均值 |mean| > threshold，则判为应使用 2P。
    """
    if period_2p <= 0 or len(t) < 2 * (2 * n_harm + 1):
        return (False, {"reason": "insufficient_data"})
    n_bins = int(n_bins)
    if n_bins < 2:
        n_bins = 20

    phase = (np.asarray(t, dtype=float) / period_2p) % 1.0
    mag = np.asarray(mag, dtype=float)
    mask1 = phase < 0.5
    mask2 = phase >= 0.5
    phase1 = phase[mask1]
    phase2 = phase[mask2]
    phi1 = (phase1 / 0.5) * 2.0 * np.pi
    mag1 = mag[mask1]
    phi2 = ((phase2 - 0.5) / 0.5) * 2.0 * np.pi
    mag2 = mag[mask2]
    n1, n2 = len(phi1), len(phi2)
    p = 2 * n_harm + 1
    if n1 < p or n2 < 1:
        return (False, {"reason": "insufficient_points"})

    X1 = np.ones((n1, p))
    for k in range(1, n_harm + 1):
        X1[:, 2 * k - 1] = np.sin(k * phi1)
        X1[:, 2 * k] = np.cos(k * phi1)
    try:
        coeffs = np.linalg.lstsq(X1, mag1, rcond=None)[0]
    except np.linalg.LinAlgError:
        return (False, {"reason": "lstsq_failed"})

    res1 = mag1 - (X1 @ coeffs)
    std_first = float(np.std(res1))
    bin_i1 = np.minimum((phase1 * (2 * n_bins)).astype(int), n_bins - 1)
    mean_res1_per_bin = []
    for b in range(n_bins):
        r = res1[bin_i1 == b]
        mean_res1_per_bin.append(float(np.mean(r)) if len(r) > 0 else 0.0)
    scale = float(np.std(mean_res1_per_bin))
    if scale < 1e-10:
        scale = std_first
    threshold = mean_close_factor * scale

    X2 = np.ones((n2, p))
    for k in range(1, n_harm + 1):
        X2[:, 2 * k - 1] = np.sin(k * phi2)
        X2[:, 2 * k] = np.cos(k * phi2)
    pred2 = X2 @ coeffs
    res2 = mag2 - pred2
    bin_i2 = np.minimum(((phase2 - 0.5) * (2 * n_bins)).astype(int), n_bins - 1)
    mean_res2_per_bin = []
    for b in range(n_bins):
        r = res2[bin_i2 == b]
        mean_res2_per_bin.append(float(np.mean(r)) if len(r) > 0 else 0.0)
    abs_mean_res2 = [abs(m) for m in mean_res2_per_bin]
    max_abs_mean_2nd = float(np.max(abs_mean_res2)) if abs_mean_res2 else 0.0
    use_2p = max_abs_mean_2nd > threshold
    details = {
        "threshold": threshold,
        "max_abs_bin_mean_2nd": max_abs_mean_2nd,
    }
    return (use_2p, details)


def _eclipsing_2p_vote(data_g, data_r, period_base):
    """
    对食双星在 g/r 波段分别做 P vs 2P 判别并投票。
    """
    band_inputs = []
    if data_g is not None and len(data_g[0]) >= 10:
        band_inputs.append(("g", data_g))
    if data_r is not None and len(data_r[0]) >= 10:
        band_inputs.append(("r", data_r))
    if not band_inputs or period_base <= 0:
        return False

    votes_use_2p = 0
    votes_use_p = 0
    best_margin_2p = -np.inf
    best_margin_p = -np.inf

    for _bname, (t_ec, m_ec, _me_ec) in band_inputs:
        use_2p, details = _phase_fold_halves_fourier_residual(
            t_ec,
            m_ec,
            2.0 * period_base,
            n_bins=_N_HALVES_BINS,
            mean_close_factor=_HALVES_MEAN_CLOSE_FACTOR,
        )
        th = float(details.get("threshold", np.nan))
        m2 = float(details.get("max_abs_bin_mean_2nd", np.nan))
        margin = m2 / th if np.isfinite(th) and th > 0 else (-np.inf if not use_2p else np.inf)
        if use_2p:
            votes_use_2p += 1
            best_margin_2p = max(best_margin_2p, margin)
        else:
            votes_use_p += 1
            best_margin_p = max(best_margin_p, margin)

    if votes_use_2p > votes_use_p:
        return True
    if votes_use_2p < votes_use_p:
        return False
    return best_margin_2p > best_margin_p


def _load_lightcurve_for_period(filepath):
    try:
        df = pd.read_csv(filepath)
    except Exception:
        return None, None
    required = ["hmjd", "mag", "magerr", "band"]
    if not all(c in df.columns for c in required):
        return None, None
    if "catflags" in df.columns:
        df = df[df["catflags"] == 0]
    df = df.dropna(subset=["hmjd", "mag", "magerr"])
    df = df.sort_values("hmjd")
    bands = {}
    for b in ["zg", "zr"]:
        sub = df[df["band"] == b]
        if len(sub) >= 10:
            bands[b] = (
                sub["hmjd"].values.astype(float),
                sub["mag"].values.astype(float),
                sub["magerr"].values.astype(float),
            )
    return bands.get("zg"), bands.get("zr")


def precise_period(filepath, class_hint=None):
    """Precise period refinement: LS + Fourier + alias removal (inlined)."""
    data_g, data_r = _load_lightcurve_for_period(filepath)
    result = {
        "period_g": np.nan,
        "power_g": np.nan,
        "fap_g": np.nan,
        "r2_g": np.nan,
        "r2_adj_g": np.nan,
        "phi21_g": np.nan,
        "phi12_g": np.nan,
        "R21_g": np.nan,
        "fwhm_g": 0,
        "mean_pf_g": np.nan,
        "period_r": np.nan,
        "power_r": np.nan,
        "fap_r": np.nan,
        "r2_r": np.nan,
        "r2_adj_r": np.nan,
        "phi21_r": np.nan,
        "phi12_r": np.nan,
        "R21_r": np.nan,
        "fwhm_r": 0,
        "mean_pf_r": np.nan,
        "period_final": np.nan,
        "fap_final": np.nan,
        "r2_final": np.nan,
        "r2_adj_final": np.nan,
        "is_periodic": False,
        "alias_flag": "",
        "reject_reason": "",
    }
    ls_results = {}
    band_all_cands = {}
    for bname, data in [("g", data_g), ("r", data_r)]:
        if data is None:
            continue
        t, m, me = data
        ls_res = _lomb_scargle_search(t, m, me)
        if ls_res is None:
            continue
        ls_results[bname] = ls_res
        result[f"mean_pf_{bname}"] = ls_res["mean_power"]
        cands = _get_all_valid_candidates(ls_res, t, m, me)
        band_all_cands[bname] = cands
        if cands:
            c = cands[0]
            result[f"period_{bname}"] = c["period"]
            result[f"power_{bname}"] = c["power"]
            result[f"fap_{bname}"] = c["fap"]
            result[f"r2_{bname}"] = c["r2"]
            result[f"r2_adj_{bname}"] = c.get("r2_adj", np.nan)
            result[f"phi21_{bname}"] = c["phi21"]
            result[f"phi12_{bname}"] = c["phi12"]
            result[f"R21_{bname}"] = c["R21"]
            result[f"fwhm_{bname}"] = c["fwhm"]
    cands_g = band_all_cands.get("g", [])
    cands_r = band_all_cands.get("r", [])
    ok_g = [c for c in cands_g if c["fap"] < _FAP_THRESHOLD]
    ok_r = [c for c in cands_r if c["fap"] < _FAP_THRESHOLD]
    if not ok_g and not ok_r:
        result["reject_reason"] = (
            "no_band_data" if (data_g is None and data_r is None) else "no_fap_pass"
        )
        return result
    best_r2_g = ok_g[0]["r2"] if ok_g else -1
    best_r2_r = ok_r[0]["r2"] if ok_r else -1
    if best_r2_g < 0.4 and best_r2_r < 0.4:
        result["reject_reason"] = "r2_low"
        return result
    selected = None
    if ok_g and ok_r:
        selected = _select_with_phi21_check(ok_g, ok_r)
    if selected is None:
        pool = ok_g + ok_r
        if pool:
            selected = max(pool, key=lambda c: c["r2"])
    if selected is None:
        return result

    P_final = selected["period"]
    # 食双星额外处理：先做 P vs 2P 判别，必要时扩充到 2P
    if class_hint in _ECLIPSING_CLASSES and P_final > 0:
        use_2p_vote = _eclipsing_2p_vote(data_g, data_r, P_final)
        if use_2p_vote:
            P_final = 2.0 * P_final
            if ok_g and selected in ok_g and data_g is not None:
                t_ec, m_ec, me_ec = data_g
                ref_band_ls = ls_results.get("g")
            elif ok_r and selected in ok_r and data_r is not None:
                t_ec, m_ec, me_ec = data_r
                ref_band_ls = ls_results.get("r")
            elif data_g is not None:
                t_ec, m_ec, me_ec = data_g
                ref_band_ls = ls_results.get("g")
            elif data_r is not None:
                t_ec, m_ec, me_ec = data_r
                ref_band_ls = ls_results.get("r")
            else:
                t_ec, m_ec, me_ec = None, None, None
                ref_band_ls = None

            ff_2p = _fourier_fit(t_ec, m_ec, me_ec, P_final) if t_ec is not None else None
            selected = {
                "period": P_final,
                "fap": selected["fap"],
                "power": selected["power"],
                "r2": ff_2p["r_squared"] if ff_2p else selected["r2"],
                "r2_adj": ff_2p.get("R2_adj", np.nan) if ff_2p else selected.get("r2_adj", np.nan),
            }
            if ref_band_ls is not None:
                try:
                    pwr_2p = float(ref_band_ls["ls"].power(np.array([1.0 / P_final]))[0])
                    f_min, f_max = ref_band_ls["f_min"], ref_band_ls["f_max"]
                    selected["fap"] = float(
                        ref_band_ls["ls"].false_alarm_probability(
                            pwr_2p,
                            method="baluev",
                            minimum_frequency=f_min,
                            maximum_frequency=f_max,
                        )
                    )
                except Exception:
                    pass
            result["alias_flag"] = "ecl_2P"

    result["period_final"] = selected["period"]
    result["fap_final"] = selected["fap"]
    result["r2_final"] = selected["r2"]
    result["r2_adj_final"] = selected.get("r2_adj", np.nan)
    result["is_periodic"] = True
    if "alias_flag" not in result or not result["alias_flag"]:
        result["alias_flag"] = ""
    return result


# ========================= model loading =========================


def _load_classifiers():
    from All_ResNet.All_ResNet import All_ResNet
    from All_XGB.All_XGB import All_XGB
    from periodic_XGB.periodic_XGB import periodic_XGB

    mod_rf = importlib.import_module("1vall_RF.predict")
    return All_XGB, periodic_XGB, mod_rf.Predict, All_ResNet


def _prepare_features(df):
    exclude = {"objectid", "class", "field", "path"}
    return df[
        [
            c
            for c in df.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
        ]
    ].copy()


def run_prediction_pipeline(df_feat):
    """Run all 4 classifiers + ensemble, return merged DataFrame."""
    print("Loading classifiers ...")
    XGB, PerXGB, RF, RN = _load_classifiers()

    clf_all = XGB(model_dir=os.path.join(_MODELS, "All_XGB"))
    clf_per = PerXGB(model_dir=os.path.join(_MODELS, "periodic_XGB"))
    clf_rf = RF(model_dir=os.path.join(_MODELS, "1vall_RF"))
    clf_rn = RN(model_dir=os.path.join(_MODELS, "All_ResNet"))

    X = _prepare_features(df_feat)

    out = pd.DataFrame({"objectid": df_feat["objectid"]})
    if "field" not in df_feat.columns:
        out["field"] = ""
    else:
        out["field"] = df_feat["field"]
    out["class"] = ""

    print("  All_XGB ...")
    out["All_XGB_pred"] = clf_all.predict(X)
    pa = clf_all.predict_proba(X)
    for i, c in enumerate(clf_all.class_labels_):
        out[f"All_XGB_prob_{c}"] = pa[:, i]

    print("  periodic_XGB ...")
    out["periodic_XGB_pred"] = clf_per.predict(X)
    pp = clf_per.predict_proba(X)
    for i, c in enumerate(clf_per.class_labels_):
        out[f"periodic_XGB_prob_{c}"] = pp[:, i]

    print("  1vall_RF ...")
    prf = clf_rf.predict_proba(X)
    idx_rf = np.argmax(prf, axis=1)
    out["1vall_RF_pred"] = [clf_rf.class_labels_[j] for j in idx_rf]
    for i, c in enumerate(clf_rf.class_labels_):
        out[f"1vall_RF_prob_{c}"] = prf[:, i]

    print("  All_ResNet ...")
    out["All_ResNet_pred"] = clf_rn.predict(X)
    prn = clf_rn.predict_proba(X)
    for i, c in enumerate(clf_rn.class_labels_):
        out[f"All_ResNet_prob_{c}"] = prn[:, i]

    print("  Ensemble fusion ...")
    from ensemble_predict import run_ensemble_on_df

    ens = run_ensemble_on_df(out)

    merged = df_feat.copy()
    merged = merged.merge(
        ens.drop(columns=["class"], errors="ignore"),
        on="objectid",
        how="left",
    )
    return merged


# ========================= filter helpers =========================


def _band_from_colname(col):
    if not isinstance(col, str):
        return None
    for b in ("zg", "zr", "zi"):
        if col.endswith(f"_{b}"):
            return b
    return None


def _get_row_obs_count(row, band):
    """
    从 row 里读取 band 观测点数（若存在）。
    支持常见列名；返回 float，未知则 np.nan。
    """
    candidates = [
        f"nFineObs_{band}",
        f"nfineobs_{band}",
        f"n_fine_obs_{band}",
        f"nepochs_{band}",
        f"n_epochs_{band}",
        f"obs_count_{band}",
        f"n_obs_{band}",
        f"nobs_{band}",
        f"num_obs_{band}",
        f"fine_obs_{band}",
        f"good_obs_{band}",
        f"count_{band}",
        f"n_{band}",
        f"{band}_obs_count",
        f"{band}_nFineObs",
        f"{band}_n_fine_obs",
        f"{band}_nepochs",
        f"{band}_n_obs",
        f"{band}_nobs",
        f"{band}_num_obs",
    ]
    lower_map = {str(c).lower(): c for c in row.index}
    for c in candidates:
        real = lower_map.get(c.lower())
        if real is None:
            continue
        v = row.get(real, np.nan)
        if pd.isna(v):
            continue
        try:
            vf = float(v)
        except (ValueError, TypeError):
            continue
        if np.isfinite(vf):
            return vf
    return np.nan


def _band_has_data(row, band):
    """
    判定某个 band 是否“有数据”：
    1) 若 row 有观测点数字段，则按 _BAND_MIN_OBS 判定；
    2) 否则回退为：该 band 任一关键特征有有效值。
    """
    n_obs = _get_row_obs_count(row, band)
    if np.isfinite(n_obs):
        return n_obs >= _BAND_MIN_OBS

    probe_prefixes = (
        "period_1_",
        "fap_1_",
        "amplitude_",
        "j_mag_",
        "abbe_",
        "sfi_",
        "mean_mag_",
        "std_mag_",
        "mean_magerr_",
    )
    for pfx in probe_prefixes:
        c = f"{pfx}{band}"
        if c in row.index and not pd.isna(row[c]):
            return True
    return False


def _required_bands_for_col(col):
    """返回某个条件列依赖的波段；空列表表示非波段条件。"""
    if col == "color_zg_zr":
        return ["zg", "zr"]
    if col == "amplitude_ratio_zg_zr":
        return ["zg", "zr"]
    band = _band_from_colname(col)
    if band is not None:
        return [band]
    return []


def _eval_one_cond(row, c):
    """Evaluate one condition (col, op, v1 [, v2]). Returns (ok, had_value).
    规则：
      - band 无数据 -> 该条件跳过（had_value=False）
      - band 有数据但值缺失 -> 不通过
      - 非 band 条件缺失 -> 不通过
      - color_zg_zr 若仅有单波段/无 g+r 双色数据 -> 跳过
    """
    col, op, v1 = c[0], c[1], c[2]
    v2 = c[3] if len(c) > 3 else None
    req_bands = _required_bands_for_col(col)

    if req_bands and not all(_band_has_data(row, b) for b in req_bands):
        return False, False

    if col not in row.index or pd.isna(row[col]):
        band = _band_from_colname(col)
        if band is not None and (not _band_has_data(row, band)):
            return False, False
        return False, True
    val = row[col]
    ok = False
    if op == ">" and val > v1:
        ok = True
    elif op == ">=" and val >= v1:
        ok = True
    elif op == "<" and val < v1:
        ok = True
    elif op == "<=" and val <= v1:
        ok = True
    elif op == "range" and v2 is not None and v1 <= val <= v2:
        ok = True
    elif op == "abs<" and abs(val) < v1:
        ok = True
    elif op == "abs>" and abs(val) > v1:
        ok = True
    return ok, True


def eval_or_single(row, conds):
    """Evaluate OR-filter for a single row. Returns True if pass."""
    any_pass = False
    any_avail = False
    for c in conds:
        ok, had = _eval_one_cond(row, c)
        if not had:
            continue
        any_avail = True
        if ok:
            any_pass = True
    if not any_avail:
        return True
    return any_pass


def eval_and_single(row, conds):
    """Evaluate AND-filter for a single row. Returns True only if all pass."""
    evaluated = []
    for c in conds:
        ok, had = _eval_one_cond(row, c)
        if not had:
            continue
        evaluated.append(ok)
    if not evaluated:
        return True
    return all(evaluated)


def _is_period_fap_filter(conds):
    """Check if filter involves period or fap columns."""
    for c in conds:
        col = c[0]
        if col.startswith("period_1_") or col.startswith("fap_1_"):
            return True
    return False


def eval_yso_single(row):
    """Evaluate YSO exclusion for a single row."""
    fap_vals = []
    for b in ("zg", "zr", "zi"):
        col = f"fap_1_{b}"
        if col in row.index and not pd.isna(row[col]):
            fap_vals.append(row[col])
    has_sig = len(fap_vals) > 0 and min(fap_vals) < 1e-3

    has_alias = False
    for b in ("zg", "zr", "zi"):
        col = f"period_1_{b}"
        if col in row.index and not pd.isna(row[col]):
            p = row[col]
            if 0.995 <= p <= 1.005 or 29.9 <= p <= 30.1:
                has_alias = True

    if has_sig and not has_alias:
        return False
    return True


def _ecl_multi_band_period_ok(row):
    """
    ECL: 若有多波段周期 (g 与 r 均有)，要求两波段周期相差不超过 5%。
    若仅有单波段或无有效周期，返回 True（不触发 ambiguous）。
    """
    pg = row.get("period_1_zg", np.nan)
    pr = row.get("period_1_zr", np.nan)
    if pd.isna(pg) or pg <= 0 or pd.isna(pr) or pr <= 0:
        return True
    mean_p = 0.5 * (pg + pr)
    if mean_p <= 0:
        return True
    return abs(pg - pr) / mean_p <= 0.05


def get_filter_results(row, pred_class):
    """
    Evaluate all filters for a source.
    Returns (is_confirmed, filter_details_list).
    filter_details_list: [(name, passed, repr_str), ...]
    """
    filter_cls = PRED_TO_FILTER_CLS.get(pred_class)
    if filter_cls is None or filter_cls == "S":
        return False, None

    cfg = CLASS_CFG.get(filter_cls)
    if cfg is None:
        return False, None

    prob_col = cfg["prob"]
    filters = _build_filters(filter_cls, prob_col)
    if not filters:
        return False, None

    all_pass = True
    details = []
    for name, conds in filters:
        if conds == "yso_exc":
            passed = eval_yso_single(row)
            details.append((name, passed, ""))
        else:
            if _is_period_fap_filter(conds):
                passed = eval_and_single(row, conds)
            else:
                passed = eval_or_single(row, conds)
            rep = _repr_cond(row, conds)
            details.append((name, passed, rep))
        if not passed:
            all_pass = False
    return all_pass, details


def _repr_cond(row, conds):
    """Build a compact repr string for one filter condition."""
    parts = []
    for c in conds:
        col, op, v1 = c[0], c[1], c[2]
        v2 = c[3] if len(c) > 3 else None
        if col not in row.index or pd.isna(row[col]):
            continue
        val = row[col]
        short = col
        for sfx in ("_zg", "_zr", "_zi"):
            if col.endswith(sfx):
                short = col[: -len(sfx)] + sfx[-2:]
                break
        if op == "range":
            parts.append(f"{short}={val:.3g}({v1}~{v2})")
        elif op.startswith("abs"):
            parts.append(f"|{short}|={abs(val):.3g}({op[-1]}{v1})")
        else:
            parts.append(f"{short}={val:.3g}({op}{v1})")
        if len(parts) >= 2:
            break
    return " ".join(parts)


# ========================= precise period refinement ================

_PLOT_ROW_BASE_COLS = (
    "period_precise",
    "period_1_zg",
    "period_1_zr",
    "period_1_zi",
    "fap_1_zg",
    "fap_1_zr",
    "fap_1_zi",
    "color_zg_zr",
    "abbe_zg",
    "j_mag_zg",
    "amplitude_zg",
)
_STREAM_ROW_COLS_CACHE = {}


def _get_stream_row_cols_for_pred(pred_class):
    """
    返回周期流式任务需要传给 worker 的最小列集合：
    - 画图标题/周期显示的基础列
    - 当前预测类别筛选所需列（动态解析 _build_filters）
    """
    cached = _STREAM_ROW_COLS_CACHE.get(pred_class)
    if cached is not None:
        return cached

    cols = set(_PLOT_ROW_BASE_COLS)
    filter_cls = PRED_TO_FILTER_CLS.get(pred_class)
    cfg = CLASS_CFG.get(filter_cls) if filter_cls is not None else None
    if cfg is not None:
        prob_col = cfg["prob"]
        cols.add(prob_col)
        for _, conds in _build_filters(filter_cls, prob_col):
            if conds == "yso_exc":
                continue
            for c in conds:
                cols.add(c[0])
    out = tuple(sorted(cols))
    _STREAM_ROW_COLS_CACHE[pred_class] = out
    return out


def _build_task_row_payload(row, needed_cols):
    """按需抽取行字段，减少多进程序列化开销。"""
    return {c: row.get(c, np.nan) for c in needed_cols}


def _refine_one_task(args):
    """Worker: (oid, lc_path) -> (oid, res or None). 用于多进程 refine。"""
    oid, lc_path, pred_class = args
    try:
        res = precise_period(str(lc_path), class_hint=pred_class)
    except Exception:
        return (oid, None)
    if res is None:
        return (oid, None)
    pf = res.get("period_final", np.nan)
    if pd.isna(pf) or pf <= 0:
        return (oid, None)
    return (oid, res)


def _apply_refine_result(df, idx, res):
    """把 precise_period 的 res 写回 df 的 idx 行。"""
    df.at[idx, "period_precise"] = res.get("period_final", np.nan)
    pg = res.get("period_g", np.nan)
    pr = res.get("period_r", np.nan)
    fg = res.get("fap_g", np.nan)
    fr = res.get("fap_r", np.nan)
    if not pd.isna(pg) and pg > 0:
        df.at[idx, "period_1_zg"] = pg
    if not pd.isna(pr) and pr > 0:
        df.at[idx, "period_1_zr"] = pr
    if not pd.isna(fg):
        df.at[idx, "fap_1_zg"] = fg
    if not pd.isna(fr):
        df.at[idx, "fap_1_zr"] = fr
    phi21_g = res.get("phi21_g", np.nan)
    phi21_r = res.get("phi21_r", np.nan)
    phi12_g = res.get("phi12_g", np.nan)
    phi12_r = res.get("phi12_r", np.nan)
    R21_g = res.get("R21_g", np.nan)
    R21_r = res.get("R21_r", np.nan)
    if np.isfinite(phi21_r):
        df.at[idx, "phi21_precise"] = phi21_r
    elif np.isfinite(phi21_g):
        df.at[idx, "phi21_precise"] = phi21_g
    if np.isfinite(phi12_r):
        df.at[idx, "phi12_precise"] = phi12_r
    elif np.isfinite(phi12_g):
        df.at[idx, "phi12_precise"] = phi12_g
    if np.isfinite(R21_r):
        df.at[idx, "R21_precise"] = R21_r
    elif np.isfinite(R21_g):
        df.at[idx, "R21_precise"] = R21_g
    r2_adj_f = res.get("r2_adj_final", np.nan)
    r2_adj_r_val = res.get("r2_adj_r", np.nan)
    r2_adj_g_val = res.get("r2_adj_g", np.nan)
    if np.isfinite(r2_adj_f):
        df.at[idx, "R2_adj_precise"] = r2_adj_f
    elif np.isfinite(r2_adj_r_val):
        df.at[idx, "R2_adj_precise"] = r2_adj_r_val
    elif np.isfinite(r2_adj_g_val):
        df.at[idx, "R2_adj_precise"] = r2_adj_g_val


def _apply_refine_result_to_row(row, res):
    """
    把 precise_period 的 res 写回到单个 row（pd.Series）。
    用于“refine 完立刻画图”的流水线。
    """
    row = row.copy()
    row["period_precise"] = res.get("period_final", np.nan)
    pg = res.get("period_g", np.nan)
    pr = res.get("period_r", np.nan)
    fg = res.get("fap_g", np.nan)
    fr = res.get("fap_r", np.nan)
    if not pd.isna(pg) and pg > 0:
        row["period_1_zg"] = pg
    if not pd.isna(pr) and pr > 0:
        row["period_1_zr"] = pr
    if not pd.isna(fg):
        row["fap_1_zg"] = fg
    if not pd.isna(fr):
        row["fap_1_zr"] = fr

    phi21_g = res.get("phi21_g", np.nan)
    phi21_r = res.get("phi21_r", np.nan)
    phi12_g = res.get("phi12_g", np.nan)
    phi12_r = res.get("phi12_r", np.nan)
    R21_g = res.get("R21_g", np.nan)
    R21_r = res.get("R21_r", np.nan)
    if np.isfinite(phi21_r):
        row["phi21_precise"] = phi21_r
    elif np.isfinite(phi21_g):
        row["phi21_precise"] = phi21_g
    if np.isfinite(phi12_r):
        row["phi12_precise"] = phi12_r
    elif np.isfinite(phi12_g):
        row["phi12_precise"] = phi12_g
    if np.isfinite(R21_r):
        row["R21_precise"] = R21_r
    elif np.isfinite(R21_g):
        row["R21_precise"] = R21_g

    r2_adj_f = res.get("r2_adj_final", np.nan)
    r2_adj_r_val = res.get("r2_adj_r", np.nan)
    r2_adj_g_val = res.get("r2_adj_g", np.nan)
    if np.isfinite(r2_adj_f):
        row["R2_adj_precise"] = r2_adj_f
    elif np.isfinite(r2_adj_r_val):
        row["R2_adj_precise"] = r2_adj_r_val
    elif np.isfinite(r2_adj_g_val):
        row["R2_adj_precise"] = r2_adj_g_val
    return row


def _required_filter_cols_for_pred(pred_class):
    """返回该预测类别筛选涉及到的列集合。"""
    filter_cls = PRED_TO_FILTER_CLS.get(pred_class)
    if filter_cls is None:
        return set()
    cfg = CLASS_CFG.get(filter_cls)
    if cfg is None:
        return set()
    req = set()
    prob_col = cfg["prob"]
    req.add(prob_col)
    for _, conds in _build_filters(filter_cls, prob_col):
        if conds == "yso_exc":
            req.update({"fap_1_zg", "fap_1_zr", "fap_1_zi", "period_1_zg", "period_1_zr", "period_1_zi"})
            continue
        for c in conds:
            req.add(c[0])
    return req


def _row_all_nan(row, cols):
    """判断 row 中给定列是否全部为空。"""
    vals = [row.get(c, np.nan) for c in cols]
    return all(pd.isna(v) for v in vals)


def _infer_backfill_needs_for_row(row, pred_class):
    """
    根据当前行与类别，推断是否需要补算筛选相关特征。
    返回 dict(needs)；全 False 表示无需补算。
    """
    req_cols = _required_filter_cols_for_pred(pred_class)
    if not req_cols:
        return {
            "j": False,
            "abbe": False,
            "sfi": False,
            "b": False,
            "fvar": False,
            "periodic_precise": False,
        }

    needs = {
        "j": (
            any(c.startswith("j_mag_") for c in req_cols)
            and _row_all_nan(row, ("j_mag_zg", "j_mag_zr", "j_mag_zi"))
        ),
        "abbe": (
            any(c.startswith("abbe_") for c in req_cols)
            and _row_all_nan(row, ("abbe_zg", "abbe_zr", "abbe_zi"))
        ),
        "sfi": (
            any(c.startswith("sfi_") for c in req_cols)
            and _row_all_nan(row, ("sfi_zg", "sfi_zr", "sfi_zi"))
        ),
        "b": ("b" in req_cols and pd.isna(row.get("b", np.nan))),
        "fvar": (
            "fractional_variability_g" in req_cols
            and pd.isna(row.get("fractional_variability_g", np.nan))
        ),
        "periodic_precise": False,
    }

    if pred_class in PERIODIC_CLASSES:
        best_p, best_f = get_best_period_fap(row)
        need_pf = (
            pd.isna(best_p)
            or best_p <= 0
            or pd.isna(best_f)
            or (not np.isfinite(best_f))
        )
        need_shape = any(
            (c in req_cols) and pd.isna(row.get(c, np.nan))
            for c in ("phi12_precise", "R21_precise", "R2_adj_precise")
        )
        needs["periodic_precise"] = bool(need_pf or need_shape)

    return needs


def _load_band_arrays_from_lc(df_lc, band):
    """读取并清理单 band 光变数组。"""
    time_col = "hmjd" if "hmjd" in df_lc.columns else "mjd"
    if time_col not in df_lc.columns or "mag" not in df_lc.columns:
        return None

    if "band" in df_lc.columns:
        sub = df_lc[df_lc["band"] == band].copy()
    else:
        # 单波段文件默认按 zg 处理
        if band != "zg":
            return None
        sub = df_lc.copy()

    if len(sub) == 0:
        return None
    if "catflags" in sub.columns:
        sub = sub[sub["catflags"] == 0].copy()
    if len(sub) == 0:
        return None

    if "magerr" in sub.columns:
        sub = sub.dropna(subset=[time_col, "mag", "magerr"]).copy()
        if len(sub) == 0:
            return None
        t = sub[time_col].values.astype(float)
        m = sub["mag"].values.astype(float)
        me = sub["magerr"].values.astype(float)
    else:
        sub = sub.dropna(subset=[time_col, "mag"]).copy()
        if len(sub) == 0:
            return None
        t = sub[time_col].values.astype(float)
        m = sub["mag"].values.astype(float)
        me = np.full_like(m, np.nanstd(m) if len(m) > 1 else 0.01, dtype=float)
    me = np.where(np.isfinite(me) & (me > 0), me, np.nanstd(m) if len(m) > 1 else 0.01)
    return t, m, me


def _backfill_filter_features_one(args):
    """
    Worker：按需补算单源筛选特征。
    返回 (idx, updates_dict)。
    """
    idx, objectid, lc_path, pred_class, needs = args
    updates = {}
    try:
        df_lc = pd.read_csv(lc_path)
    except Exception:
        return idx, updates

    band_data = {}
    if needs.get("j") or needs.get("abbe") or needs.get("sfi") or needs.get("fvar"):
        for b in ("zg", "zr", "zi"):
            band_data[b] = _load_band_arrays_from_lc(df_lc, b)

    if needs.get("j"):
        for b in ("zg", "zr", "zi"):
            d = band_data.get(b)
            if d is None:
                continue
            _, m, me = d
            jv = _stetson_j(m, me)
            if np.isfinite(jv):
                updates[f"j_mag_{b}"] = float(jv)

    if needs.get("abbe"):
        for b in ("zg", "zr", "zi"):
            d = band_data.get(b)
            if d is None:
                continue
            t, m, _ = d
            ab = _calc_abbe(t, m)
            if np.isfinite(ab):
                updates[f"abbe_{b}"] = float(ab)

    if needs.get("sfi"):
        for b in ("zg", "zr", "zi"):
            d = band_data.get(b)
            if d is None:
                continue
            t, m, _ = d
            sfi = _calc_sfi(t, m)
            if np.isfinite(sfi):
                updates[f"sfi_{b}"] = float(sfi)

    if needs.get("fvar"):
        d = band_data.get("zg")
        if d is not None:
            _, m, me = d
            std_mag = float(np.nanstd(m)) if len(m) > 0 else np.nan
            mean_magerr = float(np.nanmean(me)) if len(me) > 0 else np.nan
            if np.isfinite(std_mag):
                if np.isfinite(mean_magerr):
                    fvar = 1.086 * np.sqrt(max(0.0, std_mag**2 - mean_magerr**2))
                else:
                    fvar = std_mag / 1.086
                updates["fractional_variability_g"] = float(fvar)

    if needs.get("b"):
        b_val = np.nan
        ra_col = next((c for c in ("ra", "objra", "RA", "ra_deg") if c in df_lc.columns), None)
        dec_col = next((c for c in ("dec", "objdec", "DEC", "dec_deg") if c in df_lc.columns), None)
        if ra_col and dec_col and len(df_lc) > 0:
            ra = pd.to_numeric(df_lc[ra_col].iloc[0], errors="coerce")
            dec = pd.to_numeric(df_lc[dec_col].iloc[0], errors="coerce")
            b_val = _get_b_from_radec(ra, dec)
        if not np.isfinite(b_val):
            ra, dec = _parse_radec_from_lc_filename(lc_path)
            b_val = _get_b_from_radec(ra, dec)
        if np.isfinite(b_val):
            updates["b"] = float(b_val)

    if needs.get("periodic_precise"):
        try:
            res = precise_period(str(lc_path), class_hint=pred_class)
        except Exception:
            res = None
        if res is not None:
            pf = res.get("period_final", np.nan)
            if np.isfinite(pf) and pf > 0:
                updates["period_precise"] = float(pf)
                pg = res.get("period_g", np.nan)
                pr = res.get("period_r", np.nan)
                fg = res.get("fap_g", np.nan)
                fr = res.get("fap_r", np.nan)
                if np.isfinite(pg) and pg > 0:
                    updates["period_1_zg"] = float(pg)
                if np.isfinite(pr) and pr > 0:
                    updates["period_1_zr"] = float(pr)
                if np.isfinite(fg):
                    updates["fap_1_zg"] = float(fg)
                if np.isfinite(fr):
                    updates["fap_1_zr"] = float(fr)

                phi12_g = res.get("phi12_g", np.nan)
                phi12_r = res.get("phi12_r", np.nan)
                if np.isfinite(phi12_r):
                    updates["phi12_precise"] = float(phi12_r)
                elif np.isfinite(phi12_g):
                    updates["phi12_precise"] = float(phi12_g)

                R21_g = res.get("R21_g", np.nan)
                R21_r = res.get("R21_r", np.nan)
                if np.isfinite(R21_r):
                    updates["R21_precise"] = float(R21_r)
                elif np.isfinite(R21_g):
                    updates["R21_precise"] = float(R21_g)

                r2f = res.get("r2_adj_final", np.nan)
                r2r = res.get("r2_adj_r", np.nan)
                r2g = res.get("r2_adj_g", np.nan)
                if np.isfinite(r2f):
                    updates["R2_adj_precise"] = float(r2f)
                elif np.isfinite(r2r):
                    updates["R2_adj_precise"] = float(r2r)
                elif np.isfinite(r2g):
                    updates["R2_adj_precise"] = float(r2g)

    return idx, updates


def backfill_missing_filter_features(df, path_map, catalog_path=None):
    """
    筛选前补算判据特征：
    - j/abbe/sfi 三波段全空 -> 回读光变补算
    - b/fractional_variability_g 缺失 -> 回读光变补算
    - 周期类缺 period/fap 或 (phi12/R21/R2_adj) -> 再尝试 precise_period
    """
    print("\nBackfill missing filter features ...")
    req_cache = {}
    tasks = []
    skip_no_path = 0
    skip_missing_file = 0
    for idx, row in df.iterrows():
        pred_class = row.get("ensemble_pred", "")
        if pd.isna(pred_class) or not pred_class:
            continue
        if pred_class not in req_cache:
            req_cache[pred_class] = _required_filter_cols_for_pred(pred_class)
        if not req_cache[pred_class]:
            continue
        needs = _infer_backfill_needs_for_row(row, pred_class)

        if not any(needs.values()):
            continue

        oid = str(row.get("objectid"))
        lc_path = path_map.get(oid)
        if lc_path is None:
            skip_no_path += 1
            continue
        if not os.path.exists(str(lc_path)):
            skip_missing_file += 1
            continue
        tasks.append((idx, oid, str(lc_path), str(pred_class), needs))

    n_tasks = len(tasks)
    print(
        f"  backfill tasks={n_tasks}, skip_no_path={skip_no_path}, "
        f"skip_missing_file={skip_missing_file}, workers={N_JOBS}"
    )
    if n_tasks == 0:
        return df

    done = 0
    updated_rows = 0
    updated_cells = 0
    with Pool(processes=N_JOBS, maxtasksperchild=1000) as pool:
        it = pool.imap_unordered(_backfill_filter_features_one, tasks, chunksize=1)
        for idx, updates in it:
            done += 1
            if updates:
                updated_rows += 1
                updated_cells += len(updates)
                for k, v in updates.items():
                    df.at[idx, k] = v
            if (done % 200 == 0) or (done == 1) or (done == n_tasks):
                print(
                    f"  [backfill {done}/{n_tasks}] updated_rows={updated_rows}, "
                    f"updated_cells={updated_cells}"
                )
            if (
                catalog_path
                and _WRITE_CATALOG
                and updated_rows > 0
                and (updated_rows % CATALOG_SAVE_INTERVAL == 0)
            ):
                try:
                    df.to_csv(catalog_path, index=False)
                    print(f"  [星表已写] {catalog_path} (backfill_rows={updated_rows})")
                except Exception:
                    pass
    # 你要求：只要发生重算，必须写回 CSV（不依赖最终阶段）
    if (catalog_path is not None) and (updated_rows > 0):
        try:
            df.to_csv(catalog_path, index=False)
            print(
                f"  [星表已写] backfill 完成后立即写回: {catalog_path} "
                f"(updated_rows={updated_rows}, updated_cells={updated_cells})"
            )
        except Exception as e:
            print(f"  [WARN] backfill 后写回星表失败: {e}")
    return df


def _decide_status_and_filters(row, pred_class, prob):
    """
    与 main 里一致的状态/筛选逻辑。
    返回 (status, filter_details, has_filter)。
    """
    if pd.isna(prob) or prob < AMBIGUOUS_MIN_PROB:
        return "ambiguous", None, False

    # 周期类：必须先有有效周期和 FAP，否则一律 ambiguous，避免“周期 NA 仍进 confirm”
    # （物理筛选里 period/fap 缺值时 eval_or_single/eval_and_single 会判为通过，故此处优先拦截）
    if pred_class in PERIODIC_CLASSES:
        best_period, best_fap = get_best_period_fap(row)
        if (
            pd.isna(best_period)
            or (best_period <= 0)
            or pd.isna(best_fap)
            or (not np.isfinite(best_fap))
        ):
            return "ambiguous", None, False

    if pred_class == "ECL" and not _ecl_multi_band_period_ok(row):
        return "ambiguous", None, False

    is_confirmed, filter_details = get_filter_results(row, pred_class)
    filter_cls = PRED_TO_FILTER_CLS.get(pred_class)
    has_filter = (
        filter_cls is not None and filter_cls != "S" and filter_details is not None
    )
    if has_filter:
        status = (
            "confirmed"
            if (is_confirmed and prob > CONFIRMED_MIN_PROB)
            else "candidate"
        )
    else:
        status = "confirmed" if prob > CONFIRMED_MIN_PROB else "candidate"
    return status, filter_details, has_filter


def _resume_catalog_into_df(df, catalog_path, force=False):
    """
    如果已有 catalog（classification_catalog_latest.csv），把其中的精化结果回填到 df，
    便于断点续跑时避免重复 precise_period。
    force=True 时忽略历史星表（不回填）。
    """
    if force or (not catalog_path) or (not os.path.exists(str(catalog_path))):
        return df, 0
    try:
        prev = pd.read_csv(catalog_path)
    except Exception:
        return df, 0
    if "objectid" not in prev.columns:
        return df, 0

    df = df.copy()
    df["objectid"] = df["objectid"].astype(str)
    prev["objectid"] = prev["objectid"].astype(str)

    keep_cols = [
        "objectid",
        "period_precise",
        "phi21_precise",
        "phi12_precise",
        "R21_precise",
        "R2_adj_precise",
        "period_1_zg",
        "period_1_zr",
        "fap_1_zg",
        "fap_1_zr",
        "class_dir",
        "final_status",
        "png_path",
        "plot_ok",
    ]
    keep_cols = [c for c in keep_cols if c in prev.columns]
    if len(keep_cols) <= 1:
        return df, 0

    prev = prev[keep_cols].copy()
    merged = df.merge(prev, on="objectid", how="left", suffixes=("", "__prev"))
    for c in keep_cols:
        if c == "objectid":
            continue
        cp = f"{c}__prev"
        if cp in merged.columns:
            merged[c] = (
                merged[c].combine_first(merged[cp])
                if c in merged.columns
                else merged[cp]
            )
            merged.drop(columns=[cp], inplace=True)

    resumed = 0
    if "period_precise" in merged.columns:
        resumed = int(
            ((merged["period_precise"].notna()) & (merged["period_precise"] > 0)).sum()
        )
    return merged, resumed


def _resume_predictions_into_df(df_feat, catalog_path, force=False):
    """
    预测断点续传：如果 catalog 里已有 ensemble_pred / ensemble_prob_*，则直接回填到特征表，跳过加载模型。
    返回 (merged_df, resumed_count)；若不可用则返回 (None, 0)。
    """
    if force or (not catalog_path) or (not os.path.exists(str(catalog_path))):
        return None, 0
    try:
        prev = pd.read_csv(catalog_path)
    except Exception:
        return None, 0
    if "objectid" not in prev.columns:
        return None, 0

    if "ensemble_pred" not in prev.columns:
        return None, 0

    prob_cols = [c for c in prev.columns if c.startswith("ensemble_prob_")]
    keep_cols = ["objectid", "ensemble_pred"] + prob_cols
    if "ensemble_prob_pred" in prev.columns:
        keep_cols.append("ensemble_prob_pred")
    keep_cols = [c for c in keep_cols if c in prev.columns]
    # 防止重复列名（例如 ensemble_prob_pred 被重复加入）导致后续选择返回 DataFrame
    keep_cols = list(dict.fromkeys(keep_cols))
    if "ensemble_pred" not in keep_cols:
        return None, 0

    prev = prev[keep_cols].copy()
    prev["objectid"] = prev["objectid"].astype(str)
    df_feat = df_feat.copy()
    df_feat["objectid"] = df_feat["objectid"].astype(str)
    merged = df_feat.merge(prev, on="objectid", how="left")
    resumed = int(merged["ensemble_pred"].notna().sum())
    if resumed == 0:
        return None, 0
    return merged, resumed


def _prediction_resume_cols(df):
    """分类结果断点表列：objectid + ensemble_pred + ensemble_prob_*。"""
    cols = ["objectid", "ensemble_pred"]
    if "ensemble_prob_pred" in df.columns:
        cols.append("ensemble_prob_pred")
    prob_cols = sorted([c for c in df.columns if c.startswith("ensemble_prob_")])
    cols.extend([c for c in prob_cols if c not in cols])
    return [c for c in cols if c in df.columns]


def _write_prediction_resume_csv(df, pred_resume_path):
    """
    写轻量分类断点表（首次分类后立即写，后续用于预测断点续传）。
    只保留分类相关列，避免每次读大星表。
    """
    cols = _prediction_resume_cols(df)
    if "objectid" not in cols or "ensemble_pred" not in cols:
        return False
    out = df[cols].copy()
    out["objectid"] = out["objectid"].astype(str)
    out = out.drop_duplicates(subset=["objectid"], keep="last")
    out.to_csv(pred_resume_path, index=False)
    return True


def _dispatch_plot_task(args):
    """
    单队列动态调度：
      - ("plot", plot_args) -> ("plot", (objectid, ok, dir_name, status))
      - ("refine_plot", refine_plot_args) -> ("refine_plot", (objectid, ok, dir_name, status, refined_ok, payload))
    """
    kind, payload = args
    if kind == "plot":
        return ("plot", _plot_one_task(payload))
    return ("refine_plot", _refine_and_plot_one_task(payload))


def _refine_and_plot_one_task(args):
    """
    周期类“边 refine 边画图”任务：
    - precise_period 成功则更新 row 用于筛选和 best_period
    - 按需补算筛选特征（j/abbe/sfi/b/fvar）
    - 立刻保存 PNG
    返回 (objectid, ok, dir_name, status, refined_ok, payload_dict)。
    payload_dict 仅含少量用于回填星表的列（可选）。
    """
    (
        idx,
        objectid,
        lc_path,
        pred_class,
        prob,
        row_payload,
        output_dir,
        *rest,
    ) = args
    overwrite_png = bool(rest[0]) if rest else False

    dir_name = pred_class.replace("|", "_")

    row = pd.Series(row_payload)

    refined_ok = False
    # 断点续跑：如果已有 period_precise，则直接使用，不重复跑 precise_period
    pp = row.get("period_precise", np.nan)
    if pd.notna(pp) and pp > 0:
        refined_ok = True
    else:
        res = None
        try:
            res = precise_period(str(lc_path), class_hint=pred_class)
        except Exception:
            res = None
        if res is not None:
            pf = res.get("period_final", np.nan)
            if not pd.isna(pf) and pf > 0:
                row = _apply_refine_result_to_row(row, res)
                refined_ok = True

    # 周期任务已单独做 refine，这里只补算非周期精化项
    needs = _infer_backfill_needs_for_row(row, pred_class)
    needs["periodic_precise"] = False
    backfill_done = bool(any(needs.values()))
    backfill_updates = {}
    if any(needs.values()):
        _, backfill_updates = _backfill_filter_features_one(
            (idx, objectid, str(lc_path), pred_class, needs)
        )
        if backfill_updates:
            for k, v in backfill_updates.items():
                row[k] = v

    status, filter_details, has_filter = _decide_status_and_filters(
        row, pred_class, prob
    )
    best_period, _ = get_best_period_fap(row)
    out_dir = os.path.join(output_dir, dir_name, status)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{objectid}.png")
    if (not overwrite_png) and os.path.exists(out_path):
        ok = False
    else:
        ok = plot_source(
            objectid,
            lc_path,
            pred_class,
            prob,
            status,
            filter_details if has_filter else None,
            row,
            True,
            best_period,
            out_path,
        )

    payload = {
        "idx": idx,
        "objectid": objectid,
        "refined_ok": refined_ok,
        "__backfill_done": int(backfill_done),
    }
    for k, v in backfill_updates.items():
        payload[k] = v
    if refined_ok:
        for k in (
            "period_precise",
            "phi21_precise",
            "phi12_precise",
            "R21_precise",
            "R2_adj_precise",
            "period_1_zg",
            "period_1_zr",
            "fap_1_zg",
            "fap_1_zr",
        ):
            if k in row.index and not pd.isna(row[k]):
                payload[k] = row[k]
    return (objectid, ok, dir_name, status, refined_ok, payload)


# 每 refine 多少条写一次星表（一边跑一边输出）
CATALOG_SAVE_INTERVAL = 500
# 每补算多少个源写一次星表
BACKFILL_SAVE_INTERVAL = 500


def refine_periods(df, path_map, catalog_path=None):
    """
    For periodic-predicted sources, recompute period using the
    precise method (LS + 4th-order Fourier + 3-level alias removal).
    Updates period/fap columns in-place and adds period_precise.
    多进程并行；若 catalog_path 非空则每 CATALOG_SAVE_INTERVAL 条写出星表。
    """
    # 允许跳过 refine：先快速产出 PNG（best_period 会回退到 period_1_*）
    skip_refine = os.environ.get("ZTF_SKIP_REFINE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "y",
    )
    if skip_refine:
        print("\nRefine: 检测到 ZTF_SKIP_REFINE=1，跳过周期精化（直接进入画图）。")
        if "period_precise" not in df.columns:
            df["period_precise"] = np.nan
        return df

    periodic_mask = df["ensemble_pred"].isin(PERIODIC_CLASSES)
    n_periodic = int(periodic_mask.sum())
    if n_periodic == 0:
        df["period_precise"] = np.nan
        print(
            "\nRefine: 无周期类预测 (ensemble_pred 不在 PERIODIC_CLASSES)，跳过 refine。"
        )
        return df

    force_refine = os.environ.get("ZTF_FORCE_REFINE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "y",
    )

    # 确保列存在（不要一上来就清空，便于断点续传）
    for c in (
        "period_precise",
        "phi21_precise",
        "phi12_precise",
        "R21_precise",
        "R2_adj_precise",
    ):
        if c not in df.columns:
            df[c] = np.nan

    # 断点续传：如果已有 catalog_path，则回填 period_precise 等列，并跳过已精化的源
    resumed = 0
    if (not force_refine) and catalog_path and os.path.exists(str(catalog_path)):
        try:
            prev = pd.read_csv(catalog_path)
            if "objectid" in prev.columns:
                prev["objectid"] = prev["objectid"].astype(str)
                df["objectid"] = df["objectid"].astype(str)
                keep_cols = [
                    "objectid",
                    "period_precise",
                    "phi21_precise",
                    "phi12_precise",
                    "R21_precise",
                    "R2_adj_precise",
                    "period_1_zg",
                    "period_1_zr",
                    "fap_1_zg",
                    "fap_1_zr",
                ]
                keep_cols = [c for c in keep_cols if c in prev.columns]
                prev = prev[keep_cols].copy()
                merged = df.merge(
                    prev, on="objectid", how="left", suffixes=("", "__prev")
                )
                for c in keep_cols:
                    if c == "objectid":
                        continue
                    cp = f"{c}__prev"
                    if cp in merged.columns:
                        if c not in merged.columns:
                            merged[c] = merged[cp]
                        else:
                            merged[c] = merged[c].combine_first(merged[cp])
                        merged.drop(columns=[cp], inplace=True)
                df = merged
                resumed = int(
                    ((df["period_precise"].notna()) & (df["period_precise"] > 0)).sum()
                )
                if resumed:
                    print(
                        f"\nRefine: 检测到已有星表 {catalog_path}，已回填并将跳过已精化源: {resumed} 条"
                    )
        except Exception as e:
            print(f"\nRefine: 读取/回填星表失败（将不使用续跑信息）: {e}")

    if force_refine:
        print("\nRefine: 检测到 ZTF_FORCE_REFINE=1，将忽略历史星表并重算所有周期源。")
        df.loc[periodic_mask, "period_precise"] = np.nan
        df.loc[periodic_mask, "phi21_precise"] = np.nan
        df.loc[periodic_mask, "phi12_precise"] = np.nan
        df.loc[periodic_mask, "R21_precise"] = np.nan
        df.loc[periodic_mask, "R2_adj_precise"] = np.nan
        resumed = 0

    print(
        f"\nRefining periods for {n_periodic} periodic sources "
        f"(precise LS+Fourier+alias), FAP < {_FAP_THRESHOLD}, workers={N_JOBS}, "
        f"max_freq_steps={_MAX_FREQ_STEPS} ..."
    )
    if catalog_path:
        print(f"  星表将定期写入: {catalog_path} (每 {CATALOG_SAVE_INTERVAL} 条)")
    refined = 0
    skip_no_path = 0
    skip_path_missing = 0
    skip_bad_result = 0

    # 只对「有路径且文件存在」的源建任务
    # 关键：按 objectid 去重，避免同一源在表里重复行时被重复精化。
    tasks = []
    oid_to_idxs = {}
    duplicated_periodic_rows = 0
    for idx in df.index[periodic_mask]:
        # 已有精化结果则跳过（断点续传）
        if (
            (not force_refine)
            and pd.notna(df.at[idx, "period_precise"])
            and df.at[idx, "period_precise"] > 0
        ):
            continue
        oid = str(df.at[idx, "objectid"])
        lc_path = path_map.get(oid)
        if lc_path is None:
            skip_no_path += 1
            continue
        if not os.path.exists(str(lc_path)):
            skip_path_missing += 1
            continue
        if oid in oid_to_idxs:
            oid_to_idxs[oid].append(idx)
            duplicated_periodic_rows += 1
            continue
        oid_to_idxs[oid] = [idx]
        pred_class = str(df.at[idx, "ensemble_pred"]) if "ensemble_pred" in df.columns else None
        tasks.append((oid, lc_path, pred_class))

    n_tasks = len(tasks)
    n_rows_pending = sum(len(v) for v in oid_to_idxs.values())
    if duplicated_periodic_rows > 0:
        print(
            f"  [dedup] periodic 待精化行中检测到重复 objectid: {duplicated_periodic_rows} 行，"
            f"去重后任务数: {n_tasks}（原待精化行数: {n_rows_pending}）"
        )
    done = 0
    # 按你的规则：并行 chunksize=1 + 动态负载均衡（imap_unordered）
    with Pool(processes=N_JOBS, maxtasksperchild=1000) as pool:
        it = pool.imap_unordered(_refine_one_task, tasks, chunksize=1)
        for oid, res in it:
            done += 1
            if (done % 200 == 0) or done == 1:
                print(f"  [{done}/{n_tasks}] refined={refined}")
            if res is None:
                skip_bad_result += 1
                continue
            idxs = oid_to_idxs.get(str(oid), [])
            if not idxs:
                continue
            for idx in idxs:
                _apply_refine_result(df, idx, res)
            refined += len(idxs)
            if catalog_path and refined % CATALOG_SAVE_INTERVAL == 0:
                df.to_csv(catalog_path, index=False)
                print(f"  [星表已写] {catalog_path} (refined={refined})")

    print(f"  Done: {refined}/{n_periodic} periods refined")
    if skip_bad_result > 0:
        print(f"  [skip_bad_result] {skip_bad_result} (无有效 period_final)")
    if refined == 0 and n_periodic > 0:
        print(
            f"  [Refine 为 0 原因] 无路径(skip_no_path): {skip_no_path}, "
            f"路径不存在(skip_path_missing): {skip_path_missing}, "
            f"precise_period 无有效周期(skip_bad_result): {skip_bad_result}"
        )
        if skip_no_path > 0:
            no_path_oids = [
                str(df.at[idx, "objectid"])
                for idx in df.index[periodic_mask]
                if path_map.get(str(df.at[idx, "objectid"])) is None
            ][:5]
            print(f"  [示例] 无路径的周期源 objectid（前5个）: {no_path_oids}")
    if catalog_path and refined > 0:
        df.to_csv(catalog_path, index=False)
        print(f"  [星表已写] 最终: {catalog_path}")
    return df


# ========================= period / key values =========================


def get_best_period_fap(row):
    """
    Return (period, fap).
    Prefer period_precise (from refined method) if available,
    otherwise fall back to r > i > g band.
    """
    pp = row.get("period_precise", np.nan)
    if not pd.isna(pp) and pp > 0:
        for b in ("zr", "zi", "zg"):
            fc = f"fap_1_{b}"
            fap = row.get(fc, np.nan)
            if not pd.isna(fap):
                return pp, fap
        return pp, np.nan

    for b in ("zr", "zi", "zg"):
        pc = f"period_1_{b}"
        fc = f"fap_1_{b}"
        per = row.get(pc, np.nan)
        fap = row.get(fc, np.nan)
        if not pd.isna(per) and per > 0:
            return per, (fap if not pd.isna(fap) else np.nan)
    return np.nan, np.nan


def _fv(val, fmt=".3g"):
    if pd.isna(val):
        return "NA"
    return f"{val:{fmt}}"


# ========================= plotting =========================


def plot_source(
    objectid,
    lc_path,
    pred_class,
    prob,
    status,
    filter_details,
    row,
    is_periodic,
    best_period,
    output_path,
):
    """Plot light curve (+ phase-folded if periodic) with annotations."""
    debug_plot = os.environ.get("ZTF_DEBUG_PLOT", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "y",
    )
    try:
        df_lc = pd.read_csv(lc_path)
    except Exception as e:
        if debug_plot:
            print(
                f"  [PLOT_FAIL] read_csv failed: objectid={objectid}, path={lc_path}, err={e}"
            )
        return False

    time_col = "hmjd" if "hmjd" in df_lc.columns else "mjd"
    if time_col not in df_lc.columns or "mag" not in df_lc.columns:
        if debug_plot:
            print(
                f"  [PLOT_FAIL] missing columns: objectid={objectid}, path={lc_path}, "
                f"need=({time_col},mag), cols={list(df_lc.columns)[:20]}"
            )
        return False

    if "catflags" in df_lc.columns:
        df_lc = df_lc[df_lc["catflags"] == 0].copy()
    df_lc = df_lc.dropna(subset=[time_col, "mag"])

    if len(df_lc) < 2:
        if debug_plot:
            print(
                f"  [PLOT_FAIL] too few points after filter: objectid={objectid}, path={lc_path}, n={len(df_lc)}"
            )
        return False

    show_phase = is_periodic and not pd.isna(best_period) and best_period > 0
    nrows = 2 if show_phase else 1
    fig, axes = plt.subplots(
        nrows,
        1,
        figsize=(11, 4.2 * nrows),
        squeeze=False,
    )
    ax_lc = axes[0, 0]

    has_band = "band" in df_lc.columns
    if has_band:
        for band, color in BAND_COLORS.items():
            sub = df_lc[df_lc["band"] == band]
            if len(sub) == 0:
                continue
            lbl = BAND_LABELS.get(band, band)
            ax_lc.scatter(
                sub[time_col],
                sub["mag"],
                c=color,
                s=8,
                alpha=0.7,
                label=lbl,
                edgecolors="none",
            )
    else:
        ax_lc.scatter(
            df_lc[time_col],
            df_lc["mag"],
            c="steelblue",
            s=8,
            alpha=0.7,
            edgecolors="none",
        )
    ax_lc.invert_yaxis()
    ax_lc.set_xlabel("HMjd" if time_col == "hmjd" else "MJD")
    ax_lc.set_ylabel("Magnitude")
    ax_lc.legend(loc="upper right", fontsize=8, framealpha=0.7)
    ax_lc.set_title("Light Curve", fontsize=9)

    if show_phase:
        ax_ph = axes[1, 0]
        if has_band:
            for band, color in BAND_COLORS.items():
                sub = df_lc[df_lc["band"] == band]
                if len(sub) == 0:
                    continue
                phase = (sub[time_col].values % best_period) / best_period
                lbl = BAND_LABELS.get(band, band)
                ax_ph.scatter(
                    phase,
                    sub["mag"],
                    c=color,
                    s=8,
                    alpha=0.7,
                    label=lbl,
                    edgecolors="none",
                )
        else:
            phase = (df_lc[time_col].values % best_period) / best_period
            ax_ph.scatter(
                phase,
                df_lc["mag"],
                c="steelblue",
                s=8,
                alpha=0.7,
                edgecolors="none",
            )
        ax_ph.invert_yaxis()
        ax_ph.set_xlabel(f"Phase  (P = {best_period:.5f} d)")
        ax_ph.set_ylabel("Magnitude")
        ax_ph.legend(loc="upper right", fontsize=8, framealpha=0.7)
        ax_ph.set_title("Phase-folded", fontsize=9)

    # ---- suptitle（单行紧凑版）----
    cls_short = pred_class.replace("|", "/")
    _, best_fap = get_best_period_fap(row)
    prob_str = _fv(prob)
    per_str = _fv(best_period, ".5g")
    fap_str = _fv(best_fap, ".2e")
    gr_obs_str = _fv(row.get("color_zg_zr_obs", np.nan))
    gr0_str = _fv(
        row.get("color_zg_zr_dered", row.get("color_zg_zr", np.nan))
    )
    ebv_str = _fv(row.get("ebv_2d", np.nan))
    abbe_str = _fv(row.get("abbe_zg", np.nan))
    j_str = _fv(row.get("j_mag_zg", np.nan))
    amp_str = _fv(row.get("amplitude_zg", np.nan))

    title_parts = [
        f"ObjID:{objectid}",
        cls_short,
        status.upper(),
        f"P={prob_str}",
        f"Per={per_str}d",
        f"FAP={fap_str}",
        f"g-r(obs)={gr_obs_str}",
        f"g-r0={gr0_str}",
        f"E(B-V)={ebv_str}",
        f"Abbe_g={abbe_str}",
        f"J_g={j_str}",
        f"Amp_g={amp_str}",
    ]
    fail_line = ""
    if filter_details is not None and len(filter_details) > 0:
        n_ok = sum(1 for _, passed, _ in filter_details if passed)
        n_all = len(filter_details)
        failed = []
        for name, passed, rep in filter_details:
            if passed:
                continue
            short = name.split("(")[0].strip()
            if short.startswith("+ "):
                short = short[2:]
            failed.append(f"{short}[{rep}]" if rep else short)
        title_parts.append(f"Filt={n_ok}/{n_all}")
        if failed:
            fail_line = "Fail: " + " ; ".join(failed)

    title_text = " | ".join(title_parts)
    if fail_line:
        title_text = f"{title_text}\n{fail_line}"

    # 保留完整 Fail 列表，不截断；仅按宽度自动换行，避免标题超出画布
    wrapped_lines = []
    for line in title_text.split("\n"):
        wraps = textwrap.wrap(
            line,
            width=160,
            break_long_words=False,
            break_on_hyphens=False,
        )
        wrapped_lines.extend(wraps if wraps else [""])
    title_text = "\n".join(wrapped_lines)
    title_line_count = max(1, len(wrapped_lines))
    top_rect = max(0.78, 0.95 - 0.03 * (title_line_count - 1))

    fig.suptitle(
        title_text,
        fontsize=7,
        family="monospace",
        y=0.99,
        va="top",
    )
    fig.tight_layout(rect=[0, 0, 1, top_rect])
    try:
        fig.savefig(output_path, dpi=150)
    except Exception as e:
        if debug_plot:
            print(
                f"  [PLOT_FAIL] savefig failed: objectid={objectid}, out={output_path}, err={e}"
            )
        plt.close(fig)
        return False
    plt.close(fig)
    return True


# ========================= main =========================


def main():
    print("=" * 60)
    print("  Classify & Plot Pipeline")
    print("=" * 60)

    # 分类星表路径（用于画图/精化断点续跑）
    catalog_path = os.path.join(OUTPUT_DIR, "classification_catalog_latest.csv")
    # 轻量分类结果表（用于预测断点续跑）
    pred_resume_path = os.path.join(OUTPUT_DIR, "classification_results_latest.csv")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    replot_only = os.environ.get("ZTF_REPLOT_ONLY", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "y",
    )
    filters_only_reclass = os.environ.get(
        "ZTF_RECLASSIFY_FILTERS_ONLY", "0"
    ).strip().lower() in ("1", "true", "yes", "y")
    overwrite_png = os.environ.get(
        "ZTF_OVERWRITE_PNG", "1" if replot_only else "0"
    ).strip().lower() in ("1", "true", "yes", "y")
    if filters_only_reclass:
        overwrite_png = True
    write_catalog = _WRITE_CATALOG and (not replot_only)
    print_confirmed_ids = os.environ.get(
        "ZTF_PRINT_CONFIRMED_IDS", "0" if replot_only else "1"
    ).strip().lower() in ("1", "true", "yes", "y")

    df_feat = None
    if replot_only:
        print(
            "\nReplot-only mode: 将直接读取已有分类星表重画 PNG，"
            "跳过模型预测/周期精化/星表写回。"
        )
        if not os.path.exists(str(catalog_path)):
            print(f"  [ERROR] 找不到分类星表，无法重画：{catalog_path}")
            return
        df = pd.read_csv(catalog_path)
        if "objectid" not in df.columns:
            print(f"  [ERROR] 分类星表缺少 objectid 列：{catalog_path}")
            return
        df["objectid"] = df["objectid"].astype(str)
        df = add_amplitude_ratio_features(df)
        df = apply_dereddened_gr_for_filters(df)
        print(f"  Loaded catalog rows: {len(df)}")
    else:
        # 1. Load features
        print(f"\nLoading features: {FEATURES_CSV}")
        df_feat = pd.read_csv(FEATURES_CSV)
        df_feat["objectid"] = df_feat["objectid"].astype(str)
        print(f"  Sources: {len(df_feat)}")

        # 2. Run prediction + ensemble（支持从 catalog 恢复，跳过加载模型）
        resume_pred = os.environ.get("ZTF_RESUME_PRED", "1").strip().lower() in (
            "1",
            "true",
            "yes",
            "y",
        )
        force_predict = os.environ.get("ZTF_FORCE_PREDICT", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "y",
        )
        df = None
        if resume_pred and not force_predict:
            if os.path.exists(str(pred_resume_path)):
                df, resumed = _resume_predictions_into_df(
                    df_feat, pred_resume_path, force=False
                )
                if df is not None:
                    print(
                        f"\nResume prediction: 从分类结果表恢复 ensemble_pred/prob，跳过模型预测。"
                        f" resumed={resumed}/{len(df_feat)}"
                    )
            # 兼容旧流程：若轻量表不存在，回退到大星表
            if (df is None) and os.path.exists(str(catalog_path)):
                df, resumed = _resume_predictions_into_df(
                    df_feat, catalog_path, force=False
                )
                if df is not None:
                    print(
                        f"\nResume prediction: 从 catalog 恢复 ensemble_pred/prob，跳过模型预测。"
                        f" resumed={resumed}/{len(df_feat)}"
                    )
        if df is None:
            df = run_prediction_pipeline(df_feat)

        df = add_fvar(df)
        df = add_amplitude_ratio_features(df)
        df = apply_dereddened_gr_for_filters(df)
        df["objectid"] = df["objectid"].astype(str)
        if filters_only_reclass:
            df, resumed = _resume_catalog_into_df(
                df,
                catalog_path,
                force=False,
            )
            if resumed:
                print(
                    "\nFilter-only reclass mode: 已从 catalog 回填历史周期/状态列，"
                    f" resumed={resumed}/{len(df)}"
                )
        # 提取“预测类别对应的概率”到单列，便于分类结果断点表
        df["ensemble_prob_pred"] = np.nan
        if "ensemble_pred" in df.columns:
            for _cls in df["ensemble_pred"].dropna().unique():
                _col = f"ensemble_prob_{_cls}"
                if _col in df.columns:
                    _m = df["ensemble_pred"] == _cls
                    _vals = df.loc[_m, _col]
                    if isinstance(_vals, pd.DataFrame):
                        _vals = _vals.iloc[:, 0]
                    df.loc[_m, "ensemble_prob_pred"] = _vals.to_numpy()
        # 首次分类完成后写轻量分类结果表，后续直接用于断点续跑
        try:
            if _write_prediction_resume_csv(df, pred_resume_path):
                print(f"  [分类结果已写] {pred_resume_path}")
        except Exception as e:
            print(f"  [WARN] 分类结果表写入失败: {e}")

    if "ensemble_pred" not in df.columns:
        print("  [ERROR] 输入数据缺少 ensemble_pred 列，无法按类别画图。")
        return

    # 可选：按类别分批跑（先 include，再 exclude）
    include_classes = _parse_class_env_set("ZTF_INCLUDE_CLASSES")
    exclude_classes = _parse_class_env_set("ZTF_EXCLUDE_CLASSES")
    if include_classes:
        before = len(df)
        df = df[df["ensemble_pred"].isin(include_classes)].copy()
        print(
            f"  Class include filter ({sorted(include_classes)}): {len(df)}/{before}"
        )
    if exclude_classes:
        before = len(df)
        df = df[~df["ensemble_pred"].isin(exclude_classes)].copy()
        print(
            f"  Class exclude filter ({sorted(exclude_classes)}): {len(df)}/{before}"
        )
    # 3. 光变路径：从 LIGHTCURVE_ROOT 扫描 ztf_000260_c16_q4_dr23 等子目录内 csv，用 objectid 匹配
    print(f"\nBuilding path map from {LIGHTCURVE_ROOT}")
    if not os.path.isdir(LIGHTCURVE_ROOT):
        print(
            "  [WARN] LIGHTCURVE_ROOT 不存在或不可访问（当前环境无该目录？），path_index 将为空，refine 与画图将无光变。"
        )
    path_index = _build_path_index_from_root(LIGHTCURVE_ROOT)
    objectid_to_any_path = {k[0]: v for k, v in path_index.items()}
    print(f"  Index size: {len(path_index)} paths")
    if len(path_index) == 0:
        print(
            "  [WARN] path_index 为空，refine 与画图将找不到光变文件。请确认：1) 在服务器上运行 2) 存在子目录 ztf_000260_c*_q*_dr23 且内含 *.csv。"
        )

    path_map = {}
    path_source_df = df_feat if df_feat is not None else df
    has_fcq = all(c in path_source_df.columns for c in ["field", "ccdid", "qid"])
    for _, row in path_source_df.iterrows():
        try:
            oid = (
                str(int(float(row["objectid"]))) if pd.notna(row["objectid"]) else None
            )
        except (ValueError, TypeError):
            oid = str(row["objectid"]) if pd.notna(row["objectid"]) else None
        if not oid:
            continue
        if has_fcq:
            try:
                f = str(int(float(row["field"])))
                c = str(int(float(row["ccdid"])))
                q = str(int(float(row["qid"])))
                p = path_index.get((oid, f, c, q))
            except (ValueError, TypeError):
                p = objectid_to_any_path.get(oid)
        else:
            p = objectid_to_any_path.get(oid)
        if p:
            path_map[oid] = p
    print(f"  Path entries: {len(path_map)} (matched)")
    n_periodic_pre = df["ensemble_pred"].isin(PERIODIC_CLASSES).sum()
    n_periodic_with_path = sum(
        1
        for idx in df.index[df["ensemble_pred"].isin(PERIODIC_CLASSES)]
        if path_map.get(str(df.at[idx, "objectid"])) is not None
    )
    if n_periodic_pre > 0:
        print(
            f"  Periodic sources: {n_periodic_pre}, of which with path: {n_periodic_with_path}"
        )

    # 3b/4. 画图策略：默认启用“周期类边 refine 边画图”，避免 refine 长尾导致长期 0 PNG。
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stream_refine_plot = (not replot_only) and (not filters_only_reclass) and (
        os.environ.get("ZTF_STREAM_REFINE_PLOT", "1").strip().lower()
        in ("1", "true", "yes", "y")
    )
    if stream_refine_plot:
        print(
            "\nStreaming mode: 周期类将边 refine 边画图落盘（不会等 refine 全部结束）。"
        )
        force_refine = os.environ.get("ZTF_FORCE_REFINE", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "y",
        )
        df, resumed = _resume_catalog_into_df(df, catalog_path, force=force_refine)
        for c in (
            "period_precise",
            "phi21_precise",
            "phi12_precise",
            "R21_precise",
            "R2_adj_precise",
        ):
            if c not in df.columns:
                df[c] = np.nan
        if resumed:
            print(f"  已从 catalog 回填周期精化结果: {resumed} 条（将避免重复精化）")
    else:
        if replot_only:
            print("\nStreaming mode: OFF（replot-only，不做 refine）。")
        elif filters_only_reclass:
            print(
                "\nFilter-only reclass mode: 重新按当前筛选标准分 confirmed/candidate，"
                "但不做周期 refine，也不补算缺失筛选特征。"
            )
        else:
            # 传统模式：先 refine 完，再统一画图
            df = refine_periods(df, path_map, catalog_path=catalog_path)

    # 3c. 改为单源流水线：补算在 worker 内与筛选/画图串联执行

    # 分类星表的输出列（断点续跑 + 后续分析）
    if "class_dir" not in df.columns:
        df["class_dir"] = pd.Series([None] * len(df), index=df.index, dtype="object")
    if "final_status" not in df.columns:
        df["final_status"] = pd.Series([None] * len(df), index=df.index, dtype="object")
    if "png_path" not in df.columns:
        df["png_path"] = pd.Series([None] * len(df), index=df.index, dtype="object")
    if "plot_ok" not in df.columns:
        df["plot_ok"] = pd.Series([pd.NA] * len(df), index=df.index, dtype="boolean")
    if write_catalog:
        try:
            df.to_csv(catalog_path, index=False)
            print(f"  [星表已写] 初始化分类星表: {catalog_path}")
        except Exception as e:
            print(f"  [WARN] 初始化星表写入失败: {e}")

    # 4. Process each source（断点续传：已有 PNG 跳过；全 CPU 并行）
    print(f"\nOutput directory: {OUTPUT_DIR}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    class_counts, confirmed_by_class = _scan_existing_classification(OUTPUT_DIR)
    n_existing = sum(class_counts.values())
    if filters_only_reclass or overwrite_png:
        # 覆盖重画时先清空旧分类目录，避免不同标准下的旧图混入。
        removed_dirs, removed_png = _purge_classification_subdirs(OUTPUT_DIR)
        class_counts, confirmed_by_class = {}, {}
        n_existing = 0
        if filters_only_reclass:
            print(
                "  Filter-only reclass: 画图前已强制清空旧类别目录 "
                f"(dirs={removed_dirs}, png={removed_png})"
            )
        else:
            print(
                f"  Overwrite PNG: ON（已清空旧目录 dirs={removed_dirs}, png={removed_png}）"
            )
    elif n_existing:
        print(f"  Resume: {n_existing} existing PNGs found, will skip them.")

    tasks = []
    tasks_periodic_stream = []
    skip_no_pred = 0
    skip_no_lc = 0
    skip_lc_missing = 0
    skip_png_exists = 0
    skip_no_prob_or_lowprob = 0
    for idx, row in df.iterrows():
        objectid = str(row["objectid"])
        pred_class = row.get("ensemble_pred", "")
        if pd.isna(pred_class) or pred_class == "":
            skip_no_pred += 1
            continue
        prob_col = f"ensemble_prob_{pred_class}"
        prob = row.get(prob_col, np.nan)
        lc_path = path_map.get(objectid)
        if lc_path is None:
            skip_no_lc += 1
            continue
        if not os.path.exists(str(lc_path)):
            skip_lc_missing += 1
            continue
        if pd.isna(prob) or prob < 0.5:
            skip_no_prob_or_lowprob += 1
        is_periodic = pred_class in PERIODIC_CLASSES
        dir_name = pred_class.replace("|", "_")
        status_hint = row.get("final_status", None)
        if not (isinstance(status_hint, str) and status_hint in _STATUSES):
            status_hint = None
        # 先写入当前可得的分类信息（最终 status 以画图阶段实际落盘为准）
        try:
            df.at[idx, "class_dir"] = dir_name
        except Exception:
            pass

        # 周期类：可选“边 refine 边画图”
        if stream_refine_plot and is_periodic:
            needed_cols = _get_stream_row_cols_for_pred(pred_class)
            row_payload = _build_task_row_payload(row, needed_cols)
            tasks_periodic_stream.append(
                (
                    idx,
                    objectid,
                    lc_path,
                    pred_class,
                    prob,
                    row_payload,
                    OUTPUT_DIR,
                    overwrite_png,
                )
            )
            continue

        needed_cols = _get_stream_row_cols_for_pred(pred_class)
        if replot_only and ("final_status" not in needed_cols):
            needed_cols = tuple(list(needed_cols) + ["final_status"])
        row_dict = _build_task_row_payload(row, needed_cols)
        tasks.append(
            (
                idx,
                objectid,
                lc_path,
                pred_class,
                prob,
                row_dict,
                OUTPUT_DIR,
                overwrite_png,
                replot_only,
                status_hint,
                filters_only_reclass,
            )
        )

    total = len(df)
    todo = len(tasks) + len(tasks_periodic_stream)
    plotted = 0
    print(f"  Total sources: {total}, todo (no PNG yet): {todo}, workers: {N_JOBS}")
    print(
        "  Skip stats:"
        f" no_pred={skip_no_pred},"
        f" no_lc_path={skip_no_lc},"
        f" lc_missing={skip_lc_missing},"
        f" png_exists={skip_png_exists},"
        f" prob_nan_or_<0.5={skip_no_prob_or_lowprob}"
    )

    if todo:
        try:
            from tqdm import tqdm
        except ImportError:

            def tqdm(it, **kw):
                return it

        all_tasks = [("plot", t) for t in tasks] + [
            ("refine_plot", t) for t in tasks_periodic_stream
        ]
        with Pool(processes=N_JOBS, maxtasksperchild=1000) as pool:
            it = pool.imap_unordered(_dispatch_plot_task, all_tasks, chunksize=1)
            refined_stream = 0
            plotted_stream = 0
            backfill_stream = 0
            backfill_last_saved = 0
            for kind, result in tqdm(it, total=todo, desc="Plot", unit="src"):
                if kind == "plot":
                    idx, objectid, ok, dir_name, status, out_path, payload = result
                    backfill_stream += int(payload.get("__backfill_done", 0) or 0)
                    try:
                        for k, v in payload.items():
                            if k in ("idx", "objectid", "__backfill_done"):
                                continue
                            df.at[idx, k] = v
                        df.at[idx, "class_dir"] = dir_name
                        df.at[idx, "final_status"] = status
                        df.at[idx, "png_path"] = out_path
                        df.at[idx, "plot_ok"] = bool(ok)
                    except Exception:
                        pass
                else:
                    objectid, ok, dir_name, status, refined_ok, payload = result
                    backfill_stream += int(payload.get("__backfill_done", 0) or 0)
                    if refined_ok:
                        refined_stream += 1
                    # 回填到 df 并定期写星表（断点续跑更稳）
                    try:
                        idx = int(payload.get("idx"))
                        for k, v in payload.items():
                            if k in (
                                "idx",
                                "objectid",
                                "refined_ok",
                                "skipped",
                                "__backfill_done",
                            ):
                                continue
                            df.at[idx, k] = v
                        # 同步写入分类落盘信息
                        df.at[idx, "class_dir"] = dir_name
                        df.at[idx, "final_status"] = status
                        df.at[idx, "png_path"] = os.path.join(
                            OUTPUT_DIR, dir_name, status, f"{objectid}.png"
                        )
                        df.at[idx, "plot_ok"] = bool(ok)
                        if (
                            catalog_path
                            and refined_stream
                            and (refined_stream % CATALOG_SAVE_INTERVAL == 0)
                        ):
                            if write_catalog:
                                df.to_csv(catalog_path, index=False)
                                print(
                                    f"  [星表已写] {catalog_path} (refined_stream={refined_stream})"
                                )
                    except Exception:
                        pass

                # 你要求：补算每 500 个源落一次盘
                if (
                    write_catalog
                    and catalog_path
                    and (backfill_stream - backfill_last_saved) >= BACKFILL_SAVE_INTERVAL
                ):
                    try:
                        df.to_csv(catalog_path, index=False)
                        backfill_last_saved = backfill_stream
                        print(
                            f"  [星表已写] {catalog_path} "
                            f"(backfill={backfill_stream})"
                        )
                    except Exception:
                        pass

                if ok:
                    plotted += 1
                    plotted_stream += 1
                    key = f"{dir_name}/{status}"
                    class_counts[key] = class_counts.get(key, 0) + 1
                    if status == "confirmed":
                        confirmed_by_class.setdefault(dir_name, []).append(objectid)

                # 定期写出分类星表（即便没有 refined，也能断点续传/下游使用）
                if (
                    write_catalog
                    and plotted_stream
                    and (plotted_stream % CATALOG_SAVE_INTERVAL == 0)
                ):
                    try:
                        df.to_csv(catalog_path, index=False)
                        print(f"  [星表已写] {catalog_path} (plotted={plotted_stream})")
                    except Exception:
                        pass
    else:
        print("  Nothing to plot (all done or no valid sources).")
        if skip_no_lc or skip_lc_missing:
            print("  [HINT] 没有任务通常是 path_map 匹配不到光变文件或文件不存在。")
        print("  [HINT] 如需看每个源为何画图失败，设置环境变量 ZTF_DEBUG_PLOT=1。")

    print(
        f"\nDone! This run: plotted={plotted}. Total PNGs in dir: {n_existing + plotted}"
    )
    if write_catalog:
        try:
            df.to_csv(catalog_path, index=False)
            print(f"  [星表已写] 最终分类星表: {catalog_path}")
        except Exception as e:
            print(f"  [WARN] 最终星表写入失败: {e}")
    if filters_only_reclass:
        try:
            df.to_csv(catalog_path, index=False)
            print(f"  [星表重写] filter-only reclass 完成后重写: {catalog_path}")
        except Exception as e:
            print(f"  [WARN] filter-only reclass 最终重写失败: {e}")
    if todo and plotted == 0:
        print(
            "  [WARN] 有任务但 0 张 PNG 成功落盘。建议设置 ZTF_DEBUG_PLOT=1 重新跑一小段看失败原因。"
        )
    print("\nPer-class counts:")
    for k in sorted(class_counts.keys()):
        print(f"  {k}: {class_counts[k]}")

    if print_confirmed_ids:
        print("\n" + "=" * 60)
        print("  每个类别的 confirmed 数量与 objectid")
        print("=" * 60)
        for dir_name in sorted(confirmed_by_class.keys()):
            oids = confirmed_by_class[dir_name]
            print(f"\n  {dir_name} (confirmed): {len(oids)}")
            for oid in oids:
                print(f"    {oid}")

    # 在 classification 同级目录输出汇总 txt：筛选标准 + 每类数量
    summary_path = os.path.join(
        os.path.dirname(OUTPUT_DIR), "classification_summary.txt"
    )
    _write_classification_summary(summary_path, class_counts)
    print(f"\n汇总已写入: {summary_path}")


def _write_classification_summary(filepath, class_counts):
    """
    写入与 classification 同级的 txt：筛选标准（每类判定条件）+ 每类数量（不写具体 objectid）。
    """
    lines = []
    lines.append("=" * 60)
    lines.append("  Classification 筛选标准与每类数量")
    lines.append("=" * 60)

    lines.append("\n【一、筛选标准】")
    for cls, cfg in CLASS_CFG.items():
        prob = cfg["prob"]
        filters = _build_filters(cls, prob)
        if not filters:
            lines.append(f"\n  {cls}: 无特定物理筛选")
            continue
        lines.append(f"\n  {cls}:")
        for name, conds in filters:
            if conds == "yso_exc":
                lines.append(f"    - {name}")
            else:
                lines.append(f"    - {name}")

    lines.append("\n" + "=" * 60)
    lines.append("【二、每类数量】")
    lines.append("=" * 60)
    # class_counts: "DirName/status" -> count
    by_class = {}
    for key, count in class_counts.items():
        if "/" in key:
            dir_name, status = key.rsplit("/", 1)
            by_class.setdefault(dir_name, {})[status] = count
        else:
            by_class.setdefault(key, {})[""] = count
    for dir_name in sorted(by_class.keys()):
        stats = by_class[dir_name]
        parts = [f"  {dir_name}:"]
        for status in ("confirmed", "candidate", "ambiguous"):
            if status in stats:
                parts.append(f" {status}={stats[status]}")
        if parts:
            lines.append("".join(parts))

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _scan_existing_classification(output_dir):
    """
    扫描 classification 目录下已有 PNG，返回 (class_counts, confirmed_by_class)。
    用于断点续传时恢复计数。
    """
    class_counts = {}
    confirmed_by_class = {}
    if not os.path.isdir(output_dir):
        return class_counts, confirmed_by_class
    for root, _, files in os.walk(output_dir):
        for f in files:
            if not f.endswith(".png"):
                continue
            rel = os.path.relpath(root, output_dir)
            parts = rel.split(os.sep)
            if len(parts) >= 2:
                dir_name, status = parts[0], parts[1]
            elif len(parts) == 1:
                dir_name, status = parts[0], ""
            else:
                continue
            objectid = os.path.splitext(f)[0]
            key = f"{dir_name}/{status}"
            class_counts[key] = class_counts.get(key, 0) + 1
            if status == "confirmed":
                confirmed_by_class.setdefault(dir_name, []).append(objectid)
    return class_counts, confirmed_by_class


def _plot_one_task(args):
    """
    单任务（单源流水线）：补算 -> 筛选 -> 画图。
    args = (idx, objectid, lc_path, pred_class, prob, row_payload, output_dir)。
    返回 (idx, objectid, ok, dir_name, status, out_path, payload)。
    """
    (
        idx,
        objectid,
        lc_path,
        pred_class,
        prob,
        row_payload,
        output_dir,
        *rest,
    ) = args
    overwrite_png = False
    replot_only = False
    status_hint = None
    filters_only_reclass = False
    if len(rest) >= 1:
        overwrite_png = bool(rest[0])
    if len(rest) >= 2:
        replot_only = bool(rest[1])
    if len(rest) >= 3:
        status_hint = rest[2]
    if len(rest) >= 4:
        filters_only_reclass = bool(rest[3])
    row = pd.Series(row_payload)

    if replot_only:
        # 只重画图：不补算特征、不回写星表；优先沿用 catalog 里的最终状态。
        backfill_done = False
        backfill_updates = {}
        status = (
            status_hint
            if (isinstance(status_hint, str) and status_hint in _STATUSES)
            else None
        )
        _confirmed_tmp, filter_details = get_filter_results(row, pred_class)
        has_filter = filter_details is not None
        if status is None:
            status, filter_details, has_filter = _decide_status_and_filters(
                row, pred_class, prob
            )
    else:
        backfill_updates = {}
        if filters_only_reclass:
            backfill_done = False
        else:
            needs = _infer_backfill_needs_for_row(row, pred_class)
            backfill_done = bool(any(needs.values()))
            if any(needs.values()):
                _, backfill_updates = _backfill_filter_features_one(
                    (idx, objectid, str(lc_path), pred_class, needs)
                )
                if backfill_updates:
                    for k, v in backfill_updates.items():
                        row[k] = v
        status, filter_details, has_filter = _decide_status_and_filters(
            row, pred_class, prob
        )

    best_period, _ = get_best_period_fap(row)
    is_periodic = pred_class in PERIODIC_CLASSES
    dir_name = pred_class.replace("|", "_")
    out_dir = os.path.join(output_dir, dir_name, status)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{objectid}.png")

    if (not overwrite_png) and os.path.exists(out_path):
        ok = False
    else:
        ok = plot_source(
            objectid,
            lc_path,
            pred_class,
            prob,
            status,
            filter_details if has_filter else None,
            row,
            is_periodic,
            best_period,
            out_path,
        )

    payload = {"idx": idx, "objectid": objectid, "__backfill_done": int(backfill_done)}
    for k, v in backfill_updates.items():
        payload[k] = v
    return (idx, objectid, ok, dir_name, status, out_path, payload)


if __name__ == "__main__":
    # multiprocessing 启动方式：
    # - Linux 默认使用 fork（开销更低，符合“linux 的并行”）
    # - Windows 默认使用 spawn（兼容性要求）
    # 也可通过环境变量 ZTF_MP_START_METHOD 显式覆盖。
    import multiprocessing as multiprocessing

    multiprocessing.freeze_support()
    _mp_override = os.environ.get("ZTF_MP_START_METHOD", "").strip().lower()
    if _mp_override:
        _mp_method = _mp_override
    else:
        _mp_method = "spawn" if os.name == "nt" else "fork"
    _available = set(multiprocessing.get_all_start_methods())
    if _mp_method not in _available:
        # 兜底：优先 spawn，再回退到默认方法列表第一个
        _mp_method = "spawn" if "spawn" in _available else next(iter(_available), "")
    if _mp_method:
        try:
            multiprocessing.set_start_method(_mp_method, force=True)
        except RuntimeError:
            # start_method 只能设置一次；在某些运行器/交互环境下可能已设置
            pass
    main()
