import argparse
import os
import re
import sys
import tempfile
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, total=None, desc=None, **kwargs):
        return iterable

# 特征提取并行进程数（默认 3/4 CPU，可由环境变量覆盖）
def _get_n_jobs():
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


N_JOBS = _get_n_jobs()
# 断点续传：每处理多少条追加写入一次 CSV
SAVE_EVERY = 5000
import pandas as pd
from scipy import stats
from scipy.signal import find_peaks

warnings.filterwarnings("ignore", category=RuntimeWarning, module="astropy")
warnings.filterwarnings(
    "ignore", message="invalid value encountered in scalar power"
)

try:
    from astropy.timeseries import LombScargle
except (ImportError, AttributeError):
    LombScargle = None

try:
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    _HAS_ASTROPY_COORDS = True
except (ImportError, AttributeError):
    _HAS_ASTROPY_COORDS = False

# ICRS -> Galactic (J2000) 标准常数，与 Astropy 一致，用于无 Astropy 时的后备转换
_AG_DEG = 192.85948120653494   # 北银极赤经 (deg)
_DG_DEG = 27.12825118070422    # 北银极赤纬 (deg)
_LNCP_DEG = 122.9319185680026  # 北天极银经 (deg)
_DEG2RAD = np.pi / 180.0


def _icrs_to_galactic_numpy(ra_deg, dec_deg):
    """
    纯 NumPy 实现：赤道 (ra, dec) 度 -> 银道 (l, b) 度。
    J2000 标准旋转，与 Astropy 结果一致。
    """
    if ra_deg is None or dec_deg is None:
        return np.nan, np.nan
    ra_deg = float(ra_deg)
    dec_deg = float(dec_deg)
    if not (np.isfinite(ra_deg) and np.isfinite(dec_deg)):
        return np.nan, np.nan
    ra = ra_deg * _DEG2RAD
    dec = dec_deg * _DEG2RAD
    ag = _AG_DEG * _DEG2RAD
    dg = _DG_DEG * _DEG2RAD
    lncp = _LNCP_DEG * _DEG2RAD
    sin_b = np.cos(dec) * np.cos(dg) * np.cos(ra - ag) + np.sin(dec) * np.sin(dg)
    sin_b = np.clip(sin_b, -1.0, 1.0)
    b_rad = np.arcsin(sin_b)
    cos_b = np.cos(b_rad)
    if np.abs(cos_b) < 1e-10:
        l_rad = lncp
    else:
        y = np.cos(dec) * np.sin(ra - ag)
        x = np.sin(dec) * np.cos(dg) - np.cos(dec) * np.sin(dg) * np.cos(ra - ag)
        l_rad = lncp + np.arctan2(y, x)
    l_deg = np.degrees(l_rad) % 360.0
    b_deg = np.degrees(b_rad)
    return float(l_deg), float(b_deg)


def parse_radec_from_filename(csv_path):
    """
    从文件名解析 ra、dec。支持两种格式:
    1) raXXX_decYYY 如 field000263_ra130.92653_dec-25.11967_matched_lightcurve.csv
    2) ZTF 光变: 倒数第三、二段为 ra, dec，如 260101100000000_1_260_0_115.305550_-26.204594_133.csv
    返回 (ra, dec) 或 (None, None) 若未匹配
    """
    if isinstance(csv_path, Path):
        name = csv_path.stem
    else:
        name = Path(csv_path).stem
    match = re.search(r"ra([-\d.]+)_dec([-\d.]+)", name, re.IGNORECASE)
    if match:
        try:
            ra = float(match.group(1))
            dec = float(match.group(2))
            return ra, dec
        except ValueError:
            pass
    # ZTF 光变文件名: ..._ra_dec_xxx，即 stem 的倒数第三、二段为 ra, dec
    parts = name.split("_")
    if len(parts) >= 5:
        try:
            ra = float(parts[-3])
            dec = float(parts[-2])
            if -360 <= ra <= 360 and -90 <= dec <= 90:
                return ra, dec
        except (ValueError, IndexError):
            pass
    return None, None


def icrs_to_galactic(ra_deg, dec_deg):
    """
    将赤道坐标 (ra, dec) 度 转为银道坐标 (l, b) 度。
    优先用 Astropy；若不可用则用纯 NumPy 后备实现，保证星表总有 l、b 输出。
    返回 (l, b)，若转换失败返回 (np.nan, np.nan)
    """
    if ra_deg is None or dec_deg is None:
        return np.nan, np.nan
    if not (np.isfinite(ra_deg) and np.isfinite(dec_deg)):
        return np.nan, np.nan
    if _HAS_ASTROPY_COORDS:
        try:
            c = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
            gal = c.galactic
            return float(gal.l.deg), float(gal.b.deg)
        except Exception:
            pass
    return _icrs_to_galactic_numpy(ra_deg, dec_deg)


def extract_basic_statistics(mag_array, magerr_array=None, catflag_array=None):
    """提取基本统计信息，只使用catflag==0的点"""
    if len(mag_array) == 0:
        return {
            "nepochs": 0,
            "nFineObs": 0,
            "max_mag": np.nan,
            "min_mag": np.nan,
            "amplitude": np.nan,
            "median_mag": np.nan,
            "q25_mag": np.nan,
            "q75_mag": np.nan,
            "p90_mag": np.nan,
            "p10_mag": np.nan,
            "p97.5_mag": np.nan,
            "p2.5_mag": np.nan,
            "mean_mag": np.nan,
            "std_mag": np.nan,
            "mean_magerr": np.nan,
        }

    mag_array = np.array(mag_array)
    magerr_array = np.array(magerr_array) if magerr_array is not None else None

    # 先计算总的观测次数（不过滤catflag，但要去除NaN）
    mag_total = mag_array[~np.isnan(mag_array)]
    nepochs_total = len(mag_total)

    # 使用catflag过滤：只保留catflag==0的点
    if catflag_array is not None:
        catflag_array = np.array(catflag_array)
        if len(catflag_array) == len(mag_array):
            good_mask = catflag_array == 0
            mag_array = mag_array[good_mask]
            if magerr_array is not None and len(magerr_array) == len(good_mask):
                magerr_array = magerr_array[good_mask]

    mag_array = mag_array[~np.isnan(mag_array)]
    nFineObs = len(mag_array)

    if len(mag_array) == 0:
        return {
            "nepochs": nepochs_total,
            "nFineObs": 0,
            "max_mag": np.nan,
            "min_mag": np.nan,
            "amplitude": np.nan,
            "median_mag": np.nan,
            "q25_mag": np.nan,
            "q75_mag": np.nan,
            "p90_mag": np.nan,
            "p10_mag": np.nan,
            "p97.5_mag": np.nan,
            "p2.5_mag": np.nan,
            "mean_mag": np.nan,
            "std_mag": np.nan,
            "mean_magerr": np.nan,
        }

    # 计算mean_magerr（只使用catflag==0的点）
    mean_magerr = np.nan
    if magerr_array is not None:
        magerr_clean = magerr_array[~np.isnan(magerr_array)]
        if len(magerr_clean) > 0:
            mean_magerr = np.mean(magerr_clean)

    # 振幅改为 p97.5 - p2.5
    p97_5 = np.percentile(mag_array, 97.5)
    p2_5 = np.percentile(mag_array, 2.5)
    amplitude = p97_5 - p2_5

    return {
        "nepochs": nepochs_total,
        "nFineObs": nFineObs,
        "max_mag": np.max(mag_array),
        "min_mag": np.min(mag_array),
        "amplitude": amplitude,
        "median_mag": np.median(mag_array),
        "q25_mag": np.percentile(mag_array, 25),
        "q75_mag": np.percentile(mag_array, 75),
        "p90_mag": np.percentile(mag_array, 90),
        "p10_mag": np.percentile(mag_array, 10),
        "p97.5_mag": p97_5,
        "p2.5_mag": p2_5,
        "mean_mag": np.mean(mag_array),
        "std_mag": np.std(mag_array),
        "mean_magerr": mean_magerr,
    }


def calculate_jk_statistics(mag_array, magerr_array, catflag_array=None):
    """
    计算Stetson J和K统计量，只使用catflag==0的点
    """
    try:
        # 清理数据
        mag_array = np.array(mag_array)
        magerr_array = np.array(magerr_array) if magerr_array is not None else None

        # 使用catflag过滤：只保留catflag==0的点
        if catflag_array is not None:
            catflag_array = np.array(catflag_array)
            if len(catflag_array) == len(mag_array):
                good_mask = catflag_array == 0
                mag_array = mag_array[good_mask]
                if magerr_array is not None:
                    magerr_array = magerr_array[good_mask]

        # 移除NaN值
        if magerr_array is not None:
            valid_mask = ~(
                np.isnan(mag_array) | np.isnan(magerr_array) | (magerr_array <= 0)
            )
        else:
            valid_mask = ~np.isnan(mag_array)

        mag_clean = mag_array[valid_mask]
        if magerr_array is not None:
            magerr_clean = magerr_array[valid_mask]
        else:
            # 如果没有误差，使用均方根误差作为近似
            magerr_clean = np.full_like(
                mag_clean,
                np.std(mag_clean) if len(mag_clean) > 1 else 0.01,
            )
            magerr_clean[magerr_clean == 0] = 0.01  # 避免除零

        N = len(mag_clean)

        if N < 2:
            return np.nan, np.nan

        # 计算加权平均星等
        weights = 1.0 / (magerr_clean**2)
        weighted_mean = np.sum(weights * mag_clean) / np.sum(weights)

        # 计算δ_i = sqrt(N/(N-1)) * (m_i - m̄) / σ_i
        delta = np.sqrt(N / (N - 1.0)) * (mag_clean - weighted_mean) / magerr_clean

        # Stetson J统计量（配对形式）
        if N >= 2:
            # 使用嵌套循环但只计算上三角，避免创建大矩阵
            if N < 1000:
                total = 0.0
                count = 0
                for i in range(N):
                    for j in range(i + 1, N):
                        product = delta[i] * delta[j]
                        signed_sqrt = np.sign(product) * np.sqrt(np.abs(product))
                        total += signed_sqrt
                        count += 1
                J = total / count if count > 0 else 0.0
            else:
                # 对于大N，使用向量化但分批处理以避免内存问题
                delta_i = delta[:, np.newaxis]  # N x 1
                delta_j = delta[np.newaxis, :]  # 1 x N
                # 只计算上三角（j > i）
                mask = np.triu(np.ones((N, N)), k=1).astype(bool)
                products = (delta_i * delta_j)[mask]
                signed_sqrt = np.sign(products) * np.sqrt(np.abs(products))
                J = np.mean(signed_sqrt) if len(signed_sqrt) > 0 else 0.0
        else:
            J = 0.0

        # Stetson K统计量
        mean_abs_delta = np.mean(np.abs(delta))
        rms_delta = np.sqrt(np.mean(delta**2))

        if rms_delta > 0:
            K = mean_abs_delta / rms_delta
        else:
            K = np.nan

        return J, K
    except Exception:
        return np.nan, np.nan


def extract_astronomical_features(mag_array, time_array=None, catflag_array=None):
    """提取天文特征统计信息，只使用catflag==0的点"""
    if len(mag_array) == 0:
        return {
            "skew_mag": np.nan,
            "kurtosis_mag": np.nan,
            "super_variance_count": 0,
            "peak_count": 0,
        }

    mag_array = np.array(mag_array)

    # 使用catflag过滤：只保留catflag==0的点
    if catflag_array is not None:
        catflag_array = np.array(catflag_array)
        if len(catflag_array) == len(mag_array):
            good_mask = catflag_array == 0
            mag_array = mag_array[good_mask]

    mag_array = mag_array[~np.isnan(mag_array)]

    if len(mag_array) < 3:
        return {
            "skew_mag": np.nan,
            "kurtosis_mag": np.nan,
            "super_variance_count": 0,
            "peak_count": 0,
        }

    # 计算偏度和峰度
    skew = stats.skew(mag_array) if len(mag_array) >= 3 else np.nan
    kurtosis = stats.kurtosis(mag_array) if len(mag_array) >= 4 else np.nan

    # 计算超过平均值+一倍方差的点数（super_variance_count）
    mean_mag = np.mean(mag_array)
    std_mag = np.std(mag_array)
    threshold = mean_mag + std_mag
    # 星等越小越亮，所以计算 mag < threshold 的点数（即超过阈值亮度的点数）
    super_variance_count = np.sum(mag_array < threshold)

    # 峰值检测
    peaks, _ = find_peaks(-mag_array)  # 负号因为亮度峰值对应星等的低值
    peak_count = len(peaks)

    return {
        "skew_mag": skew,
        "kurtosis_mag": kurtosis,
        "super_variance_count": super_variance_count,
        "peak_count": peak_count,
    }


def calculate_abbe(time_array, mag_array, catflag_array=None):
    """
    Gaia 方法计算 Abbe：
    光变曲线按时间排序 → 相邻星等差绝对值 |m_{i+1}-m_i| → 平均值作分子，
    整条光变标准差 std 作分母，Abbe = 分子 / 分母。
    只使用 catflag==0 的点。
    """
    time_array = np.array(time_array)
    mag_array = np.array(mag_array)
    if catflag_array is not None:
        catflag_array = np.array(catflag_array)
        if len(catflag_array) == len(mag_array):
            good_mask = catflag_array == 0
            time_array = time_array[good_mask]
            mag_array = mag_array[good_mask]
    valid = ~(np.isnan(time_array) | np.isnan(mag_array))
    time_array = time_array[valid]
    mag_array = mag_array[valid]
    if len(mag_array) < 2:
        return np.nan
    order = np.argsort(time_array)
    mag_sorted = mag_array[order]
    diffs = np.abs(np.diff(mag_sorted))
    numerator = np.mean(diffs)
    denominator = np.std(mag_sorted)
    if denominator <= 0:
        return np.nan
    return numerator / denominator


def calculate_structure_function_index(
    time_array, mag_array, catflag_array=None
):
    """
    结构函数指数 SFI（Gaia/OGLE/ZTF 通用）：
    SF(τ) = median(Δm²)，按 log τ 分箱，对 logSF ~ logτ 线性拟合，
    斜率为 SFI。只使用 catflag==0 的点。
    """
    time_array = np.array(time_array)
    mag_array = np.array(mag_array)
    if catflag_array is not None:
        catflag_array = np.array(catflag_array)
        if len(catflag_array) == len(mag_array):
            good_mask = catflag_array == 0
            time_array = time_array[good_mask]
            mag_array = mag_array[good_mask]
    valid = ~(np.isnan(time_array) | np.isnan(mag_array))
    time_array = time_array[valid]
    mag_array = mag_array[valid]
    if len(mag_array) < 4:
        return np.nan

    max_pts = 250
    if len(time_array) > max_pts:
        idx = np.linspace(0, len(time_array) - 1, max_pts, dtype=int)
        time_array = time_array[idx]
        mag_array = mag_array[idx]

    n = len(time_array)
    tau_list = []
    dm2_list = []
    for i in range(n):
        for j in range(i + 1, n):
            tau = abs(time_array[i] - time_array[j])
            if tau <= 0:
                continue
            dm2 = (mag_array[i] - mag_array[j]) ** 2
            tau_list.append(tau)
            dm2_list.append(dm2)
    tau_list = np.array(tau_list)
    dm2_list = np.array(dm2_list)
    if len(tau_list) < 10:
        return np.nan

    bin_edges = np.array([1, 3, 10, 30, 100, 300, 1000], dtype=float)
    log_tau_centers = []
    log_sf_values = []
    for k in range(len(bin_edges) - 1):
        lo, hi = bin_edges[k], bin_edges[k + 1]
        mask = (tau_list >= lo) & (tau_list < hi)
        if np.sum(mask) < 5:
            continue
        dm2_in_bin = dm2_list[mask]
        sf = np.median(dm2_in_bin)
        if sf <= 0:
            continue
        tau_center = np.sqrt(lo * hi)
        log_tau_centers.append(np.log10(tau_center))
        log_sf_values.append(np.log10(sf))

    if len(log_tau_centers) < 2:
        return np.nan

    log_tau_centers = np.array(log_tau_centers)
    log_sf_values = np.array(log_sf_values)
    slope, _ = np.polyfit(log_tau_centers, log_sf_values, 1)
    return float(slope)


def lomb_scargle_analysis(time_array, mag_array, magerr_array=None, catflag_array=None):
    """
    Lomb-Scargle 周期分析，只返回主峰 (period_1) 及其功率和 FAP，
    另外给出该主峰的 SDE 和振幅（ls_sde_top, ls_amplitude_top）。

    - 只使用 catflag == 0 的点
    - 周期 / 频率范围：
        * 最小周期 0.04 day
        * 最大频率不超过 2 × Nyquist 频率
    - 在选取频率格点时，避开以下周期范围：
        * 0.99–1.01 day
        * 0.495–0.505 day
    """
    result = {
        "period_1": np.nan,
        "power_1": np.nan,
        "fap_1": np.nan,
        "ls_sde_top": np.nan,
        "ls_amplitude_top": np.nan,
    }

    # 清理数据
    time_array = np.array(time_array)
    mag_array = np.array(mag_array)

    # 确保magerr_array是numpy数组（在使用索引之前）
    if magerr_array is not None:
        magerr_array = np.array(magerr_array)

    # 使用catflag过滤：只保留catflag==0的点
    if catflag_array is not None:
        catflag_array = np.array(catflag_array)
        if len(catflag_array) == len(mag_array):
            good_mask = catflag_array == 0
            # 确保good_mask是numpy布尔数组
            if not isinstance(good_mask, np.ndarray):
                good_mask = np.array(good_mask, dtype=bool)
            time_array = time_array[good_mask]
            mag_array = mag_array[good_mask]
            if magerr_array is not None and len(magerr_array) == len(good_mask):
                magerr_array = magerr_array[good_mask]

    # 移除NaN值
    valid_mask = ~(np.isnan(time_array) | np.isnan(mag_array))
    # 确保valid_mask是numpy布尔数组
    if not isinstance(valid_mask, np.ndarray):
        valid_mask = np.array(valid_mask, dtype=bool)

    if magerr_array is not None:
        # magerr_array已经在上面转换为numpy数组，这里不需要再次转换
        if len(magerr_array) == len(valid_mask):
            valid_mask = valid_mask & ~np.isnan(magerr_array)
            # 确保valid_mask仍然是numpy布尔数组
            if not isinstance(valid_mask, np.ndarray):
                valid_mask = np.array(valid_mask, dtype=bool)

    time_clean = time_array[valid_mask]
    mag_clean = mag_array[valid_mask]

    if len(time_clean) < 4:
        return result

    if magerr_array is not None and len(magerr_array) == len(valid_mask):
        magerr_clean = magerr_array[valid_mask]
    else:
        magerr_clean = None

    # 长光变曲线下采样以加速 Lomb-Scargle
    max_pts = 400
    if len(time_clean) > max_pts:
        idx = np.linspace(0, len(time_clean) - 1, max_pts, dtype=int)
        time_clean = time_clean[idx]
        mag_clean = mag_clean[idx]
        if magerr_clean is not None:
            magerr_clean = magerr_clean[idx]

    # 如果没有误差，使用单位权重
    if magerr_clean is None or len(magerr_clean) == 0:
        magerr_clean = (
            np.ones_like(mag_clean) * np.std(mag_clean)
            if len(mag_clean) > 1
            else np.ones_like(mag_clean) * 0.01
        )

    if LombScargle is not None:
        try:
            # 使用 astropy 的 LombScargle
            ls = LombScargle(time_clean, mag_clean, dy=magerr_clean)

            # 周期 / 频率范围设置
            # 最小周期 0.025 day（对应最大频率的一个限制）
            min_period = 0.025  # day

            # 估计采样间隔（使用中位数），计算 Nyquist 频率 ~ 0.5 / median_dt
            dt = (
                np.median(np.diff(np.sort(time_clean)))
                if len(time_clean) > 1
                else np.nan
            )
            if np.isnan(dt) or dt <= 0:
                # 退化情况：使用一个保守的 dt
                dt = 0.02  # 约 30 分钟
            nyquist_freq = 0.5 / dt
            max_frequency_nyquist = 2.0 * nyquist_freq  # 不超过 2 × Nyquist

            # 同时不让频率太高（对应最小周期 0.04）
            max_frequency_period = 1.0 / min_period
            max_frequency = min(max_frequency_nyquist, max_frequency_period)

            # 最小频率：至少覆盖整个基线的一个周期
            baseline = np.ptp(time_clean)
            min_frequency = 1.0 / baseline if baseline > 0 else 1.0 / 1000.0

            # 抑制警告
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                warnings.filterwarnings("ignore", module="astropy")

                frequency, power = ls.autopower(
                    minimum_frequency=min_frequency,
                    maximum_frequency=max_frequency,
                    samples_per_peak=3,
                )

            if frequency is None or len(frequency) == 0:
                return result

            # 避开 0.99–1.01 day 和 0.495–0.505 day 的周期区间
            period_array = 1.0 / frequency
            avoid_mask = ((period_array > 0.99) & (period_array < 1.01)) | (
                (period_array > 0.495) & (period_array < 0.505)
            )

            use_mask = ~avoid_mask
            if not np.any(use_mask):
                # 如果全被滤掉，退一步使用原始频率数组
                use_mask = np.ones_like(frequency, dtype=bool)

            freq_use = frequency[use_mask]
            power_use = power[use_mask]

            if len(freq_use) == 0:
                return result

            # 只取功率最高的主峰
            idx_max = np.argmax(power_use)
            best_freq = freq_use[idx_max]
            best_power = power_use[idx_max]

            if best_freq <= 0:
                return result

            best_period = 1.0 / best_freq
            result["period_1"] = best_period
            result["power_1"] = best_power

            # 计算 FAP（False Alarm Probability）
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=RuntimeWarning)
                    fap = ls.false_alarm_probability(best_power)
                result["fap_1"] = fap
            except Exception:
                result["fap_1"] = np.nan

            # 计算 SDE（Signal Detection Efficiency）: (P_peak - median(P)) / std(P)
            if len(power_use) > 1:
                median_power = np.median(power_use)
                std_power = np.std(power_use)
                if std_power > 0:
                    sde = (best_power - median_power) / std_power
                else:
                    sde = np.nan
                result["ls_sde_top"] = sde

            # 计算主频率处的振幅：使用模型的峰-峰值
            try:
                model_flux = ls.model(time_clean, best_freq)
                if len(model_flux) > 0:
                    amp = np.max(model_flux) - np.min(model_flux)
                    result["ls_amplitude_top"] = amp
            except Exception:
                # 如果模型拟合失败，则保持 NaN
                pass

        except Exception as e:
            print(f"Lomb-Scargle analysis failed: {e}")

    return result


def extract_time_features(time_array, mag_array, catflag_array=None):
    """提取时间相关特征"""
    if len(time_array) == 0:
        return {
            "duration": np.nan,
        }

    time_array = np.array(time_array)
    mag_array = np.array(mag_array)

    # 使用catflag过滤
    if catflag_array is not None:
        catflag_array = np.array(catflag_array)
        if len(catflag_array) == len(time_array):
            good_mask = catflag_array == 0
            time_array = time_array[good_mask]
            mag_array = mag_array[good_mask]

    time_array = time_array[~np.isnan(time_array)]

    if len(time_array) == 0:
        return {
            "duration": np.nan,
        }

    duration = np.ptp(time_array) if len(time_array) > 0 else np.nan

    return {
        "duration": duration,
    }


def extract_features_for_band(df_band, band_name):
    """
    为单个波段提取所有特征，并添加波段后缀
    """
    if len(df_band) == 0:
        feature_names = [
            "nepochs",
            "nFineObs",
            "max_mag",
            "min_mag",
            "amplitude",
            "median_mag",
            "q25_mag",
            "q75_mag",
            "p90_mag",
            "p10_mag",
            "p97.5_mag",
            "p2.5_mag",
            "mean_mag",
            "std_mag",
            "mean_magerr",
            "duration",
            "skew_mag",
            "kurtosis_mag",
            "super_variance_count",
            "peak_count",
            "j_mag",
            "k_mag",
            "abbe",
            "sfi",
            "period_1",
            "power_1",
            "fap_1",
            "ls_sde_top",
            "ls_amplitude_top",
        ]
        return {f"{name}_{band_name}": np.nan for name in feature_names}

    # 提取数据
    time_array = (
        df_band["hmjd"].values
        if "hmjd" in df_band.columns
        else (
            df_band["mjd"].values
            if "mjd" in df_band.columns
            else np.arange(len(df_band))
        )
    )
    mag_array = df_band["mag"].values
    magerr_array = df_band["magerr"].values if "magerr" in df_band.columns else None
    catflag_array = (
        df_band["catflags"].values if "catflags" in df_band.columns else None
    )

    # 基本统计特征（传入magerr_array）
    basic_stats = extract_basic_statistics(mag_array, magerr_array, catflag_array)

    # 时间特征
    time_features = extract_time_features(time_array, mag_array, catflag_array)

    # 天文特征
    astro_features = extract_astronomical_features(mag_array, time_array, catflag_array)

    # Stetson J和K统计量
    j_stat, k_stat = calculate_jk_statistics(mag_array, magerr_array, catflag_array)
    stetson_features = {"j_mag": j_stat, "k_mag": k_stat}

    # Abbe（Gaia 方法）
    abbe_val = calculate_abbe(time_array, mag_array, catflag_array)
    stetson_features["abbe"] = abbe_val

    # 结构函数指数 SFI
    sfi_val = calculate_structure_function_index(
        time_array, mag_array, catflag_array
    )
    stetson_features["sfi"] = sfi_val

    # Lomb-Scargle周期分析
    lomb_features = lomb_scargle_analysis(
        time_array, mag_array, magerr_array, catflag_array
    )

    # 合并所有特征并添加波段后缀
    all_features = {
        **basic_stats,
        **time_features,
        **astro_features,
        **stetson_features,
        **lomb_features,
    }
    features_with_suffix = {
        f"{key}_{band_name}": value for key, value in all_features.items()
    }

    return features_with_suffix


def calculate_color_features(df):
    """
    计算颜色特征：zg_mag - zr_mag, zr_mag - zi_mag, zg_mag - zi_mag
    使用平均星等
    """
    color_features = {
        "color_zg_zr": np.nan,
        "color_zr_zi": np.nan,
        "color_zg_zi": np.nan,
    }

    if "band" not in df.columns:
        return color_features

    # 只使用catflags==0的点
    df_clean = df[df["catflags"] == 0] if "catflags" in df.columns else df

    # 计算各波段的平均星等
    mean_mags = {}
    for band in ["zg", "zr", "zi"]:
        df_band = df_clean[df_clean["band"] == band]
        if len(df_band) > 0:
            mags = df_band["mag"].values
            mags = mags[~np.isnan(mags)]
            if len(mags) > 0:
                mean_mags[band] = np.mean(mags)

    # 计算颜色
    if "zg" in mean_mags and "zr" in mean_mags:
        color_features["color_zg_zr"] = mean_mags["zg"] - mean_mags["zr"]

    if "zr" in mean_mags and "zi" in mean_mags:
        color_features["color_zr_zi"] = mean_mags["zr"] - mean_mags["zi"]

    if "zg" in mean_mags and "zi" in mean_mags:
        color_features["color_zg_zi"] = mean_mags["zg"] - mean_mags["zi"]

    return color_features


def extract_features_from_lightcurve(lightcurve_path):
    """从光变曲线CSV文件中提取多波段特征"""
    try:
        # 读取光变曲线数据
        df_lc = pd.read_csv(lightcurve_path)

        # 检查必需的列
        required_cols = ["hmjd", "mag", "magerr"]
        if not all(col in df_lc.columns for col in required_cols):
            # 尝试使用mjd替代hmjd
            if "mjd" in df_lc.columns:
                required_cols = ["mjd", "mag", "magerr"]
            else:
                print(f"Warning: Missing required columns in {lightcurve_path}")
                return None

        # 检查是否有band列
        has_band = "band" in df_lc.columns

        if has_band:
            # 多波段数据：为每个波段分别提取特征
            all_features = {}

            # 获取所有波段
            bands = df_lc["band"].unique() if "band" in df_lc.columns else []

            # 为每个波段提取特征
            for band in ["zg", "zr", "zi"]:
                if band in bands:
                    df_band = df_lc[df_lc["band"] == band].copy()
                    band_features = extract_features_for_band(df_band, band)
                    all_features.update(band_features)
                else:
                    feature_names = [
                        "nepochs",
                        "nFineObs",
                        "max_mag",
                        "min_mag",
                        "amplitude",
                        "median_mag",
                        "q25_mag",
                        "q75_mag",
                        "p90_mag",
                        "p10_mag",
                        "p97.5_mag",
                        "p2.5_mag",
                        "mean_mag",
                        "std_mag",
                        "mean_magerr",
                        "duration",
                        "skew_mag",
                        "kurtosis_mag",
                        "super_variance_count",
                        "peak_count",
                        "j_mag",
                        "k_mag",
                        "abbe",
                        "sfi",
                        "period_1",
                        "power_1",
                        "fap_1",
                        "ls_sde_top",
                        "ls_amplitude_top",
                    ]
                    for name in feature_names:
                        all_features[f"{name}_{band}"] = np.nan

            # 计算颜色特征
            color_features = calculate_color_features(df_lc)
            all_features.update(color_features)

        else:
            # 单波段数据：使用原来的逻辑，但不添加后缀（保持兼容性）
            # 或者可以添加一个默认后缀，这里我们假设是zg
            df_band = df_lc.copy()
            band_features = extract_features_for_band(df_band, "zg")
            all_features = band_features

            feature_names = [
                "nepochs",
                "nFineObs",
                "max_mag",
                "min_mag",
                "amplitude",
                "median_mag",
                "q25_mag",
                "q75_mag",
                "p90_mag",
                "p10_mag",
                "p97.5_mag",
                "p2.5_mag",
                "mean_mag",
                "std_mag",
                "mean_magerr",
                "duration",
                "skew_mag",
                "kurtosis_mag",
                "super_variance_count",
                "peak_count",
                "j_mag",
                "k_mag",
                "abbe",
                "sfi",
                "period_1",
                "power_1",
                "fap_1",
                "ls_sde_top",
                "ls_amplitude_top",
            ]
            for band in ["zr", "zi"]:
                for name in feature_names:
                    all_features[f"{name}_{band}"] = np.nan

            all_features.update(
                {
                    "color_zg_zr": np.nan,
                    "color_zr_zi": np.nan,
                    "color_zg_zi": np.nan,
                }
            )

        # 银经 l 和银纬 b（优先从 CSV 列读 ra/dec，否则从文件名解析）
        ra_val, dec_val = None, None
        ra_col = next(
            (c for c in ["ra", "objra", "RA", "magra", "ra_deg"] if c in df_lc.columns),
            None,
        )
        dec_col = next(
            (c for c in ["dec", "objdec", "DEC", "magdec", "dec_deg"] if c in df_lc.columns),
            None,
        )
        if ra_col and dec_col:
            ra_val = df_lc[ra_col].iloc[0] if len(df_lc) > 0 else None
            dec_val = df_lc[dec_col].iloc[0] if len(df_lc) > 0 else None
            if not (np.isfinite(ra_val) and np.isfinite(dec_val)):
                ra_val, dec_val = None, None
        if ra_val is None or dec_val is None:
            ra_val, dec_val = parse_radec_from_filename(lightcurve_path)
        l_val, b_val = icrs_to_galactic(ra_val, dec_val)
        all_features["l"] = l_val
        all_features["b"] = b_val
        # 必须得到有效 l、b，否则报错
        if not (np.isfinite(l_val) and np.isfinite(b_val)):
            raise ValueError(
                f"l/b 无法计算: 未找到有效 ra/dec。"
                f" 请确认光变 CSV 含 ra/dec 列，或文件名含坐标 "
                f"(如 raXXX_decYYY 或 ..._ra_dec_xxx)。文件: {lightcurve_path}"
            )

        return all_features

    except Exception as e:
        print(f"Error extracting features from {lightcurve_path}: {e}")
        import traceback

        traceback.print_exc()
        return None


def extract_object_ids_from_dir(base_dir):
    """从目录中提取以数字开头的 objectid（来自文件名如 123456789_...png）"""
    object_ids = set()
    if not os.path.exists(base_dir):
        return object_ids
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.endswith(".png"):
                match = re.match(r"(\d+)_", file)
                if match:
                    object_id = match.group(1)
                    object_ids.add(object_id)
    return object_ids


def find_csv_file_for_objectid(csv_dir, objectid):
    """在CSV目录中查找匹配的CSV文件（文件名以objectid_开头）"""
    csv_files = list(Path(csv_dir).glob(f"{objectid}_*.csv"))
    if len(csv_files) > 0:
        return str(csv_files[0])
    return None


def _extract_one(args):
    """单源特征提取，供多进程调用。args = (objectid, csv_path)。成功返回 (objectid, features_dict)，否则 None。"""
    objectid, csv_file = args
    if not os.path.exists(csv_file):
        return None
    features = extract_features_from_lightcurve(csv_file)
    if features is None:
        return None
    return (objectid, features)


def extract_features_for_selected_sources(index_file, output_csv_path, n_jobs=None):
    """
    从multi_band_index.csv中读取源，提取特征
    跳过没有路径的源
    """
    # 1. 读取星表
    print("Reading index file...")
    df_index = pd.read_csv(index_file)
    print(f"Total sources in index: {len(df_index)}")

    # 2. 筛选有路径的源
    df_index = df_index[df_index["path"].notna() & (df_index["path"] != "")].copy()
    print(f"Sources with valid paths: {len(df_index)}")

    # 3. 创建结果DataFrame
    results = []

    base_feature_columns = [
        "nepochs",
        "nFineObs",
        "max_mag",
        "min_mag",
        "amplitude",
        "median_mag",
        "q25_mag",
        "q75_mag",
        "p90_mag",
        "p10_mag",
        "p97.5_mag",
        "p2.5_mag",
        "mean_mag",
        "std_mag",
        "mean_magerr",
        "duration",
        "skew_mag",
        "kurtosis_mag",
        "super_variance_count",
        "peak_count",
        "j_mag",
        "k_mag",
        "abbe",
        "sfi",
        "period_1",
        "power_1",
        "fap_1",
        "ls_sde_top",
        "ls_amplitude_top",
    ]

    feature_columns = []
    for band in ["zg", "zr", "zi"]:
        for col in base_feature_columns:
            feature_columns.append(f"{col}_{band}")

    feature_columns.extend([
        "color_zg_zr", "color_zr_zi", "color_zg_zi", "l", "b",
    ])
    all_columns = ["objectid"] + feature_columns

    # 断点续传：已存在输出则跳过对应 objectid
    done_ids = set()
    need_header = True
    if os.path.isfile(output_csv_path):
        try:
            existing = pd.read_csv(output_csv_path, usecols=["objectid"])
            done_ids = set(existing["objectid"].astype(str).dropna())
            need_header = False
            print(f"Resume: {len(done_ids)} sources already in {output_csv_path}, skip them.")
        except Exception as e:
            print(f"Could not load existing output for resume: {e}")

    # 4. 并行处理（只处理未完成的）
    if n_jobs is None:
        n_jobs = N_JOBS
    n_jobs = max(1, min(n_jobs, 64))
    full_list = [
        (str(row["objectid"]), row["path"])
        for _, row in df_index.iterrows()
    ]
    task_list = [(oid, p) for oid, p in full_list if oid not in done_ids]
    total_tasks = len(task_list)
    total_all = len(full_list)
    print(
        f"To process: {total_tasks} (total {total_all}), save every {SAVE_EVERY} rows."
    )
    print(f"Starting {n_jobs} workers (parallel extract)...")

    processed_count = 0
    with Pool(processes=n_jobs) as pool:
        iterator = pool.imap_unordered(_extract_one, task_list, chunksize=1)
        for out in tqdm(
            iterator,
            total=total_tasks,
            desc="Extract",
            unit="src",
            ncols=80,
        ):
            if out is not None:
                objectid, features = out
                result_row = {"objectid": objectid}
                for col in feature_columns:
                    result_row[col] = features.get(col, np.nan)
                results.append(result_row)
                processed_count += 1
                # 每隔 SAVE_EVERY 条追加写入一次
                if len(results) >= SAVE_EVERY:
                    df_batch = pd.DataFrame(results, columns=all_columns)
                    df_batch.to_csv(
                        output_csv_path,
                        mode="a",
                        header=need_header,
                        index=False,
                    )
                    need_header = False
                    results = []

    # 5. 写入剩余结果
    if results:
        df_batch = pd.DataFrame(results, columns=all_columns)
        df_batch.to_csv(
            output_csv_path,
            mode="a",
            header=need_header,
            index=False,
        )
    total_in_file = len(done_ids) + processed_count
    failed_or_skipped = total_tasks - processed_count
    print(f"\nProcessing completed:")
    print(f"  This run: ok={processed_count}, failed/skipped={failed_or_skipped}")
    print(f"  Total in output file: {total_in_file}")
    print(f"  Results: {output_csv_path}")

    result_df = (
        pd.read_csv(output_csv_path)
        if os.path.isfile(output_csv_path)
        else pd.DataFrame(columns=all_columns)
    )
    return result_df


def _scan_one_folder(args):
    """扫描单个 ztf_* 目录，返回 [(key, path), ...]。供多进程建索引。"""
    root_str, folder_name = args
    pat = re.compile(r"ztf_(\d+)_c(\d+)_q(\d+)_dr23", re.I)
    m = pat.match(folder_name)
    if not m:
        return []
    f, c, q = m.group(1), m.group(2), m.group(3)
    folder = Path(root_str) / folder_name
    if not folder.is_dir():
        return []
    out = []
    for csv_path in folder.glob("*.csv"):
        try:
            objectid = csv_path.stem.split("_")[0]
        except Exception:
            continue
        key = (str(objectid), str(int(f)), str(int(c)), str(int(q)))
        out.append((key, str(csv_path)))
    return out


def _build_objectid_path_index(lightcurve_root, n_jobs=16):
    """扫描光变根目录（多进程扫各子目录），建立 (objectid, field, ccdid, qid) -> path。"""
    root = Path(lightcurve_root)
    if not root.is_dir():
        return {}
    pat = re.compile(r"ztf_(\d+)_c(\d+)_q(\d+)_dr23", re.I)
    folder_names = [
        p.name for p in root.iterdir()
        if p.is_dir() and pat.match(p.name)
    ]
    if not folder_names:
        return {}
    root_str = str(root)
    task_list = [(root_str, name) for name in folder_names]
    index = {}
    n_workers = min(n_jobs, len(task_list), 64)
    with Pool(processes=n_workers) as pool:
        for pairs in pool.imap_unordered(_scan_one_folder, task_list, chunksize=1):
            for key, path in pairs:
                if key not in index:
                    index[key] = path
    return index


def extract_features_from_sources_csv(
    sources_csv_path, output_csv_path, lightcurve_root=None, n_jobs=None
):
    """
    从已有特征表 CSV（如 gaia_criteria）中读取源列表；
    若有 path 列则直接用，否则需含 objectid, field, ccdid, qid，在 lightcurve_root 下解析 path。
    """
    print("Reading sources CSV...")
    df = pd.read_csv(sources_csv_path)
    print(f"  Loaded {len(df)} rows.")
    if "objectid_1" in df.columns:
        df = df.rename(columns={"objectid_1": "objectid"})
    if "objectid" not in df.columns:
        raise ValueError("sources CSV must have objectid (or objectid_1)")

    if "path" in df.columns:
        df_index = df[["objectid", "path"]].dropna(subset=["path"])
        df_index = df_index[df_index["path"].astype(str).str.strip() != ""]
    else:
        # 无 path：先扫描光变目录建索引，再按 (objectid, field, ccdid, qid) 查表
        if lightcurve_root is None:
            lightcurve_root = FIELD_260_ROOT
        need = ["field", "ccdid", "qid"]
        if not all(c in df.columns for c in need):
            raise ValueError(
                "sources CSV has no 'path'; need objectid, field, ccdid, qid to resolve path"
            )
        print("Building path index (parallel scan lightcurve dirs)...")
        path_index = _build_objectid_path_index(
            lightcurve_root, n_jobs=n_jobs or N_JOBS
        )
        print(f"  Index size: {len(path_index)} paths.")
        def _norm_oid(oid):
            """与索引一致：objectid 用整数字符串，避免 CSV 读成 float 变成 '260101100041555.0' 导致查不到。"""
            if pd.isna(oid):
                return None
            try:
                return str(int(float(oid)))
            except (TypeError, ValueError):
                return str(oid)

        paths = []
        for _, row in df.iterrows():
            try:
                oid = _norm_oid(row["objectid"])
                if oid is None:
                    paths.append(None)
                    continue
                key = (
                    oid,
                    str(int(row["field"])),
                    str(int(row["ccdid"])),
                    str(int(row["qid"])),
                )
            except (TypeError, ValueError):
                paths.append(None)
                continue
            paths.append(path_index.get(key))
        df_index = df[["objectid"]].copy()
        df_index["path"] = paths
        df_index = df_index.dropna(subset=["path"])
    df_index = df_index.drop_duplicates(subset=["objectid"])
    if len(df_index) == 0:
        raise ValueError("no rows with valid path in sources CSV")
    fd, tmp_path = tempfile.mkstemp(suffix=".csv")
    try:
        os.close(fd)
        df_index.to_csv(tmp_path, index=False)
        return extract_features_for_selected_sources(
            tmp_path, output_csv_path, n_jobs=n_jobs or N_JOBS
        )
    finally:
        if os.path.isfile(tmp_path):
            os.unlink(tmp_path)


# 默认根目录：优先环境变量，其次脚本当前目录
_THIS_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_DIR = Path(
    os.environ.get("ZTF_BASE_DIR", str(_THIS_DIR))
).expanduser().resolve()


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Extract multi-band features from lightcurve CSV files."
    )
    parser.add_argument(
        "--mode",
        choices=("sources", "index"),
        default=os.environ.get("ZTF_EXTRACT_MODE", "sources"),
        help="`sources` reads a source catalog; `index` reads an objectid/path index CSV.",
    )
    parser.add_argument(
        "--base-dir",
        default=os.environ.get("ZTF_BASE_DIR", str(DEFAULT_BASE_DIR)),
        help="Base directory used for default input/output paths.",
    )
    parser.add_argument(
        "--sources-csv",
        default=os.environ.get("ZTF_SOURCES_CSV", ""),
        help="Source catalog CSV for sources mode.",
    )
    parser.add_argument(
        "--index-file",
        default=os.environ.get("ZTF_INDEX_FILE", ""),
        help="Index CSV with objectid/path columns for index mode.",
    )
    parser.add_argument(
        "--output-csv",
        default=os.environ.get("ZTF_OUTPUT_CSV", ""),
        help="Output feature CSV path.",
    )
    parser.add_argument(
        "--lightcurve-root",
        default=os.environ.get("ZTF_LIGHTCURVE_ROOT", ""),
        help="Lightcurve root directory used to resolve missing paths.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=N_JOBS,
        help="Worker count. Defaults to about 3/4 of available CPU resources.",
    )
    return parser


def main(argv=None):
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    base = Path(args.base_dir).expanduser().resolve()
    sources_csv = Path(args.sources_csv).expanduser() if args.sources_csv else (
        base / "sources_features_multi_band_gaia_criteria.csv"
    )
    index_file = Path(args.index_file).expanduser() if args.index_file else (
        base / "multi_band_index.csv"
    )
    lightcurve_root = (
        Path(args.lightcurve_root).expanduser()
        if args.lightcurve_root
        else base
    )
    output_csv = Path(args.output_csv).expanduser() if args.output_csv else (
        base / (
            "sources_features_multi_band.csv"
            if args.mode == "index"
            else "sources_features_multi_band_gaia_criteria_update.csv"
        )
    )
    n_jobs = max(1, int(args.n_jobs))

    if args.mode == "index":
        if not index_file.is_file():
            print(f"Error: Index file not found: {index_file}")
            return 1
        print("Mode: from index file")
        print(f"Index: {index_file}")
        print(f"Output: {output_csv}")
        print(f"Workers: {n_jobs}")
        extract_features_for_selected_sources(
            str(index_file), str(output_csv), n_jobs=n_jobs
        )
        print("\nDone.")
        return 0

    if not sources_csv.is_file():
        print(f"Error: sources CSV not found: {sources_csv}")
        return 1

    print("Mode: sources CSV")
    print(f"Sources: {sources_csv}")
    print(f"Lightcurve root: {lightcurve_root}")
    print(f"Output: {output_csv}")
    print(f"Workers: {n_jobs}")
    extract_features_from_sources_csv(
        str(sources_csv),
        str(output_csv),
        lightcurve_root=str(lightcurve_root),
        n_jobs=n_jobs,
    )
    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
