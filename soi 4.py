from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


FOLDER = Path(__file__).resolve().parent
CSV_FILE = FOLDER / "2322814_ALL_LATEST.csv"
OUT_FOLDER = FOLDER / "lab4_figures"
OUT_FOLDER.mkdir(exist_ok=True)

MAX_ACF_LAG = 10
IRWIN_CRITICAL = 1.30
ALPHA = 0.05


def load_from_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    required = ["GEO_NAME_SHORT", "DIM_TIME", "DIM_SEX", "DIM_AGE", "DIM_POP_WEALTH_QUINTILE", "RATE_PER_1000_N"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"В CSV не найдены нужные колонки: {missing}")
    mask = (
        (df["GEO_NAME_SHORT"].astype(str).str.lower() == "world") &
        (df["DIM_SEX"].astype(str).str.upper() == "TOTAL") &
        (df["DIM_AGE"].astype(str).str.upper() == "Y_LT5") &
        (df["DIM_POP_WEALTH_QUINTILE"].astype(str).str.upper() == "TOTAL") &
        (df["DIM_TIME"].between(2000, 2022))
    )
    result = df.loc[mask, ["DIM_TIME", "RATE_PER_1000_N"]].copy()
    result.columns = ["year", "u5mr"]
    result = result.drop_duplicates("year").sort_values("year").reset_index(drop=True)
    if len(result) < 15:
        raise ValueError(f"После фильтрации осталось {len(result)} уровней, нужно минимум 15.")
    result["year"] = result["year"].astype(int)
    return result


def serial_autocorrelation(y: np.ndarray, lag: int) -> float:
    mean = y.mean()
    return float(np.sum((y[:-lag] - mean) * (y[lag:] - mean)) / np.sum((y - mean) ** 2))


def calculate_acf(y: np.ndarray) -> pd.DataFrame:
    n = len(y)
    low = -1/n - 2/np.sqrt(n)
    up = -1/n + 2/np.sqrt(n)
    rows = []
    for k in range(1, MAX_ACF_LAG + 1):
        r = serial_autocorrelation(y, k)
        rows.append({"lag": k, "autocorrelation": r, "lower_bound": low, "upper_bound": up, "significant": r < low or r > up})
    return pd.DataFrame(rows)


def fit_trend_models(y: np.ndarray) -> dict:
    n = len(y)
    t = np.arange(1, n + 1)
    tss = np.sum((y - y.mean()) ** 2)
    models = {}
    for deg in [1, 2, 3]:
        coeffs = np.polyfit(t, y, deg)
        fitted = np.polyval(coeffs, t)
        rss = np.sum((y - fitted) ** 2)
        k = deg + 1
        r2 = 1 - rss / tss
        r2_adj = 1 - (1 - r2) * (n - 1) / (n - k)
        models[f"Полином {deg}-го порядка"] = {"coeffs": coeffs, "fitted": fitted, "r2": r2, "r2_adj": r2_adj, "rmse": np.sqrt(rss/n), "mae": np.mean(np.abs(y-fitted))}
    log_c = np.polyfit(t, np.log(y), 1)
    fitted = np.exp(log_c[1]) * np.exp(log_c[0] * t)
    rss = np.sum((y - fitted) ** 2)
    r2 = 1 - rss / tss
    models["Показательная"] = {"coeffs": log_c, "fitted": fitted, "r2": r2, "r2_adj": 1 - (1 - r2) * (n - 1) / (n - 2), "rmse": np.sqrt(rss/n), "mae": np.mean(np.abs(y-fitted))}
    return models


def durbin_watson(residuals: np.ndarray) -> float:
    return float(np.sum(np.diff(residuals) ** 2) / np.sum(residuals ** 2))


def savefig(fig, filename: str) -> None:
    path = OUT_FOLDER / filename
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Сохранён: {path}")
    plt.close(fig)


def make_figures(years: np.ndarray, y: np.ndarray) -> None:
    t = np.arange(1, len(y) + 1)
    trend = np.polyval(np.polyfit(t, y, 2), t)
    series = pd.Series(y, index=years)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(years, y, edgecolor="black", linewidth=0.5)
    ax.set_title("Смертность детей до 5 лет, мир, 2000-2022 гг.")
    ax.set_xlabel("Год"); ax.set_ylabel("Смертей на 1 000 живорождённых")
    ax.grid(True, axis="y", linestyle=":", alpha=0.7)
    savefig(fig, "fig01_bar_series.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(years, y, marker="o", label="Исходный ряд")
    ax.plot(years, series.rolling(3, center=True).mean(), marker="s", label="СС-3")
    ax.plot(years, series.rolling(5, center=True).mean(), marker="^", label="СС-5")
    ax.plot(years, series.rolling(7, center=True).mean(), marker="D", label="СС-7")
    ax.plot(years, trend, linestyle="--", label="Квадратичный тренд")
    ax.set_title("Исходный ряд, скользящие средние и тренд")
    ax.set_xlabel("Год"); ax.set_ylabel("Смертей на 1 000 живорождённых")
    ax.grid(True, linestyle=":", alpha=0.7); ax.legend(frameon=False)
    savefig(fig, "fig02_smoothing.png")

    changes = np.diff(y)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(years[1:], changes, edgecolor="black", linewidth=0.5)
    ax.axhline(changes.mean(), linestyle="--", label=f"Среднее = {changes.mean():.3f}")
    ax.axhline(0, linewidth=0.8)
    ax.set_title("Цепные изменения временного ряда")
    ax.set_xlabel("Год"); ax.set_ylabel("Изменение к предыдущему году")
    ax.grid(True, axis="y", linestyle=":", alpha=0.7); ax.legend(frameon=False)
    savefig(fig, "fig03_chain_changes.png")

    acf = calculate_acf(y)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(acf["lag"], acf["autocorrelation"], edgecolor="black", linewidth=0.5)
    ax.axhline(acf["upper_bound"].iloc[0], linestyle="--", label="95% границы")
    ax.axhline(acf["lower_bound"].iloc[0], linestyle="--")
    ax.axhline(0, linewidth=0.8)
    ax.set_title("Коррелограмма временного ряда")
    ax.set_xlabel("Лаг k"); ax.set_ylabel("r_k")
    ax.grid(True, axis="y", linestyle=":", alpha=0.7); ax.legend(frameon=False)
    savefig(fig, "fig04_acf.png")

    resid = y - trend
    cycle = pd.Series(resid, index=years).rolling(5, center=True).mean()
    random = resid - cycle

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(years, y, marker="o", label="Исходный ряд")
    ax.plot(years, trend, linestyle="--", label="Тренд T_t")
    ax.set_title("Выделение трендовой составляющей")
    ax.set_xlabel("Год"); ax.set_ylabel("Смертей на 1 000 живорождённых")
    ax.grid(True, linestyle=":", alpha=0.7); ax.legend(frameon=False)
    savefig(fig, "fig05_trend.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(years, resid, marker="o", label="y_t - T_t")
    ax.plot(years, cycle, marker="s", label="Циклическая C_t (СС-5)")
    ax.axhline(0, linewidth=0.8)
    ax.set_title("Циклическая составляющая")
    ax.set_xlabel("Год"); ax.set_ylabel("Отклонение")
    ax.grid(True, linestyle=":", alpha=0.7); ax.legend(frameon=False)
    savefig(fig, "fig06_cycle.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(years, random, marker="o", label="Остаточная R_t")
    ax.axhline(0, linewidth=0.8)
    ax.set_title("Остаточная компонента после выделения тренда и цикла")
    ax.set_xlabel("Год"); ax.set_ylabel("Отклонение")
    ax.grid(True, linestyle=":", alpha=0.7); ax.legend(frameon=False)
    savefig(fig, "fig07_remainder.png")

    lam = np.abs(np.diff(y)) / y.std(ddof=1)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(years[1:], lam, edgecolor="black", linewidth=0.5)
    ax.axhline(IRWIN_CRITICAL, linestyle="--", label=f"λкр = {IRWIN_CRITICAL}")
    ax.set_title("Проверка аномальных уровней методом Ирвина")
    ax.set_xlabel("Год"); ax.set_ylabel("λ_t")
    ax.grid(True, axis="y", linestyle=":", alpha=0.7); ax.legend(frameon=False)
    savefig(fig, "fig08_irwin.png")

    models = fit_trend_models(y)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(years, y, marker="o", linewidth=2, label="Исходный ряд")
    for name, info in models.items():
        ax.plot(years, info["fitted"], label=f"{name}: R²={info['r2']:.4f}")
    ax.set_title("Сравнение моделей линии тренда")
    ax.set_xlabel("Год"); ax.set_ylabel("Смертей на 1 000 живорождённых")
    ax.grid(True, linestyle=":", alpha=0.7); ax.legend(frameon=False, fontsize=8)
    savefig(fig, "fig09_models.png")

    best = models["Полином 2-го порядка"]
    residuals = y - best["fitted"]
    sigma_e = residuals.std(ddof=1)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(years, residuals, marker="o", label="e_t = y_t - ŷ_t")
    ax.axhline(0, linewidth=0.8)
    ax.axhline(2*sigma_e, linestyle="--", label="+2σ")
    ax.axhline(-2*sigma_e, linestyle="--", label="-2σ")
    ax.set_title("Остатки квадратичной модели")
    ax.set_xlabel("Год"); ax.set_ylabel("Остаток")
    ax.grid(True, linestyle=":", alpha=0.7); ax.legend(frameon=False)
    savefig(fig, "fig10_residuals.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(residuals, bins=7, edgecolor="black", density=True, label="Гистограмма")
    xg = np.linspace(residuals.min()-0.5, residuals.max()+0.5, 300)
    ax.plot(xg, stats.norm.pdf(xg, residuals.mean(), sigma_e), label="Нормальная кривая")
    ax.set_title("Гистограмма остатков")
    ax.set_xlabel("Остаток"); ax.set_ylabel("Плотность")
    ax.grid(True, axis="y", linestyle=":", alpha=0.7); ax.legend(frameon=False)
    savefig(fig, "fig11_residuals_hist.png")


def print_results(years: np.ndarray, y: np.ndarray) -> None:
    print(f"n = {len(y)}, период {years[0]}-{years[-1]}")
    print(f"Начало: {y[0]:.3f}; конец: {y[-1]:.3f}; изменение: {y[-1]-y[0]:.3f}")
    print("Автокорреляции:")
    print(calculate_acf(y).to_string(index=False))
    models = fit_trend_models(y)
    print("Модели тренда:")
    for name, info in models.items():
        print(f"{name}: R²={info['r2']:.6f}, R²_adj={info['r2_adj']:.6f}, RMSE={info['rmse']:.3f}, MAE={info['mae']:.3f}")
    best = models["Полином 2-го порядка"]
    a2, a1, a0 = best["coeffs"]
    print(f"Выбранная модель: y = {a0:.4f} {a1:+.4f}*t {a2:+.6f}*t^2")
    resid = y - best["fitted"]
    print(f"Шапиро-Уилк: {stats.shapiro(resid)}")
    print(f"Дарбин-Уотсон по остаткам: {durbin_watson(resid):.3f}")


def main():
    df = load_from_csv(CSV_FILE)
    years = df["year"].to_numpy()
    y = df["u5mr"].to_numpy(dtype=float)
    print_results(years, y)
    make_figures(years, y)
    print(f"Готово. Графики сохранены в {OUT_FOLDER}")

if __name__ == "__main__":
    main()
