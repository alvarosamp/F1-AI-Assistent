"""Case de manutenção preditiva: RUL (vida útil restante) com incerteza calibrada.

Mesmo padrão do projeto de F1: modelo de degradação -> simulação Monte Carlo
-> calibração -> explicação. Roda em dados NASA C-MAPSS (se baixados em data/)
ou em dados sintéticos (--synthetic) para testar o pipeline sem download.

Uso:
    python src/rul.py --synthetic
    python src/rul.py --data data/CMAPSSData --subset FD001
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

RUL_CAP = 125  # padrão da literatura: RUL "saudável" saturada
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
COLS = ["unit", "cycle", "op1", "op2", "op3"] + SENSOR_COLS


def load_cmapss(folder: Path, subset: str = "FD001"):
    read = lambda name: pd.read_csv(folder / name, sep=r"\s+", header=None, names=COLS)
    train = read(f"train_{subset}.txt")
    test = read(f"test_{subset}.txt")
    rul_true = pd.read_csv(folder / f"RUL_{subset}.txt", header=None)[0].to_numpy()
    return train, test, rul_true


def make_synthetic(n_units: int = 100, seed: int = 0):
    """Motores sintéticos: sensores degradam até a falha, vida útil ~ N(200, 40)."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_units + 1):
        life = int(np.clip(rng.normal(200, 40), 120, 320))
        rate = rng.uniform(0.8, 1.2, size=len(SENSOR_COLS))
        for c in range(1, life + 1):
            wear = (c / life) ** 2
            s = rate * wear * 5 + rng.normal(0, 0.4, size=len(SENSOR_COLS))
            rows.append([u, c, 0, 0, 100, *s])
    return pd.DataFrame(rows, columns=COLS)


def add_rul(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["rul"] = (df.groupby("unit")["cycle"].transform("max") - df["cycle"]).clip(upper=RUL_CAP)
    return df


def features(df: pd.DataFrame, win: int = 10) -> pd.DataFrame:
    """Features só com passado (anti-vazamento): média/tendência móvel por motor."""
    g = df.groupby("unit")[SENSOR_COLS]
    roll = g.rolling(win, min_periods=1).mean().reset_index(level=0, drop=True)
    roll.columns = [f"{c}_m{win}" for c in SENSOR_COLS]
    slope = (df[SENSOR_COLS] - g.shift(win).bfill()) / win
    slope.columns = [f"{c}_d{win}" for c in SENSOR_COLS]
    return pd.concat([df[["cycle"]], df[SENSOR_COLS], roll, slope], axis=1).fillna(0.0)


def fit_with_residuals(X, y, groups, n_splits: int = 5):
    """Treina o modelo e coleta resíduos fora-da-amostra (por motor) p/ incerteza."""
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits).split(X, y, groups):
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=0)
        m.fit(X.iloc[tr], y.iloc[tr])
        oof[va] = m.predict(X.iloc[va])
    model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=0)
    model.fit(X, y)
    return model, (y.to_numpy() - oof), oof


def monte_carlo_rul(pred: np.ndarray, resid_by_bin: dict, bins: np.ndarray, n_sims=2000, seed=0):
    """Simula RUL = predição + resíduo amostrado do bin de predição similar (heteroscedástico)."""
    rng = np.random.default_rng(seed)
    out = np.empty((len(pred), n_sims))
    idx = np.clip(np.digitize(pred, bins) - 1, 0, len(bins) - 2)
    for i, b in enumerate(idx):
        out[i] = np.clip(pred[i] + rng.choice(resid_by_bin[b], n_sims), 0, RUL_CAP)
    return out


def prob_fail_within(sims: np.ndarray, horizon: int) -> np.ndarray:
    """P(RUL <= horizon): a probabilidade que o briefing/LLM vai explicar."""
    return (sims <= horizon).mean(axis=1)


def coverage(sims, y, level=0.8):
    lo, hi = np.quantile(sims, [(1 - level) / 2, 1 - (1 - level) / 2], axis=1)
    return float(((y >= lo) & (y <= hi)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--data", type=Path, default=Path("data/CMAPSSData"))
    ap.add_argument("--subset", default="FD001")
    a = ap.parse_args()

    if a.synthetic:
        df = make_synthetic(120)
        units = df["unit"].unique()
        test_units = units[-30:]
        # corta motores de teste em ponto aleatório e guarda RUL verdadeira
        rng = np.random.default_rng(1)
        test_rows, y_test, train_df = [], [], df[~df.unit.isin(test_units)]
        for u in test_units:
            d = df[df.unit == u]
            cut = int(rng.integers(40, len(d) - 5))
            test_rows.append(d.iloc[:cut])
            y_test.append(len(d) - cut)
        test = pd.concat(test_rows)
        y_test = np.array(y_test)
    else:
        train_df, test, y_test = load_cmapss(a.data, a.subset)

    # features calculadas sobre o histórico completo; pega o último ciclo de cada motor
    test_feat_df = test.copy()
    last_idx = test_feat_df.groupby("unit")["cycle"].idxmax()
    feats = features(test_feat_df).loc[last_idx]
    _run_with_feats(train_df, feats, y_test)


def _run_with_feats(train_df, feats_last, y_test):
    train = add_rul(train_df)
    X, y, g = features(train), train["rul"], train["unit"]
    model, resid, oof = fit_with_residuals(X, y, g)
    bins = np.quantile(oof, np.linspace(0, 1, 6)); bins[0], bins[-1] = -np.inf, np.inf
    b_idx = np.clip(np.digitize(oof, bins) - 1, 0, 4)
    resid_by_bin = {b: resid[b_idx == b] for b in range(5)}
    pred = model.predict(feats_last)
    sims = monte_carlo_rul(pred, resid_by_bin, bins)
    y_true = np.minimum(y_test, RUL_CAP)
    print(f"RMSE (último ciclo de cada motor): {np.sqrt(np.mean((pred - y_true) ** 2)):.2f}")
    for lvl in (0.5, 0.8, 0.9):
        print(f"Cobertura do intervalo {int(lvl*100)}%: {coverage(sims, y_true, lvl):.2f}  (ideal ≈ {lvl:.2f})")
    p30 = prob_fail_within(sims, 30)
    ev = (y_true <= 30).astype(float)
    print(f"Brier P(falha ≤30 ciclos): {np.mean((p30 - ev) ** 2):.4f} | baseline taxa-base: {np.mean((ev.mean() - ev) ** 2):.4f}")


if __name__ == "__main__":
    main()
