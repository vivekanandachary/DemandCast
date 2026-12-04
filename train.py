# DemandCast - demand forecasting for the next 14 days
# Run with: python train.py

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

# xgboost is optional
try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

SKUS = ["Rice 5kg", "Biscuits", "Shampoo", "Cooking Oil", "Soft Drink", "Detergent"]
BASE_SALES = [120, 200, 60, 90, 150, 75]       # normal daily sales for each product
MAX_HORIZON = 14

# fixed holidays as (month, day)
HOLIDAYS = [(1, 1), (1, 26), (8, 15), (10, 2), (11, 12), (12, 25)]

FEATURES = ["sku_code", "horizon", "last_sales", "mean_7", "mean_28", "std_7",
            "day_of_week", "month", "is_holiday", "promo"]


def is_holiday(date):
    return int((date.month, date.day) in HOLIDAYS)


def make_data(days=1000):
    """Fake daily sales for every product."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2023-01-01", periods=days)
    rows = []

    for code, name in enumerate(SKUS):
        base = BASE_SALES[code]

        # promotions: a few 5 day periods spread through the data
        promo = np.zeros(days, dtype=int)
        for start in rng.choice(days - 5, 25, replace=False):
            promo[start:start + 5] = 1

        for i, date in enumerate(dates):
            sales = base * (1 + 0.0003 * i)                       # slow growth
            sales *= 1 + 0.15 * np.sin(2 * np.pi * date.dayofyear / 365)   # yearly pattern
            if date.dayofweek >= 5:                                # weekends are busier
                sales *= 1.25
            if promo[i] == 1:
                sales *= 1.35
            if is_holiday(date):
                sales *= 1.4
            sales *= rng.normal(1, 0.1)                            # random noise
            rows.append([date, name, code, round(max(sales, 0)), promo[i], is_holiday(date)])

    return pd.DataFrame(rows, columns=["date", "sku", "sku_code", "sales", "promo", "holiday"])


def make_row(history, target_date, promo, sku_code, horizon):
    """history = list of sales up to today. Builds the inputs used to
    predict the sales 'horizon' days from today."""
    last_week = history[-7:]
    last_month = history[-28:]
    return {
        "sku_code": sku_code,
        "horizon": horizon,
        "last_sales": history[-1],
        "mean_7": np.mean(last_week),
        "mean_28": np.mean(last_month),
        "std_7": np.std(last_week),
        "day_of_week": target_date.dayofweek,
        "month": target_date.month,
        "is_holiday": is_holiday(target_date),
        "promo": promo,
    }


def make_training_rows(df):
    rows = []
    for code in range(len(SKUS)):
        part = df[df["sku_code"] == code].reset_index(drop=True)
        sales = part["sales"].tolist()
        dates = part["date"].tolist()
        promos = part["promo"].tolist()

        for today in range(28, len(part) - MAX_HORIZON):
            for h in range(1, MAX_HORIZON + 1):
                row = make_row(sales[:today + 1], dates[today + h], promos[today + h], code, h)
                row["target_date"] = dates[today + h]
                row["actual"] = sales[today + h]
                # what happened exactly a week (or two) before the target day
                weeks_back = 7 * ((h + 6) // 7)
                row["naive"] = sales[today + h - weeks_back]
                rows.append(row)
    return pd.DataFrame(rows)


def wmape(actual, predicted):
    # weighted mean absolute percentage error
    return float(np.abs(actual - predicted).sum() / actual.sum())


def train_model():
    df = make_data()
    rows = make_training_rows(df)

    # split by the date we are predicting: 70% / 15% / 15%
    dates = sorted(rows["target_date"].unique())
    cut1 = dates[int(len(dates) * 0.70)]
    cut2 = dates[int(len(dates) * 0.85)]
    train = rows[rows["target_date"] < cut1]
    val = rows[(rows["target_date"] >= cut1) & (rows["target_date"] < cut2)]
    test = rows[rows["target_date"] >= cut2]

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=60, min_samples_leaf=10,
                                               random_state=1, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08,
                                                           random_state=1),
    }
    if XGBRegressor is not None:
        models["XGBoost"] = XGBRegressor(n_estimators=250, max_depth=5,
                                         learning_rate=0.07, random_state=1)
    else:
        print("XGBoost not installed, skipping")

    best_name, best_model, best_error = None, None, 999
    for name, model in models.items():
        model.fit(train[FEATURES], train["actual"])
        error = wmape(val["actual"], model.predict(val[FEATURES]))
        print(name, "- validation WMAPE:", round(error * 100, 2), "%")
        if error < best_error:
            best_name, best_model, best_error = name, model, error

    # two more models for a range: 10% low guess and 90% high guess
    low_model = HistGradientBoostingRegressor(loss="quantile", quantile=0.1, max_iter=150, random_state=1)
    high_model = HistGradientBoostingRegressor(loss="quantile", quantile=0.9, max_iter=150, random_state=1)
    low_model.fit(train[FEATURES], train["actual"])
    high_model.fit(train[FEATURES], train["actual"])

    pred = best_model.predict(test[FEATURES])
    low = low_model.predict(test[FEATURES])
    high = high_model.predict(test[FEATURES])
    inside = ((test["actual"] >= low) & (test["actual"] <= high)).mean()

    results = {
        "wmape": wmape(test["actual"], pred),
        "baseline_wmape": wmape(test["actual"], test["naive"]),
        "mae": float(np.abs(test["actual"] - pred).mean()),
        "inside_range": float(inside),
        "test_rows": len(test),
    }
    results["improvement"] = 1 - results["wmape"] / results["baseline_wmape"]

    # error for each day ahead
    by_day = {}
    for h in range(1, MAX_HORIZON + 1):
        part = test["horizon"] == h
        by_day[h] = wmape(test["actual"][part], pred[part.values])
    results["by_horizon"] = by_day

    # how much each input matters (shuffle one column and see how much worse it gets)
    importance = {}
    sample = test.sample(3000, random_state=1)
    base_error = wmape(sample["actual"], best_model.predict(sample[FEATURES]))
    for col in FEATURES:
        shuffled = sample.copy()
        shuffled[col] = np.random.default_rng(1).permutation(shuffled[col].values)
        importance[col] = wmape(sample["actual"], best_model.predict(shuffled[FEATURES])) - base_error

    return {"name": best_name, "model": best_model, "low": low_model, "high": high_model,
            "results": results, "importance": pd.Series(importance).clip(lower=0),
            "history": df}


def forecast(data, sku, promo_days=()):
    """Forecast the next 14 days after the end of the data.
    promo_days is a list of day numbers (1 to 14) that have a promotion."""
    df = data["history"]
    code = SKUS.index(sku)
    part = df[df["sku"] == sku]
    history = part["sales"].tolist()
    last_date = part["date"].iloc[-1]

    rows = []
    for h in range(1, MAX_HORIZON + 1):
        date = last_date + pd.Timedelta(days=h)
        promo = 1 if h in promo_days else 0
        rows.append(make_row(history, date, promo, code, h))
    X = pd.DataFrame(rows)[FEATURES]

    out = pd.DataFrame({
        "forecast": data["model"].predict(X),
        "low": data["low"].predict(X),
        "high": data["high"].predict(X),
    }, index=[last_date + pd.Timedelta(days=h) for h in range(1, MAX_HORIZON + 1)])
    out["low"] = np.minimum(out["low"], out["forecast"])
    out["high"] = np.maximum(out["high"], out["forecast"])
    return out.round(0)


if __name__ == "__main__":
    data = train_model()
    r = data["results"]
    print("\nBest model:", data["name"])
    print("WMAPE:", round(r["wmape"] * 100, 2), "%")
    print("WMAPE of last-week baseline:", round(r["baseline_wmape"] * 100, 2), "%")
    print("Improvement over baseline:", round(r["improvement"] * 100, 1), "%")
    print("Actual sales inside 10%-90% range:", round(r["inside_range"] * 100, 1), "%")
    joblib.dump(data, "model.joblib")
    print("Model saved")
