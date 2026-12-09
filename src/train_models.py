import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import statsmodels.formula.api as smf
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score,
                             roc_curve)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import LONG_STAY_DAYS, ROOT, TEST_START_YEAR, VALID_YEAR, load_model_table
from models import Calibrator, fit, gradient_boosting, logistic, predict, random_forest

warnings.filterwarnings("ignore")
OUT = ROOT / "data" / "processed" / "model"
FLAG_SHARE = 0.20


VARIANTS = {
    "All training years (2013-2022)": {},
    "Recent years only (2018-2022)": {"min_year_offset": 4},
    "Recency-weighted (each older year x0.8)": {"decay": 0.8},
    "Add animals in care at intake": {"extra_num": ["in_care"]},
    "Add intake year": {"extra_num": ["intake_year"]},
    "Add intake year + recency weights": {"extra_num": ["intake_year"], "decay": 0.8},
}


def fit_variant(variant, params, data):
    last = data["intake_year"].max()
    if "min_year_offset" in variant:
        data = data[data["intake_year"] >= last - variant["min_year_offset"]]
    weights = variant["decay"] ** (last - data["intake_year"]) if "decay" in variant else None
    return fit(gradient_boosting(**params, extra_num=variant.get("extra_num", ())), data, weights)


def scores(y, p, threshold=None):
    y = np.asarray(y)
    if threshold is None:
        threshold = np.quantile(p, 1 - FLAG_SHARE)
    flagged = p >= threshold
    return {"auc": roc_auc_score(y, p), "avg_precision": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "mean_predicted": float(np.mean(p)), "observed_rate": float(y.mean()),
            "recall_at_flag": float(y[flagged].sum() / y.sum()), "precision_at_flag": float(y[flagged].mean()),
            "share_flagged": float(flagged.mean())}


def tune(train, valid):
    rows, best = [], {}
    grids = {
        "Logistic regression": [dict(C=c, flexible_age=f) for c in [0.1, 0.3, 1.0, 3.0] for f in [False, True]],
        "Random forest": [dict(max_depth=d, min_samples_leaf=l) for d in [10, 16, None] for l in [10, 50]],
        "Gradient boosting": [dict(learning_rate=lr, max_leaf_nodes=n, min_samples_leaf=m, l2_regularization=r)
                              for lr, n, m, r in itertools.product([0.03, 0.1], [15, 31, 63], [20, 100], [0.0, 1.0])],
    }
    makers = {"Logistic regression": logistic, "Random forest": random_forest, "Gradient boosting": gradient_boosting}
    for family, grid in grids.items():
        for params in grid:
            t = time.time()
            fitted = fit(makers[family](**params), train)
            p = predict(fitted, valid)
            auc = roc_auc_score(valid["long_stay"], p)
            rows.append({"family": family, "params": json.dumps(params), "valid_auc": auc,
                         "valid_avg_precision": average_precision_score(valid["long_stay"], p), "seconds": time.time() - t})
            if family not in best or auc > best[family]["auc"]:
                best[family] = {"auc": auc, "params": params}
        print(f"tuned {family}: best valid AUC {best[family]['auc']:.3f}")
    return pd.DataFrame(rows), best, makers


def baseline_predictions(train, df):
    rate = train["long_stay"].mean()
    by_species = train.groupby("species")["long_stay"].mean()
    return {"Constant (overall rate)": np.full(len(df), rate), "Species rate (dog vs cat)": df["species"].map(by_species).to_numpy()}


def black_coat_effect(df):
    rows = []
    for species, g in df.groupby("species"):
        g = g.copy()
        top = g["primary_breed"].value_counts()
        g["breed"] = g["primary_breed"].where(g["primary_breed"].isin(top[top >= 500].index), "Other")
        raw_black, raw_other = g.loc[g["black"] == 1, "long_stay"].mean(), g.loc[g["black"] == 0, "long_stay"].mean()
        model = smf.logit("long_stay ~ black + C(age_group) + C(breed) + C(intake_type) + C(condition_group)"
                          " + C(fixed_at_intake) + C(sex) + C(name_type) + C(intake_year)", data=g).fit(disp=0)
        lo, hi = model.conf_int().loc["black"]
        rows.append({"species": species, "n": len(g), "long_stay_rate_black": raw_black, "long_stay_rate_other": raw_other,
                     "raw_odds_ratio": (raw_black / (1 - raw_black)) / (raw_other / (1 - raw_other)),
                     "adjusted_odds_ratio": float(np.exp(model.params["black"])), "ci_low": float(np.exp(lo)),
                     "ci_high": float(np.exp(hi)), "p_value": float(model.pvalues["black"])})
    return pd.DataFrame(rows)


def profile(df, groups):
    rows = []
    for var in ["species", "age_group", "intake_type", "condition_group", "name_type", "outcome_group"]:
        for name, mask in groups.items():
            shares = df.loc[mask, var].value_counts(normalize=True)
            for level, share in shares.items():
                rows.append({"variable": var, "level": level, "group": name, "share": share})
    return pd.DataFrame(rows).pivot_table(index=["variable", "level"], columns="group", values="share").fillna(0).reset_index()


def curve_points(y, p, kind, n=200):
    if kind == "roc":
        x, yv, _ = roc_curve(y, p)
    else:
        yv, x, _ = precision_recall_curve(y, p)
    idx = np.unique(np.linspace(0, len(x) - 1, n).astype(int))
    return x[idx], yv[idx]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, as_of = load_model_table()
    train, valid, test = (df[df["split"] == s] for s in ["train", "valid", "test"])
    results = {"as_of": str(as_of.date()), "long_stay_days": LONG_STAY_DAYS, "flag_share": FLAG_SHARE,
               "sizes": {s: {"n": int((df["split"] == s).sum()), "long_stay_rate": float(df.loc[df["split"] == s, "long_stay"].mean())}
                         for s in ["train", "valid", "test"]},
               "test_period": [str(test["intake_dt"].min().date()), str(test["intake_dt"].max().date())]}
    print(results["sizes"])

    tuning, best, makers = tune(train, valid)
    tuning.to_csv(OUT / "tuning.csv", index=False)

    valid_rows = [{"model": k, **scores(valid["long_stay"], v)} for k, v in baseline_predictions(train, valid).items()]
    for family, b in best.items():
        p = predict(fit(makers[family](**b["params"]), train), valid)
        valid_rows.append({"model": family, "params": json.dumps(b["params"]), **scores(valid["long_stay"], p)})
    plain = predict(fit(logistic(**{**best["Logistic regression"]["params"], "flexible_age": False}), train), valid)
    valid_rows.append({"model": "Logistic regression, straight-line age", **scores(valid["long_stay"], plain)})
    pd.DataFrame(valid_rows).to_csv(OUT / "comparison_valid.csv", index=False)

    final_family = max(best, key=lambda f: best[f]["auc"])
    gb_params = best["Gradient boosting"]["params"]
    lr_params = best["Logistic regression"]["params"]
    base_auc = best["Gradient boosting"]["auc"]

    leak = fit(gradient_boosting(**gb_params, extra_num=["shelter_name"]), train)
    lr_leak = fit(logistic(**lr_params, extra_num=["shelter_name"]), train)
    results["leakage"] = {"gradient_boosting_without": base_auc,
                          "gradient_boosting_with_shelter_name": roc_auc_score(valid["long_stay"], predict(leak, valid)),
                          "logistic_without": best["Logistic regression"]["auc"],
                          "logistic_with_shelter_name": roc_auc_score(valid["long_stay"], predict(lr_leak, valid)),
                          "long_stay_rate_by_name_type": df.groupby("name_type")["long_stay"].mean().to_dict(),
                          "share_by_name_type_same_day": df.loc[df["los_days"] < 1, "name_type"].value_counts(normalize=True).to_dict(),
                          "share_by_name_type_all": df["name_type"].value_counts(normalize=True).to_dict()}

    drift_rows = []
    for name, variant in VARIANTS.items():
        auc = roc_auc_score(valid["long_stay"], predict(fit_variant(variant, gb_params, train), valid))
        drift_rows.append({"variant": name, "valid_auc": auc})
    drift = pd.DataFrame(drift_rows)
    best_variant = drift.loc[drift["valid_auc"].idxmax(), "variant"]
    if drift["valid_auc"].max() - base_auc < 0.002:
        best_variant = "All training years (2013-2022)"
    drift["chosen"] = drift["variant"] == best_variant
    drift.to_csv(OUT / "drift_experiments.csv", index=False)
    variant = VARIANTS[best_variant]
    print("chosen drift variant:", best_variant)

    rolling = []
    for year in range(2016, VALID_YEAR + 1):
        tr = df[(df["intake_year"] < year) & (df["split"] != "excluded")]
        ev = df[df["intake_year"] == year]
        preds = {"Species rate (dog vs cat)": baseline_predictions(tr, ev)["Species rate (dog vs cat)"],
                 "Logistic regression": predict(fit(logistic(**lr_params), tr), ev),
                 "Gradient boosting": predict(fit_variant(variant, gb_params, tr), ev)}
        for name, p in preds.items():
            rolling.append({"year": year, "model": name, "auc": roc_auc_score(ev["long_stay"], p),
                            "mean_predicted": float(np.mean(p)), "observed_rate": float(ev["long_stay"].mean()), "n": len(ev)})
    pd.DataFrame(rolling).to_csv(OUT / "rolling_origin.csv", index=False)
    print("rolling-origin done")

    cal_train = df[df["intake_year"] <= VALID_YEAR - 2]
    cal_fit, cal_eval = df[df["intake_year"] == VALID_YEAR - 1], valid
    m = fit_variant(variant, gb_params, cal_train)
    p_fit, p_eval = predict(m, cal_fit), predict(m, cal_eval)
    cal_rows = []
    for method in ["none", "intercept", "platt"]:
        c = Calibrator(method).fit(p_fit, cal_fit["long_stay"])
        q = c.transform(p_eval)
        cal_rows.append({"method": method, "brier": brier_score_loss(cal_eval["long_stay"], q),
                         "mean_predicted": float(q.mean()), "observed_rate": float(cal_eval["long_stay"].mean())})
    cal_rows = pd.DataFrame(cal_rows)
    cal_rows.to_csv(OUT / "calibration_choice.csv", index=False)
    cal_method = cal_rows.loc[cal_rows["brier"].idxmin(), "method"]

    final = fit_variant(variant, gb_params, train)
    calibrator = Calibrator(cal_method).fit(predict(final, valid), valid["long_stay"])
    valid_cal = calibrator.transform(predict(final, valid))
    threshold = float(np.quantile(valid_cal, 1 - FLAG_SHARE))

    lr_final = fit(logistic(**lr_params), train)
    lr_cal = Calibrator(cal_method).fit(predict(lr_final, valid), valid["long_stay"])
    rf_final = fit(random_forest(**best["Random forest"]["params"]), train)
    rf_cal = Calibrator(cal_method).fit(predict(rf_final, valid), valid["long_stay"])

    test_preds = baseline_predictions(train, test)
    test_preds["Logistic regression (calibrated)"] = lr_cal.transform(predict(lr_final, test))
    test_preds["Random forest (calibrated)"] = rf_cal.transform(predict(rf_final, test))
    raw_test = predict(final, test)
    test_preds["Gradient boosting (uncalibrated)"] = raw_test
    test_preds["Gradient boosting (calibrated, final)"] = calibrator.transform(raw_test)
    test_rows, curves = [], []
    for name, p in test_preds.items():
        fixed_threshold = threshold if "final" in name else None
        test_rows.append({"model": name, **scores(test["long_stay"], p, fixed_threshold)})
        if "Constant" not in name:
            for kind in ["roc", "pr"]:
                x, y = curve_points(test["long_stay"], p, kind)
                curves.append(pd.DataFrame({"model": name, "curve": kind, "x": x, "y": y}))
    pd.DataFrame(test_rows).to_csv(OUT / "test_metrics.csv", index=False)
    pd.concat(curves).to_parquet(OUT / "test_curves.parquet", index=False)

    final_p = test_preds["Gradient boosting (calibrated, final)"]
    rel = []
    for name, p in [("Uncalibrated", raw_test), ("Calibrated", final_p)]:
        bins = pd.qcut(p, 10, labels=False, duplicates="drop")
        r = pd.DataFrame({"p": p, "y": test["long_stay"].to_numpy(), "bin": bins}).groupby("bin").agg(
            mean_predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()
        r["version"] = name
        rel.append(r)
    pd.concat(rel).to_csv(OUT / "reliability.csv", index=False)

    scored = test.assign(risk=final_p, flagged=final_p >= threshold)
    keep = ["animal_id", "species", "intake_dt", "age_group", "age_text", "intake_type", "intake_condition_raw",
            "condition_group", "name_type", "primary_breed", "primary_color", "outcome_group", "los_days",
            "los_lower_bound_days", "has_outcome", "long_stay", "risk", "flagged"]
    scored[keep].to_parquet(OUT / "test_predictions.parquet", index=False)

    long_ = scored["long_stay"] == 1
    prof = profile(scored, {"Caught long stays": long_ & scored["flagged"], "Missed long stays": long_ & ~scored["flagged"],
                            "Wrongly flagged short stays": ~long_ & scored["flagged"]})
    prof.to_csv(OUT / "error_profile.csv", index=False)

    sub = []
    for var in ["species", "age_group", "intake_type"]:
        for level, g in scored.groupby(var):
            if len(g) >= 300 and 0 < g["long_stay"].mean() < 1:
                sub.append({"variable": var, "level": level, "n": len(g), "long_stay_rate": g["long_stay"].mean(),
                            "mean_risk": g["risk"].mean(), "auc": roc_auc_score(g["long_stay"], g["risk"])})
    pd.DataFrame(sub).to_csv(OUT / "subgroup_auc.csv", index=False)

    pipe, cols = final
    imp = permutation_importance(pipe, test[cols], test["long_stay"], scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=-1)
    pd.DataFrame({"feature": cols, "auc_drop": imp.importances_mean, "sd": imp.importances_std}).sort_values(
        "auc_drop", ascending=False).to_csv(OUT / "importance.csv", index=False)

    black_coat_effect(df[df["split"] != "excluded"]).to_csv(OUT / "black_coat.csv", index=False)

    open_dropped = df[df["has_outcome"] & (df["intake_year"] >= TEST_START_YEAR)]["long_stay"].mean()
    results["censoring"] = {"known_long_open_stays": int(((~df["has_outcome"]) & (df["long_stay"] == 1)).sum()),
                            "test_long_rate_keeping_open": float(df.loc[df["intake_year"] >= TEST_START_YEAR, "long_stay"].mean()),
                            "test_long_rate_dropping_open": float(open_dropped)}
    results.update({"final_family": final_family, "final_params": gb_params, "drift_variant": best_variant,
                    "final_features": final[1], "calibration_method": cal_method,
                    "threshold": threshold, "train_rows": len(train), "sklearn_version": sklearn.__version__})
    with open(OUT / "results.json", "w") as fh:
        json.dump(results, fh, indent=2, default=float)

    joblib.dump({"model": final, "calibrator": calibrator, "threshold": threshold, "params": gb_params,
                 "variant": best_variant, "features": final[1], "latest_year": int(train["intake_year"].max()),
                 "sklearn_version": sklearn.__version__, "test_risk": np.sort(final_p)}, OUT / "final_model.joblib", compress=3)
    print(json.dumps({k: results[k] for k in ["final_family", "calibration_method", "threshold", "leakage", "censoring"]},
                     indent=2, default=float))
    print(pd.DataFrame(test_rows).round(3).to_string(index=False))
    print(drift.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
