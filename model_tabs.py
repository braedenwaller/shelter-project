import json
import sys
import warnings
from datetime import date
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "data" / "processed" / "model"
sys.path.insert(0, str(ROOT / "src"))

MODEL_ORDER = ["Species rate (dog vs cat)", "Logistic regression", "Random forest", "Gradient boosting"]
MODEL_COLORS = ["#898781", "#eb6834", "#1baf7a", "#2a78d6"]
GROUP_ORDER = ["Caught long stays", "Missed long stays", "Wrongly flagged short stays"]
GROUP_COLORS = ["#2a78d6", "#eb6834", "#898781"]
VARIABLE_LABELS = {"species": "Species", "age_group": "Age at intake", "intake_type": "Intake type",
                   "condition_group": "Condition at intake", "name_type": "Name at intake",
                   "outcome_group": "How the stay ended"}
FEATURE_LABELS = {"log_age": "Age", "primary_breed": "Breed", "owner_name": "Owner or tag name", "sex": "Sex",
                  "intake_condition_raw": "Condition at intake", "is_mix": "Mixed breed", "intake_type": "Intake type",
                  "month": "Month of intake", "primary_color": "Coat colour", "fixed_at_intake": "Spayed/neutered",
                  "repeat_visit": "Repeat visit", "species": "Species", "intake_year": "Intake year",
                  "black": "Black coat"}


def short_model(name):
    for m in MODEL_ORDER:
        if name.startswith(m):
            return m
    return name


@st.cache_data
def load_results():
    with open(MODEL_DIR / "results.json") as fh:
        results = json.load(fh)
    tables = {name: pd.read_csv(MODEL_DIR / f"{name}.csv") for name in
              ["test_metrics", "comparison_valid", "rolling_origin", "drift_experiments", "calibration_choice",
               "reliability", "error_profile", "subgroup_auc", "importance", "black_coat", "tuning"]}
    tables["curves"] = pd.read_parquet(MODEL_DIR / "test_curves.parquet")
    tables["predictions"] = pd.read_parquet(MODEL_DIR / "test_predictions.parquet")
    return results, tables


@st.cache_resource(show_spinner="Loading the long-stay model...")
def load_model():
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return joblib.load(MODEL_DIR / "final_model.joblib"), False
    except Exception:
        from features import load_model_table
        from models import Calibrator, predict
        from train_models import VARIANTS, fit_variant
        results, _ = load_results()
        df, _ = load_model_table()
        train, valid = df[df["split"] == "train"], df[df["split"] == "valid"]
        model = fit_variant(VARIANTS[results["drift_variant"]], results["final_params"], train)
        calibrator = Calibrator(results["calibration_method"]).fit(predict(model, valid), valid["long_stay"])
        test_risk = np.sort(calibrator.transform(predict(model, df[df["split"] == "test"])))
        return {"model": model, "calibrator": calibrator, "threshold": results["threshold"], "test_risk": test_risk,
                "latest_year": int(train["intake_year"].max())}, True


def risk_for(bundle, rows):
    pipe, cols = bundle["model"]
    return bundle["calibrator"].transform(pipe.predict_proba(rows[cols])[:, 1])


def options(stays, species, column, min_count=50):
    s = stays[(stays["species"] == species) & (stays["intake_year"] <= 2022)][column].value_counts()
    return s[s >= min_count].index.tolist()


def rare_value(stays, column):
    counts = stays.loc[stays["intake_year"] <= 2022, column].value_counts()
    return counts[(counts > 1) & (counts < 50)].index[0]


def profile_rows(base, ages_days):
    rows = pd.DataFrame([base] * len(ages_days))
    rows["log_age"] = np.log1p(ages_days)
    return rows


def render_risk_tool(stays):
    results, _ = load_results()
    bundle, retrained = load_model()
    if retrained:
        st.info("The saved model could not be opened with this version of scikit-learn, so it was retrained "
                "from the data. Numbers may differ very slightly from the Model evaluation tab.")
    st.subheader("Will this animal still be here in 30 days?")
    st.markdown(
        "Enter what staff know **on the day an animal arrives**. The model estimates the chance it will still be "
        "in the shelter's care (kennel or foster) more than **30 days** later. Staff could use it to decide which "
        "new arrivals get early help, such as a featured listing or foster outreach. The model was trained on "
        "2013 to 2022 and tested on animals that arrived from January 2024 to April 2025.")

    c1, c2, c3 = st.columns(3)
    species = c1.radio("Species", ["Dog", "Cat"], horizontal=True)
    age_unknown = c1.checkbox("Age unknown")
    a1, a2 = c1.columns(2)
    age_n = a1.number_input("Age", min_value=1, max_value=30, value=2, disabled=age_unknown)
    age_unit = a2.selectbox("Unit", ["weeks", "months", "years"], index=2, disabled=age_unknown)
    sex = c1.selectbox("Sex", ["Male", "Female", "Unknown"])
    fixed = c1.selectbox("Spayed or neutered at intake?", ["Intact", "Fixed", "Unknown"])

    breeds = options(stays, species, "primary_breed")
    default_breed = "Pit Bull" if species == "Dog" else "Domestic Shorthair"
    breed = c2.selectbox("Primary breed", breeds + ["Other / not listed"],
                         index=breeds.index(default_breed) if default_breed in breeds else 0)
    is_mix = c2.checkbox("Mixed breed", value=True)
    colors = options(stays, species, "primary_color")
    color = c2.selectbox("Main coat colour", colors + ["Other / not listed"])
    owner_name = c2.checkbox("Arrived with a name from an owner or tag",
                             help="Not a name the shelter gave it later. Shelter-given names are recorded after "
                                  "intake, so the model does not use them.")

    intake_types = [t for t in options(stays, species, "intake_type") if t != "Wildlife"]
    intake_type = c3.selectbox("Intake type", intake_types, index=intake_types.index("Stray") if "Stray" in intake_types else 0)
    conditions = options(stays, species, "intake_condition_raw")
    condition = c3.selectbox("Condition at intake", conditions, index=conditions.index("Normal") if "Normal" in conditions else 0)
    repeat = c3.checkbox("Has been at the shelter before")
    month = c3.selectbox("Month of intake", list(range(1, 13)), index=date.today().month - 1,
                         format_func=lambda m: date(2000, m, 1).strftime("%B"))

    days = {"weeks": 7, "months": 30.44, "years": 365.25}[age_unit] * age_n
    base = {"species": species, "intake_type": intake_type, "intake_condition_raw": condition, "sex": sex,
            "fixed_at_intake": fixed,
            "primary_breed": breed if breed != "Other / not listed" else rare_value(stays, "primary_breed"),
            "primary_color": color if color != "Other / not listed" else rare_value(stays, "primary_color"),
            "month": str(month), "log_age": np.nan if age_unknown else np.log1p(days), "is_mix": int(is_mix),
            "black": int(color.startswith("Black")), "owner_name": int(owner_name), "repeat_visit": int(repeat),
            "intake_year": bundle["latest_year"], "in_care": np.nan, "shelter_name": 0}
    risk = float(risk_for(bundle, pd.DataFrame([base]))[0])
    percentile = float(np.searchsorted(bundle["test_risk"], risk) / len(bundle["test_risk"]))
    flagged = risk >= bundle["threshold"]
    base_rate = results["sizes"]["test"]["long_stay_rate"]

    st.divider()
    k1, k2, k3 = st.columns(3)
    k1.metric("Chance of staying more than 30 days", f"{risk:.0%}",
              help="Calibrated so that, across the 2024-25 test animals, predicted and actual rates matched closely.")
    k2.metric("Compared with recent arrivals", f"Higher than {min(percentile, 0.99):.0%}",
              help="Share of animals that arrived in 2024-25 with a lower predicted chance.")
    k3.metric("Flag for early help?", "Yes" if flagged else "No",
              help=f"Flagged when the chance is {bundle['threshold']:.0%} or more. That cut-off was set on 2023 "
                   f"data so that about 1 in 5 arrivals is flagged.")
    st.caption(f"For comparison, {base_rate:.0%} of all dogs and cats that arrived in the test period stayed more than "
               "30 days. Of the animals the model flagged, about 6 in 10 did.")

    if not age_unknown:
        grid = np.unique(np.concatenate([np.geomspace(7, 15 * 365.25, 80), [days]]))
        curve = pd.DataFrame({"age_years": grid / 365.25, "risk": risk_for(bundle, profile_rows(base, grid))})
        here = pd.DataFrame({"age_years": [days / 365.25], "risk": [risk]})
        line = alt.Chart(curve).mark_line(strokeWidth=2, color="#2a78d6").encode(
            x=alt.X("age_years:Q", title="Age at intake (years, log scale)",
                    scale=alt.Scale(type="log", domain=[0.019, 15]), axis=alt.Axis(values=[0.02, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15])),
            y=alt.Y("risk:Q", title="Chance of staying > 30 days", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("age_years:Q", title="Age (years)", format=".2f"),
                     alt.Tooltip("risk:Q", title="Chance", format=".0%")])
        dot = alt.Chart(here).mark_point(size=120, filled=True, color="#eb6834").encode(x="age_years:Q", y="risk:Q")
        rule = alt.Chart(pd.DataFrame({"t": [bundle["threshold"]]})).mark_rule(color="#898781").encode(y="t:Q")
        st.markdown("**How the estimate changes with age, keeping everything else you entered the same**")
        st.altair_chart((line + rule + dot).properties(height=260).configure_view(strokeWidth=0), width="stretch")
        st.caption("Orange dot: the animal you entered. Grey line: the flag cut-off. The line moves in steps "
                   "because tree models split age into ranges. Risk is high for animals only a few weeks old, "
                   "which often wait in foster until they are old enough to adopt. For dogs it drops for puppies of "
                   "2 to 6 months, which usually leave quickly, and rises again for adults.")
    st.warning("This is a decision aid, not a verdict. It ranks animals by risk using patterns from past years. "
               "It does not explain why an animal waits, and it is wrong for many individual animals.", icon="⚠️")


def model_color(present):
    keep = [(name, color) for name, color in zip(MODEL_ORDER, MODEL_COLORS) if name in set(present)]
    return alt.Color("model:N", title=None, scale=alt.Scale(domain=[k for k, _ in keep], range=[c for _, c in keep]),
                     legend=alt.Legend(orient="top", columns=2, labelLimit=220))


def render_evaluation():
    results, t = load_results()
    tm = t["test_metrics"].copy()
    final = tm[tm["model"].str.contains("final")].iloc[0]
    logit = tm[tm["model"].str.startswith("Logistic")].iloc[0]
    species = tm[tm["model"].str.startswith("Species")].iloc[0]

    st.subheader("How well does the model work on animals it has never seen?")
    st.markdown(
        f"Models learned from **{results['sizes']['train']['n']:,} stays (2013 to 2022)**. Every setting was chosen on "
        f"**2023** ({results['sizes']['valid']['n']:,} stays). The final model was then tested **once** on "
        f"**{results['sizes']['test']['n']:,} animals that arrived from {results['test_period'][0]} to "
        f"{results['test_period'][1]}**. This time-based split matches how a shelter would use the model: learn from "
        "the past, predict the future.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Test AUC, final model", f"{final['auc']:.2f}", f"{final['auc'] - logit['auc']:+.2f} vs logistic regression",
              help="AUC is the chance that a randomly chosen long-stay animal gets a higher risk score than a randomly "
                   "chosen short-stay one. 0.5 is a coin flip; 1.0 is perfect.")
    k2.metric("Species-only rule", f"{species['auc']:.2f}", help="Predicting from dog vs cat alone, a staff rule of thumb.")
    k3.metric("Flagged animals that stayed > 30 days", f"{final['precision_at_flag']:.0%}",
              f"{(final['precision_at_flag'] - final['observed_rate']) * 100:+.0f} points vs base rate {final['observed_rate']:.0%}")
    k4.metric("Long stays caught by the flag", f"{final['recall_at_flag']:.0%}",
              help=f"The flag marks {final['share_flagged']:.0%} of arrivals.")

    st.markdown("#### Comparing models on the test period")
    show = tm[~tm["model"].str.startswith("Constant")].copy()
    show["Model"] = show["model"]
    table = show[["Model", "auc", "avg_precision", "brier", "mean_predicted", "observed_rate", "precision_at_flag",
                  "recall_at_flag"]].rename(columns={
        "auc": "AUC", "avg_precision": "Average precision", "brier": "Brier score (lower is better)",
        "mean_predicted": "Mean predicted rate", "observed_rate": "Actual rate",
        "precision_at_flag": "Flagged who stayed long", "recall_at_flag": "Long stays caught"})
    st.dataframe(table.style.format({c: "{:.3f}" for c in table.columns if c != "Model"}), hide_index=True, width="stretch")

    curves = t["curves"].copy()
    curves = curves[~curves["model"].str.contains("uncalibrated")]
    curves["model"] = curves["model"].map(short_model)
    c1, c2 = st.columns(2)
    roc = alt.Chart(curves[curves["curve"] == "roc"]).mark_line(strokeWidth=2).encode(
        x=alt.X("x:Q", title="False alarm rate (short stays flagged)"), y=alt.Y("y:Q", title="Long stays caught"),
        color=model_color(curves["model"]), tooltip=["model:N", alt.Tooltip("x:Q", format=".2f"), alt.Tooltip("y:Q", format=".2f")])
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color="#c3c2b7").encode(x="x:Q", y="y:Q")
    c1.markdown("**ROC curve**")
    c1.altair_chart((diag + roc).properties(height=300).configure_view(strokeWidth=0), width="stretch")
    pr = alt.Chart(curves[curves["curve"] == "pr"]).mark_line(strokeWidth=2).encode(
        x=alt.X("x:Q", title="Long stays caught (recall)"), y=alt.Y("y:Q", title="Flagged who stayed long (precision)",
                                                                    scale=alt.Scale(domain=[0, 1])),
        color=model_color(curves["model"]), tooltip=["model:N", alt.Tooltip("x:Q", format=".2f"), alt.Tooltip("y:Q", format=".2f")])
    base = alt.Chart(pd.DataFrame({"y": [final["observed_rate"]]})).mark_rule(color="#c3c2b7").encode(y="y:Q")
    c2.markdown("**Precision-recall curve**")
    c2.altair_chart((base + pr).properties(height=300).configure_view(strokeWidth=0), width="stretch")
    st.caption("Higher and further left is better on the ROC curve; higher is better on the precision-recall curve. "
               "The grey line on the right is the base rate, which is what flagging animals at random would give.")

    st.markdown("#### Is the advantage stable from year to year?")
    rolling = t["rolling_origin"].copy()
    chart = alt.Chart(rolling).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=50)).encode(
        x=alt.X("year:O", title="Year predicted (model trained on all earlier years)", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("auc:Q", title="AUC", scale=alt.Scale(domain=[0.4, 0.85])), color=model_color(rolling["model"]),
        tooltip=["year:O", "model:N", alt.Tooltip("auc:Q", format=".3f"), alt.Tooltip("n:Q", format=",")])
    st.altair_chart(chart.properties(height=280).configure_view(strokeWidth=0), width="stretch")
    st.caption("Each point is a separate model trained only on years before it, then scored on that year. Gradient "
               "boosting beats logistic regression every year. The dog-vs-cat rule gets worse over time because "
               "dogs went from the shorter-staying species to the longer-staying one around 2023.")

    st.markdown("#### Do the predicted chances match reality?")
    c1, c2 = st.columns(2)
    rel = t["reliability"]
    pts = alt.Chart(rel).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("mean_predicted:Q", title="Predicted chance (10 equal-size groups)", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("observed:Q", title="Actual share that stayed > 30 days", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("version:N", title=None, scale=alt.Scale(domain=["Uncalibrated", "Calibrated"], range=["#898781", "#2a78d6"]),
                        legend=alt.Legend(orient="top")),
        tooltip=["version:N", alt.Tooltip("mean_predicted:Q", format=".2f"), alt.Tooltip("observed:Q", format=".2f")])
    c1.altair_chart((diag + pts).properties(height=280).configure_view(strokeWidth=0), width="stretch")
    yr = rolling[rolling["model"] == "Gradient boosting"].melt("year", ["mean_predicted", "observed_rate"],
                                                               var_name="kind", value_name="rate")
    yr["kind"] = yr["kind"].map({"mean_predicted": "Predicted", "observed_rate": "Actual"})
    gap = alt.Chart(yr).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("year:O", title="Year predicted", axis=alt.Axis(labelAngle=0)), y=alt.Y("rate:Q", title="Long-stay rate", axis=alt.Axis(format="%")),
        color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=["Predicted", "Actual"], range=["#2a78d6", "#eb6834"]),
                        legend=alt.Legend(orient="top")),
        tooltip=["year:O", "kind:N", alt.Tooltip("rate:Q", format=".1%")])
    c2.altair_chart(gap.properties(height=280).configure_view(strokeWidth=0), width="stretch")
    cal = t["calibration_choice"]
    raw_mean = tm.loc[tm["model"].str.contains("uncalibrated"), "mean_predicted"].iloc[0]
    st.caption(f"Left: on the test period, raw scores under-predicted (mean {raw_mean:.0%} vs actual "
               f"{final['observed_rate']:.0%}); after calibration the points sit close to the diagonal. Right: in years "
               "when long stays were rising, models trained on the past under-predicted. The fix was chosen in a "
               "separate check (train to 2021, calibrate on 2022, score 2023), where Platt scaling had the lowest "
               f"Brier score ({cal.loc[cal['method'] == 'platt', 'brier'].iloc[0]:.3f} vs "
               f"{cal.loc[cal['method'] == 'none', 'brier'].iloc[0]:.3f} with no calibration).")

    st.markdown("#### Decisions tested on 2023 before the test set was touched")
    d1, d2 = st.columns(2)
    drift = t["drift_experiments"].copy()
    drift["Chosen"] = np.where(drift["chosen"], "Chosen", "Not chosen")
    bars = alt.Chart(drift).mark_circle(size=140, opacity=1).encode(
        y=alt.Y("variant:N", title=None, sort="-x", axis=alt.Axis(labelLimit=260)),
        x=alt.X("valid_auc:Q", title="Validation AUC (2023)", scale=alt.Scale(domain=[0.69, 0.73])),
        color=alt.Color("Chosen:N", title=None, scale=alt.Scale(domain=["Chosen", "Not chosen"], range=["#2a78d6", "#898781"]),
                        legend=alt.Legend(orient="top")),
        tooltip=["variant:N", alt.Tooltip("valid_auc:Q", format=".3f")])
    d1.markdown("**Handling change over time (gradient boosting)**")
    d1.altair_chart(bars.properties(height=320).configure_axisY(labelOverlap=False).configure_view(strokeWidth=0),
                    width="stretch")
    d1.caption("Adding intake year lets the model weight recent patterns more, and it gave the biggest gain. "
               "Test-period animals are treated like the latest training year. Dots instead of bars because the "
               "axis starts at 0.69 to make the differences visible.")
    lk = results["leakage"]
    leak = pd.DataFrame({"Model": ["Gradient boosting", "Gradient boosting", "Logistic regression", "Logistic regression"],
                         "Features": ["Intake-day only", "Plus shelter-given name"] * 2,
                         "Validation AUC": [lk["gradient_boosting_without"], lk["gradient_boosting_with_shelter_name"],
                                            lk["logistic_without"], lk["logistic_with_shelter_name"]]})
    d2.markdown("**A feature that looks predictive but leaks the future**")
    d2.dataframe(leak.style.format({"Validation AUC": "{:.3f}"}), hide_index=True, width="stretch")
    same_day = lk["share_by_name_type_same_day"].get("Shelter-given name", 0)
    overall = lk["share_by_name_type_all"].get("Shelter-given name", 0)
    d2.caption(f"Names starting with * are given by the shelter. They appear on {overall:.0%} of all stays but only "
               f"{same_day:.0%} of stays that end the same day, so they are added after intake to animals that stay. "
               "Using them would make the model look better than it could ever be in practice, so they are excluded.")
    cen = results["censoring"]
    st.caption(f"Unfinished stays: {cen['known_long_open_stays']:,} animals had no outcome yet but had already been in "
               f"care over 30 days, so they are counted as long stays rather than dropped. Dropping them would make "
               f"the test period look better than it was ({cen['test_long_rate_dropping_open']:.1%} long stays instead of "
               f"{cen['test_long_rate_keeping_open']:.1%}).")
    with st.expander("All tuning runs (scored on 2023)"):
        tu = t["tuning"].sort_values(["family", "valid_auc"], ascending=[True, False])
        st.dataframe(tu.style.format({"valid_auc": "{:.3f}", "valid_avg_precision": "{:.3f}", "seconds": "{:.1f}"}),
                     hide_index=True, width="stretch")


def render_errors():
    results, t = load_results()
    pred = t["predictions"]
    long_ = pred["long_stay"] == 1
    st.subheader("Where the model goes wrong, and what that says about the shelter")
    caught = (long_ & pred["flagged"]).sum() / long_.sum()
    st.markdown(f"On the test period the flag caught **{caught:.0%}** of the animals that stayed more than 30 days. "
                "The charts below compare the animals it caught, the ones it missed, and short-stay animals it "
                "flagged anyway.")
    var = st.selectbox("Compare by", list(VARIABLE_LABELS), format_func=VARIABLE_LABELS.get)
    prof = t["error_profile"]
    prof = prof[prof["variable"] == var].melt(["variable", "level"], GROUP_ORDER, var_name="group", value_name="share")
    chart = alt.Chart(prof).mark_bar(height=10).encode(
        y=alt.Y("level:N", title=None, axis=alt.Axis(labelLimit=240)),
        yOffset=alt.YOffset("group:N", sort=GROUP_ORDER),
        x=alt.X("share:Q", title="Share of the group", axis=alt.Axis(format="%", tickCount=6)),
        color=alt.Color("group:N", title=None, scale=alt.Scale(domain=GROUP_ORDER, range=GROUP_COLORS),
                        legend=alt.Legend(orient="top", labelLimit=260)),
        tooltip=["level:N", "group:N", alt.Tooltip("share:Q", format=".1%")])
    st.altair_chart(chart.properties(height=max(180, 45 * prof["level"].nunique())).configure_view(strokeWidth=0),
                    width="stretch")
    notes = {
        "age_group": "Missed long stays are much more often young adults (6 months to 2 years): animals that look "
                     "easy to place on day one but still wait.",
        "species": "Dogs make up a larger share of the missed long stays than of the caught ones, matching the "
                   "recent rise in dog waits.",
        "name_type": "Animals with an owner or tag name are usually reclaimed quickly, so the model rates them low. "
                     "The ones that are not reclaimed become missed long stays.",
        "outcome_group": "About half of the short-stay animals it wrongly flags were transferred to a rescue partner. "
                         "They may well have been hard to place; a partner took them before 30 days.",
    }
    if var in notes:
        st.caption(notes[var])

    c1, c2 = st.columns(2)
    imp = t["importance"].copy()
    imp["feature"] = imp["feature"].map(FEATURE_LABELS).fillna(imp["feature"])
    ib = alt.Chart(imp).mark_bar(color="#2a78d6", cornerRadiusEnd=3, height=14).encode(
        y=alt.Y("feature:N", sort="-x", title=None), x=alt.X("auc_drop:Q", title="Drop in test AUC when shuffled"),
        tooltip=["feature:N", alt.Tooltip("auc_drop:Q", format=".4f"), alt.Tooltip("sd:Q", format=".4f")])
    c1.markdown("**What the model relies on**")
    c1.altair_chart(ib.properties(height=360).configure_axisY(labelOverlap=False).configure_view(strokeWidth=0),
                    width="stretch")
    c1.caption("Permutation importance on the test period: how much AUC falls when one input is randomly shuffled. "
               "Intake year shows none here because every test animal gets the same value.")
    sub = t["subgroup_auc"].copy()
    sub["level"] = sub["variable"].map({"species": "Species", "age_group": "Age", "intake_type": "Intake"}) + ": " + sub["level"]
    sb = alt.Chart(sub).mark_circle(color="#2a78d6", size=110, opacity=1).encode(
        y=alt.Y("level:N", title=None, sort=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X("auc:Q", title="Test AUC within the group", scale=alt.Scale(domain=[0.5, 0.85])),
        tooltip=["variable:N", "level:N", alt.Tooltip("auc:Q", format=".3f"), alt.Tooltip("n:Q", format=","),
                 alt.Tooltip("long_stay_rate:Q", title="Long-stay rate", format=".1%")])
    c2.markdown("**Does it work equally well for every group?**")
    c2.altair_chart(sb.properties(height=360).configure_axisY(labelOverlap=False).configure_view(strokeWidth=0),
                    width="stretch")
    c2.caption("AUC within each group of at least 300 test animals. Among age groups it is weakest for senior "
               "animals and young adults and strongest for animals under 6 months. The x-axis starts at 0.5, a coin flip.")
    by_species = sub[sub["variable"] == "species"].set_index("level")
    if {"Dog", "Cat"} <= set(by_species.index):
        d, c = by_species.loc["Dog"], by_species.loc["Cat"]
        st.markdown(f"**Ranking is good for both species, but the chances are off in opposite directions.** For dogs the "
                    f"model predicted {d['mean_risk']:.0%} on average when {d['long_stay_rate']:.0%} actually stayed "
                    f"over 30 days; for cats it predicted {c['mean_risk']:.0%} against {c['long_stay_rate']:.0%}. Dog "
                    "waits kept rising after the training years, so a dog's chance should be read as a minimum.")

    st.markdown("#### Does a black coat matter once other factors are held fixed?")
    bc = t["black_coat"].copy()
    long_form = pd.concat([
        bc.assign(kind="Raw comparison", odds=bc["raw_odds_ratio"], lo=np.nan, hi=np.nan),
        bc.assign(kind="Adjusted for age, breed, intake, condition, sex, name and year", odds=bc["adjusted_odds_ratio"],
                  lo=bc["ci_low"], hi=bc["ci_high"])])
    kinds = ["Raw comparison", "Adjusted for age, breed, intake, condition, sex, name and year"]
    xscale = alt.Scale(domain=[0.9, 1.25], clamp=True)
    base = alt.Chart(long_form).encode(y=alt.Y("species:N", title=None), yOffset=alt.YOffset("kind:N", sort=kinds))
    ci = base.mark_rule(strokeWidth=2, color="#2a78d6").encode(x=alt.X("lo:Q", scale=xscale), x2="hi:Q")
    pts = base.mark_point(filled=True, size=90).encode(
        x=alt.X("odds:Q", title="Odds ratio of a long stay, black vs other coats", scale=xscale),
        color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=kinds, range=["#898781", "#2a78d6"]),
                        legend=alt.Legend(orient="top", labelLimit=420)),
        tooltip=["species:N", "kind:N", alt.Tooltip("odds:Q", format=".3f"), alt.Tooltip("lo:Q", format=".3f"),
                 alt.Tooltip("hi:Q", format=".3f")])
    one = alt.Chart(pd.DataFrame({"x": [1]})).mark_rule(color="#c3c2b7").encode(x=alt.X("x:Q", scale=xscale))
    st.altair_chart((one + ci + pts).properties(height=170).configure_view(strokeWidth=0), width="stretch")
    dog, cat = bc.set_index("species").loc["Dog"], bc.set_index("species").loc["Cat"]
    st.caption(f"Logistic regression on all labelled stays, separately for each species, with a 95% confidence "
               f"interval. Black dogs look no different at first (odds ratio {dog['raw_odds_ratio']:.2f}), but once "
               f"breed and age are held fixed their odds of a long stay are about {dog['adjusted_odds_ratio'] - 1:.0%} "
               f"higher. Black cats are about {cat['adjusted_odds_ratio'] - 1:.0%} higher. Both effects are real but "
               "small: shuffling the black-coat input does not change the prediction model's accuracy at all.")

    with st.expander("Examples of long stays the model missed"):
        miss = pred[long_ & ~pred["flagged"]].sort_values("los_lower_bound_days", ascending=False).head(15)
        st.dataframe(miss[["species", "age_text", "primary_breed", "primary_color", "intake_type", "intake_condition_raw",
                           "name_type", "risk", "los_lower_bound_days", "outcome_group"]].rename(columns={
            "species": "Species", "age_text": "Age", "primary_breed": "Breed", "primary_color": "Colour",
            "intake_type": "Intake type", "intake_condition_raw": "Condition", "name_type": "Name at intake",
            "risk": "Predicted chance", "los_lower_bound_days": "Days in care", "outcome_group": "Outcome"}).style.format(
            {"Predicted chance": "{:.0%}", "Days in care": "{:.0f}"}), hide_index=True, width="stretch")
