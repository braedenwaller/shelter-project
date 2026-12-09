import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, SplineTransformer, StandardScaler

from features import CAT_FEATURES, NUM_FEATURES


def logistic(C=1.0, flexible_age=False, extra_num=()):
    cat = CAT_FEATURES + (["species_age"] if flexible_age else [])
    num = NUM_FEATURES + list(extra_num)
    parts = [("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), cat),
             ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num)]
    if flexible_age:
        parts.append(("age_curve", make_pipeline(SimpleImputer(strategy="median"),
                                                 SplineTransformer(n_knots=8, degree=3)), ["log_age"]))
    return make_pipeline(ColumnTransformer(parts), LogisticRegression(C=C, max_iter=4000)), cat + num


def _ordinal(cat, num, impute_num):
    num_step = SimpleImputer(strategy="median") if impute_num else "passthrough"
    return ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1, min_frequency=50), cat),
        ("num", num_step, num)])


def random_forest(max_depth=None, min_samples_leaf=10, extra_num=()):
    num = NUM_FEATURES + list(extra_num)
    model = RandomForestClassifier(n_estimators=300, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                   max_features="sqrt", n_jobs=-1, random_state=0)
    return make_pipeline(_ordinal(CAT_FEATURES, num, impute_num=True), model), CAT_FEATURES + num


def gradient_boosting(learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0,
                      extra_num=(), extra_cat=()):
    cat = CAT_FEATURES + list(extra_cat)
    num = NUM_FEATURES + list(extra_num)
    model = HistGradientBoostingClassifier(
        learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization, max_iter=600, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=30, categorical_features=list(range(len(cat))), random_state=0)
    return make_pipeline(_ordinal(cat, num, impute_num=False), model), cat + num


def fit(spec, df, sample_weight=None):
    pipe, cols = spec
    kwargs = {} if sample_weight is None else {pipe.steps[-1][0] + "__sample_weight": np.asarray(sample_weight)}
    pipe.fit(df[cols], df["long_stay"], **kwargs)
    return pipe, cols


def predict(fitted, df):
    pipe, cols = fitted
    return pipe.predict_proba(df[cols])[:, 1]


class Calibrator:
    def __init__(self, method="platt"):
        self.method = method

    def fit(self, p, y):
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
        y = np.asarray(y)
        if self.method == "none":
            self.a, self.b = 1.0, 0.0
        elif self.method == "intercept":
            lo, hi = -5.0, 5.0
            for _ in range(60):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if (1 / (1 + np.exp(-(z + mid)))).mean() < y.mean() else (lo, mid)
            self.a, self.b = 1.0, (lo + hi) / 2
        else:
            lr = LogisticRegression(C=1e6).fit(z.reshape(-1, 1), y)
            self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def transform(self, p):
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
        return 1 / (1 + np.exp(-(self.a * z + self.b)))
