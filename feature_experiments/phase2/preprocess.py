"""Fit reproducible train-only numerical transforms and preserve manifest column order."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import StandardScaler

from common import require

LOG_FEATURES = {
    "prior_interaction_count", "prior_skill_attempts", "previous_attempt_count", "prior_mean_attempt_count",
    "previous_hint_count", "prior_mean_hint_count", "previous_response_time_ms", "prior_mean_response_time_ms",
}


@dataclass
class Preprocessor:
    family: str
    predictors: list
    medians: dict
    categories: list
    stats: dict

    @classmethod
    def fit(cls, family, columns, train, frozen):
        prep = cls(family, list(columns), {k: frozen["medians"][k] for k in columns if k in frozen["medians"]},
                   list(frozen["skill_categories"]), {})
        if family == "LR":
            for col in columns:
                if col == "target_skill_idx" or col.endswith("_missing") or col == "previous_correct":
                    continue
                values = prep.values(train, col)
                estimator = StandardScaler().fit(values[:, None])
                prep.stats[col] = {
                    "mean": float(estimator.mean_[0]), "scale": float(estimator.scale_[0]),
                    "log1p": col in LOG_FEATURES, "n_train": len(train),
                }
        return prep

    def values(self, frame, col):
        values = frame[col].to_numpy(dtype=np.float64, copy=True)
        if col in self.medians:
            values[np.isnan(values)] = self.medians[col]
        require(np.isfinite(values).all(), f"Nonfinite values in {col}")
        if self.family == "LR" and col in LOG_FEATURES:
            require((values >= 0).all(), f"Negative inputs for log1p: {col}")
            np.log1p(values, out=values)
        return values

    def names(self):
        names = []
        for col in self.predictors:
            if col == "target_skill_idx":
                names.extend(f"{col}={category}" for category in self.categories)
            else:
                names.append(col)
        return names

    def transform(self, frame):
        # RF's dense float32 representation reduces sparse-index overhead in its tree splitter.
        matrix = np.zeros((len(frame), len(self.names())), dtype=np.float32 if self.family == "RF" else np.float64)
        position = 0
        for col in self.predictors:
            values = self.values(frame, col)
            if col == "target_skill_idx":
                categories = np.asarray(self.categories)
                indices = np.searchsorted(categories, values)
                require((indices < len(categories)).all() and np.array_equal(categories[indices], values),
                        "Unknown skill in frozen cohort")
                matrix[np.arange(len(frame)), position + indices] = 1
                position += len(categories)
                continue
            if col in self.stats:
                values = (values - self.stats[col]["mean"]) / self.stats[col]["scale"]
            matrix[:, position] = values
            position += 1
        require(np.isfinite(matrix).all(), "Nonfinite preprocessed matrix")
        return csr_matrix(matrix) if self.family == "LR" else matrix


def probability(bundle, frame):
    model = bundle["model"]
    classes = list(model.classes_)
    require(sorted(classes) == [0, 1], f"Unexpected class order: {classes}")
    return model.predict_proba(bundle["preprocessing"].transform(frame))[:, classes.index(1)]
