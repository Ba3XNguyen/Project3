"""Load a frozen experiment matrix without fitting an estimator."""
import json
from pathlib import Path


def load_split(output, split, experiment):
    """Return (CSR X, y, metadata, encoded column names) in target order."""
    import numpy as np
    import pandas as pd
    from scipy.sparse import csr_matrix, hstack

    if split not in ("train", "validation", "test"):
        raise ValueError("Unknown split")
    output = Path(output)
    contract = json.loads((output / "FEATURE_GROUPS.json").read_text(encoding="utf-8"))
    prep = json.loads((output / "train_preprocessing.json").read_text(encoding="utf-8"))
    predictors = contract["experiments"][experiment]["predictors"]
    metadata = contract["metadata_only"]
    label = contract["label"]
    frame = pd.read_csv(output / f"{split}.csv.gz", usecols=[*metadata, label, *predictors])
    matrices, names = [], []
    for col in predictors:
        values = frame[col].to_numpy(dtype=np.float64, copy=True)
        if col == "target_skill_idx":
            categories = np.asarray(prep["skill_categories"])
            indices = np.searchsorted(categories, values)
            if (indices >= len(categories)).any() or not np.array_equal(categories[indices], values):
                raise ValueError("Unexpected skill in a common-target table")
            matrices.append(csr_matrix((np.ones(len(frame)), (np.arange(len(frame)), indices)),
                                       shape=(len(frame), len(categories))))
            names.extend(f"{col}={category}" for category in categories)
        else:
            if col in prep["medians"]:
                values[np.isnan(values)] = prep["medians"][col]
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite predictor: {col}")
            matrices.append(csr_matrix(values[:, None]))
            names.append(col)
    return hstack(matrices, format="csr"), frame[label].to_numpy(), frame[metadata], names
