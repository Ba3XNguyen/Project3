"""Train only the prespecified tabular runs using their original estimator families."""
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from core import finish, now
from phase5_core import META, compare_targets, metrics, read_csv, require, sha
from preprocess import Preprocessor
from train_kt import train_neural
from train_tabular import TabularTask, save_joblib, train_xgb


class Phase5Tabular(TabularTask):
    def frame(self, split):
        frame = read_csv(self.ctx.data / f"{split}.csv.gz", usecols=[*META, *self.cols])
        compare_targets(self.ctx.targets[split], frame)
        return frame


def sklearn_train(job, control):
    model, exp = job.model, job.exp
    folder = job.run_folder(model, exp)
    best = folder / "best.joblib"
    params = job.cfg[model]
    contract = job.job_contract(model, exp)
    task = Phase5Tabular(job, model, exp) if model == "RF" else None
    if model == "LR":
        # Phase 2 LR used sparse float64 and train-only log1p/scaling.
        task = Phase5Tabular(job, "mlp", exp)
    X = task.prep.transform(task.frame("train")) if not best.exists() else None
    if X is not None:
        control.check()
        y = job.targets["train"].correct.to_numpy()
        estimator = LogisticRegression(**params) if model == "LR" else RandomForestClassifier(**params)
        started = now()
        tick = time.perf_counter()
        estimator.fit(X, y)
        fit_time = time.perf_counter() - tick
        if model == "LR":
            require(int(estimator.n_iter_.max()) < params["max_iter"], "LR reached the iteration cap")
            step = int(estimator.n_iter_.max())
        else:
            step = len(estimator.estimators_)
        require(list(estimator.classes_) == [0, 1], "Unexpected sklearn class mapping")
        state = {"model": estimator, "contract": contract, "preprocessing": task.policy, "step": step,
                 "fit_seconds": fit_time, "started_at": started}
        save_joblib(best, state)
        del X
    else:
        state = joblib.load(best)
        require(state["contract"] == contract and state["preprocessing"] == task.policy, "Sklearn resume contract differs")
        job.log("RESUME saved estimator")
    matrix = task.prep.transform(task.frame("validation"))
    p = state["model"].predict_proba(matrix)[:, 1]
    val = metrics(job.targets["validation"].correct.to_numpy(), p, job.cfg)
    history = [{"step": state["step"], "fit_seconds": state["fit_seconds"], "val_auc": val["auc"],
                "val_log_loss": val["log_loss"]}]
    report = finish(job, model, exp, best, p, history, state["fit_seconds"], task.policy, state["step"], state["started_at"])
    return report


def fit(job, control):
    model, exp = job.model, job.exp
    if model in ("LR", "RF"):
        return sklearn_train(job, control)
    task = Phase5Tabular(job, model, exp)
    if model == "xgboost":
        return train_xgb(job, task, control)
    task.matrix("train")
    return train_neural(job, model, exp, control, task.create, task.batches, task.loss, task.predict, task.policy)
