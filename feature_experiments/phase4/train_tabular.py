"""Phase 4 tabular preprocessing, XGBClassifier and MLP."""
import time
from dataclasses import asdict

import joblib
import numpy as np
import torch
from scipy.sparse import issparse
from torch.nn import functional as F

from core import DATA, META, Pause, compare_targets, finish, now, read_csv, require, staged
from model_adapters import mlp_model
from preprocess import Preprocessor
from train_kt import train_neural


def save_joblib(path, obj):
    with staged(path) as temp:
        joblib.dump(obj, temp, compress=0)


class TabularTask:
    def __init__(self, ctx, name, exp, serialized=None):
        self.ctx, self.name, self.exp = ctx, name, exp
        self.spec = ctx.contract["experiments"][exp]
        self.cols = self.spec["predictors"]
        require(not set(META).intersection(self.cols)
                and self.cols == [col for group in self.spec["groups"] for col in ctx.contract["groups"][group]],
                "Forbidden or unexpected tabular predictors")
        self.cache = {}
        self.prep = (Preprocessor(**serialized["transform"]) if serialized is not None else
                     Preprocessor.fit("LR" if name == "mlp" else "RF", self.cols, self.frame("train"), ctx.imputation))
        require(self.prep.predictors == self.cols and len(self.prep.names()) == self.spec["encoded_feature_count"],
                "Preprocessing disagrees with frozen feature contract")
        self.policy = {"transform": asdict(self.prep), "encoded_features": self.prep.names(),
                       "groups": self.spec["groups"], "fitted_on": "train",
                       "matrix": "dense float32; explicit zero is observed; NaN median-imputed per frozen policy"}
        if serialized is not None:
            require(serialized == self.policy, "Serialized preprocessing changed")

    def frame(self, split):
        frame = read_csv(DATA / f"{split}.csv.gz", usecols=[*META, *self.cols])
        compare_targets(self.ctx.targets[split], frame)
        return frame

    def matrix(self, split):
        if split not in self.cache:
            frame = self.frame(split)
            matrix = self.prep.transform(frame)
            if issparse(matrix):
                matrix = matrix.astype(np.float32).toarray()
            self.cache[split] = matrix, frame.correct.to_numpy(dtype=np.int64)
        return self.cache[split]

    def create(self):
        return mlp_model(len(self.policy["encoded_features"]), self.ctx.cfg["mlp"])

    def batches(self, epoch):
        x, y = self.matrix("train")
        rng = np.random.default_rng(self.ctx.cfg["seed"] + epoch)
        shuffled = rng.permutation(len(y))
        size = self.ctx.cfg["mlp"]["batch_size"]
        return [shuffled[i:i + size] for i in range(0, len(y), size)]

    def loss(self, model, indices):
        x, y = self.matrix("train")
        pred = model(torch.from_numpy(x[indices]))
        return F.binary_cross_entropy_with_logits(pred, torch.from_numpy(y[indices]).float()), len(indices)

    @torch.inference_mode()
    def predict(self, model, split):
        x, _ = self.matrix(split)
        model.eval()
        return np.concatenate([torch.sigmoid(model(torch.from_numpy(x[i:i+4096]))).numpy()
                               for i in range(0, len(x), 4096)])


def train_xgb(ctx, task, control):
    from xgboost import Booster, XGBClassifier
    from xgboost.callback import TrainingCallback

    name, exp = task.name, task.exp
    path = ctx.run_folder(name, exp)
    latest, best = path / "latest.joblib", path / "best.joblib"
    cfg = ctx.cfg[name]
    contract = ctx.job_contract(name, exp)
    state = {"contract": contract, "preprocessing": task.policy, "history": [], "best_step": 0, "fit_seconds": 0.0,
             "complete": False, "started_at": now(), "raw": None}
    if latest.exists():
        state = joblib.load(latest)
        require(state["contract"] == contract and state["preprocessing"] == task.policy, "XGBoost resume contract mismatch")
        ctx.log(f"RESUME {name} {exp} round={len(state['history'])}")

    if not state["complete"]:
        train_x, train_y = task.matrix("train")
        val_x, val_y = task.matrix("validation")
        started = time.perf_counter()
        offset = len(state["history"])
        previous_elapsed = state["fit_seconds"]
        last_tick = started

        class Journal(TrainingCallback):
            def after_iteration(self, model, epoch, evals_log):
                nonlocal last_tick
                step = offset + epoch + 1
                tick = time.perf_counter()
                auc = float(evals_log["validation_0"]["auc"][-1])
                loss = float(evals_log["validation_0"]["logloss"][-1])
                key = (auc, -loss)
                state["history"].append({"step": step, "val_auc": auc, "val_log_loss": loss,
                                         "training_loss": None, "fit_seconds": tick - last_tick})
                last_tick = tick
                if not state["best_step"] or key > tuple(state["best_key"]):
                    state.update(best_step=step, best_key=list(key))
                state.update(complete=step >= cfg["n_estimators"] or step - state["best_step"] >= cfg["patience"],
                             fit_seconds=previous_elapsed + tick - started)
                reason = control.stopping()
                if step == 1 or step % 20 == 0 or state["complete"] or reason:
                    state["raw"] = model.save_raw(raw_format="ubj")
                    save_joblib(latest, state)
                    ctx.log(f"ROUND {name} {exp} step={step}, val AUC={auc:.6f}, elapsed={state['fit_seconds']:.1f}s")
                return bool(state["complete"] or reason)

        params = {k: v for k, v in cfg.items() if k not in {"patience", "n_estimators"}}
        estimator = XGBClassifier(**params, n_estimators=cfg["n_estimators"] - offset,
                                  eval_metric=["logloss", "auc"], n_jobs=ctx.cfg["threads"],
                                  random_state=ctx.cfg["seed"], seed_per_iteration=True, missing=np.nan,
                                  callbacks=[Journal()])
        booster = Booster(model_file=state["raw"]) if state["raw"] is not None else None
        estimator.fit(train_x, train_y, eval_set=[(val_x, val_y)], verbose=False, xgb_model=booster)
        require(list(estimator.classes_) == [0, 1], "XGBoost class mapping differs")
        if not state["complete"]:
            raise Pause(control.stopping() or "XGBoost stopped before completion")

    # Slice the model to the selected boosting round before writing the inference checkpoint.
    booster = Booster(model_file=state["raw"])[:state["best_step"]]
    payload = {"raw": booster.save_raw(raw_format="ubj"), "step": state["best_step"], "contract": contract,
               "preprocessing": task.policy, "classes": [0, 1]}
    save_joblib(best, payload)
    val_x, _ = task.matrix("validation")
    booster.set_param({"nthread": ctx.cfg["threads"]})
    p = booster.inplace_predict(val_x)
    return finish(ctx, name, exp, best, p, state["history"], state["fit_seconds"],
                  task.policy, state["best_step"], state["started_at"])


def train_tabular(ctx, name, exp, control):
    task = TabularTask(ctx, name, exp)
    if name == "xgboost":
        return train_xgb(ctx, task, control)
    task.matrix("train")
    return train_neural(ctx, name, exp, control, task.create, task.batches, task.loss, task.predict, task.policy)
