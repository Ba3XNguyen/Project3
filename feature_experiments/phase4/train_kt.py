"""Run masked knowledge tracing and checkpointed PyTorch minibatch training."""
import time

import numpy as np
import torch
from torch.nn import functional as F

from core import Pause, dump, finish, metrics, now, require, staged
from model_adapters import sequence_forward, sequence_model, sequence_smoke
from sequence_dataset import Sequences


def save_torch(path, obj):
    with staged(path) as temp:
        torch.save(obj, temp)


def train_neural(ctx, name, exp, control, create, batches, batch_loss, predict, prep):
    cfg, folder = ctx.cfg[name], ctx.run_folder(name, exp)
    torch.manual_seed(ctx.cfg["seed"])
    net = create()
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    latest, best_path = folder / "latest.pt", folder / "best.pt"
    contract = ctx.job_contract(name, exp)
    state = {"contract": contract, "preprocessing": prep, "started_at": now(), "history": [],
             "epoch": 1, "batch_cursor": 0, "epoch_sum": 0.0, "epoch_n": 0, "epoch_seconds": 0.0,
             "fit_seconds": 0.0, "best_step": 0, "patience_anchor": None, "stale": 0, "complete": False}
    if latest.exists():
        state = torch.load(latest, weights_only=True)
        require(state["contract"] == contract and state["preprocessing"] == prep, "Neural resume contract mismatch")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        ctx.log(f"RESUME {name} {exp} epoch={state['epoch']} batch={state['batch_cursor']}")

    def checkpoint():
        state.update(model=net.state_dict(), optimizer=optimizer.state_dict(), rng=torch.get_rng_state())
        save_torch(latest, state)

    while not state["complete"]:
        epoch = state["epoch"]
        net.train()
        tick = time.perf_counter()
        for index, batch in enumerate(batches(epoch)):
            if index < state["batch_cursor"]:
                continue
            if reason := control.stopping():
                state["epoch_seconds"] += time.perf_counter() - tick
                checkpoint()
                raise Pause(reason)
            optimizer.zero_grad(set_to_none=True)
            loss, n = batch_loss(net, batch)
            require(torch.isfinite(loss).item() and n > 0, f"{name}: invalid training batch loss")
            loss.backward()
            optimizer.step()
            state["epoch_sum"] += loss.detach().item() * n
            state["epoch_n"] += n
            state["batch_cursor"] = index + 1
            if epoch == 1 and index == 0:
                ctx.log(f"BATCH {name} {exp} first_batch_seconds={time.perf_counter() - tick:.3f}, targets={n}")
        state["epoch_seconds"] += time.perf_counter() - tick
        require(state["epoch_n"] == ctx.statistics["train"]["targets"], "Incomplete training target coverage")
        valid_start = time.perf_counter()
        val = metrics(ctx.targets["validation"].correct.to_numpy(), predict(net, "validation"), ctx.cfg)
        valid_seconds = time.perf_counter() - valid_start
        state["fit_seconds"] += state["epoch_seconds"]
        row = {"step": epoch, "training_loss": state["epoch_sum"] / state["epoch_n"],
               "fit_seconds": state["epoch_seconds"], "validation_seconds": valid_seconds,
               **{f"val_{key}": value for key, value in val.items()}}
        state["history"].append(row)
        key = (val["auc"], -val["log_loss"])
        if not state["best_step"] or key > tuple(state["best_key"]):
            state.update(best_key=list(key), best_step=epoch,
                         best_model={k: v.detach().clone() for k, v in net.state_dict().items()})
            save_torch(best_path, {"model": state["best_model"], "contract": contract, "preprocessing": prep,
                                   "step": epoch, "validation": val})
        if state["patience_anchor"] is None or val["auc"] > state["patience_anchor"] + cfg["min_delta"]:
            state.update(patience_anchor=val["auc"], stale=0)
        else:
            state["stale"] += 1
        ctx.log(f"EPOCH {name} {exp} step={epoch}, train loss={row['training_loss']:.6f}, "
                f"val AUC={val['auc']:.6f}, fit={row['fit_seconds']:.1f}s, val={valid_seconds:.1f}s")
        state.update(epoch=epoch + 1, batch_cursor=0, epoch_sum=0.0, epoch_n=0, epoch_seconds=0.0,
                     complete=epoch >= cfg["epochs"] or state["stale"] >= cfg["patience"])
        checkpoint()
    best = state["best_step"]
    val = {key.removeprefix("val_"): value for key, value in state["history"][best - 1].items() if key.startswith("val_")}
    # Reconcile a best file if a hard stop occurred between best and latest writes.
    payload = {"model": state["best_model"], "contract": contract, "preprocessing": prep, "step": best, "validation": val}
    save_torch(best_path, payload)
    net.load_state_dict(payload["model"])
    return finish(ctx, name, exp, best_path, predict(net, "validation"), state["history"], state["fit_seconds"],
                  prep, best, state["started_at"])


class KTTask:
    def __init__(self, ctx, name):
        self.ctx, self.name, self.data = ctx, name, Sequences(ctx, name)

    def create(self):
        return sequence_model(self.name, self.ctx.cfg[self.name], self.data.pad + 1)

    def batches(self, epoch):
        return self.data.batches("train", epoch)

    def loss(self, net, batch):
        q, r, ids = self.data.collate(batch)
        p, reg = sequence_forward(net, self.name, q, r)
        valid = ids >= 0
        return F.binary_cross_entropy(p[valid], r[valid].float()) + reg, int(valid.sum())

    @torch.inference_mode()
    def predict(self, net, split):
        net.eval()
        values = np.full(len(self.ctx.targets[split]), np.nan, dtype=np.float32)
        for windows in self.data.batches(split):
            q, r, ids = self.data.collate(windows)
            p, _ = sequence_forward(net, self.name, q, r)
            valid = ids >= 0
            index = ids[valid].numpy()
            require(len(np.unique(index)) == len(index) and np.isnan(values[index]).all(),
                    "Duplicate event prediction")
            values[index] = p[valid].numpy()
        require(np.isfinite(values).all(), "Unfilled event prediction")
        return values


def train_kt(ctx, name, exp, control):
    task = KTTask(ctx, name)
    result = sequence_smoke(ctx, name, task.data)
    dump(ctx.run_folder(name, exp) / "smoke.json", result)
    ctx.log(f"SMOKE PASSED {name}: causal, padding, alignment, gradient and checkpoint")
    return train_neural(ctx, name, exp, control, task.create, task.batches, task.loss, task.predict, task.data.policy)
