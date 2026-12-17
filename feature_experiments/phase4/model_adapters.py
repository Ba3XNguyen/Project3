"""Use the repository's pyKT implementations with explicit next-step alignment."""
import importlib
import io
import sys
import types

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from core import PYKT, require
from sequence_dataset import Window, slices


def sequence_model(name, cfg, nskills):
    package = "phase4_local_pykt"
    if package not in sys.modules:
        module = types.ModuleType(package)
        module.__path__ = [str(PYKT)]
        sys.modules[package] = module
    source = importlib.import_module(f"{package}.{name}")
    if name == "dkvmn":
        return source.DKVMN(nskills, cfg["dim_s"], cfg["size_m"], cfg["dropout"])
    if name == "sakt":
        return source.SAKT(nskills, cfg["context"], cfg["emb_size"], cfg["num_attn_heads"],
                           cfg["dropout"], cfg["num_en"])
    return source.AKT(nskills, cfg["n_pid"], cfg["d_model"], cfg["n_blocks"], cfg["dropout"],
                      d_ff=cfg["d_ff"], final_fc_dim=cfg["final_fc_dim"], num_attn_heads=cfg["num_attn_heads"])


def sequence_forward(model, name, q, r):
    if name == "sakt":
        p = model(q[:, :-1], r[:, :-1], q[:, 1:])
        return F.pad(p, (1, 0)), 0.0
    if name == "akt":
        return model(q, r)
    return model(q, r), 0.0


def mlp_model(width, cfg):
    first, second = cfg["hidden"]
    return nn.Sequential(nn.Linear(width, first), nn.ReLU(), nn.Dropout(cfg["dropout"]),
                         nn.Linear(first, second), nn.ReLU(), nn.Dropout(cfg["dropout"]),
                         nn.Linear(second, 1), nn.Flatten(0))


def sequence_smoke(ctx, model_name, data):
    torch.manual_seed(ctx.cfg["seed"])
    cfg = ctx.cfg[model_name]
    create = lambda: sequence_model(model_name, cfg, data.pad + 1)
    net = create().eval()
    q = torch.tensor([[0, 2, 4, 6, data.pad, data.pad], [6, 5, 4, 3, 2, 1]])
    r = torch.tensor([[1, 0, 1, 0, 0, 0], [0, 1, 0, 1, 0, 1]])
    ids = torch.tensor([[-1, 0, 1, 2, -1, -1], [-1, 3, 4, 5, 6, 7]])
    mask = ids >= 0
    with torch.no_grad():
        base, reg = sequence_forward(net, model_name, q, r)
        require(base.shape == r.shape and torch.isfinite(base).all() and ((base >= 0) & (base <= 1)).all(),
                f"{model_name}: invalid forward shape or probabilities")
        require(float(reg) == 0.0, "This benchmark must be skill-only")
        for pos in (1, 2, 3):
            other = r.clone()
            other[0, pos] = 1 - other[0, pos]
            p, _ = sequence_forward(net, model_name, q, other)
            torch.testing.assert_close(base[0, pos], p[0, pos], rtol=0, atol=1e-6)
            changed_q, changed_r = q.clone(), r.clone()
            changed_q[0, pos+1:] = (changed_q[0, pos+1:] + 1) % data.pad
            changed_r[0, pos+1:] = 1 - changed_r[0, pos+1:]
            p, _ = sequence_forward(net, model_name, changed_q, changed_r)
            torch.testing.assert_close(base[0, pos], p[0, pos], rtol=0, atol=1e-6)
        alone, _ = sequence_forward(net, model_name, q[:1, :4], r[:1, :4])
        torch.testing.assert_close(base[0, 1:4], alone[0, 1:4], rtol=0, atol=1e-6)
        reversed_p, _ = sequence_forward(net, model_name, q.flip(0), r.flip(0))
        torch.testing.assert_close(base, reversed_p.flip(0), rtol=0, atol=1e-6)
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    before = {key: value.detach().clone() for key, value in net.named_parameters()}
    p, reg = sequence_forward(net, model_name, q, r)
    loss = F.binary_cross_entropy(p[mask], r[mask].float()) + reg
    require(torch.isfinite(loss), "Smoke loss is non-finite")
    loss.backward()
    gradients = [v.grad for v in net.parameters() if v.grad is not None]
    require(gradients and all(torch.isfinite(g).all() for g in gradients), "Smoke gradients are non-finite")
    optimizer.step()
    require(any(not torch.equal(v, before[k]) for k, v in net.named_parameters()), "Optimizer didn't update parameters")
    buffer = io.BytesIO()
    torch.save({"model": net.state_dict(), "optimizer": optimizer.state_dict()}, buffer)
    buffer.seek(0)
    restored = create().eval()
    state = torch.load(buffer, weights_only=True)
    restored.load_state_dict(state["model"])
    torch.optim.Adam(restored.parameters()).load_state_dict(state["optimizer"])
    with torch.no_grad():
        expected, _ = sequence_forward(net.eval(), model_name, q, r)
        returned, _ = sequence_forward(restored, model_name, q, r)
    torch.testing.assert_close(expected, returned, rtol=0, atol=0)
    toy_q = np.asarray([0, 1, 2])
    toy_r = np.asarray([0, 0, 1])
    q_pad, _, ids_pad = data.collate([Window(toy_q, toy_r, np.asarray([-1, 6, 7])),
                                     Window(toy_q[:2], toy_r[:2], np.asarray([-1, 8]))])
    require(q_pad[0, 0] == 0 and q_pad[1, 2] == data.pad and ids_pad[1, 2] == -1
            and (ids_pad >= 0).sum() == 3, "Invalid padding or context mask")
    spans = list(slices(151, cfg["context"], cfg.get("overlap", 0)))
    require([i for _, first, end in spans for i in range(first, end)] == list(range(1, 151))
            and all(start < first < end for start, first, end in spans), "Window boundary failed")
    coverage = {split: sum(np.count_nonzero(w.target >= 0) for w in data.windows(split))
                for split in ("train", "validation")}
    return {"status": "PASSED", "checks": ["shape/probability", "target label perturbation", "future perturbation",
            "right padding", "learner reset", "masked loss", "backprop/update", "save/reload",
            "window boundary", "frozen event-ID alignment"], "targets": coverage, "smoke_loss": float(loss.detach())}
