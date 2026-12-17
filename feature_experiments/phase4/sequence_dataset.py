"""Read the frozen learner histories and assign each target to exactly one window."""
import json
import random
from dataclasses import dataclass

import numpy as np
import torch

from core import HIST, META, require


@dataclass
class Window:
    q: np.ndarray
    r: np.ndarray
    target: np.ndarray


def slices(length, context, overlap):
    if length <= 1:
        return
    if not context:
        yield 0, 1, length
        return
    require(0 < overlap <= context, "Invalid attention overlap")
    first, start = 1, 0
    while first < length:
        end = min(length, start + context + 1)
        yield start, first, end
        first, start = end, end - overlap


class Sequences:
    def __init__(self, ctx, model):
        self.ctx = ctx
        self.cfg = ctx.cfg[model]
        self.pad = len(ctx.skill)
        require(set(ctx.skill.values()) == set(range(self.pad)), "Skill index must be contiguous")
        self.policy = {
            "predictors": ["target skill", "past skill and correctness"],
            "skill_mapping": ctx.skill, "padding_token": self.pad, "padding": "right",
            "context": self.cfg["context"] or "full learner history",
            "overlap": self.cfg.get("overlap", 0),
            "window": "target slots are disjoint; overlap is context-only; context=64 bounds previous interactions",
            "position_0": "context only", "oov": "frozen common-target policy, no added filtering",
            "batch": "sorted by length, bounded by batch size and padded token budget; batches shuffled by epoch",
        }
        self.cache = {}

    def windows(self, split):
        if split in self.cache:
            return self.cache[split]
        table = self.ctx.targets[split]
        targets = {key: (i, uid, order, y)
                   for i, (key, uid, order, y) in enumerate(table[META].itertuples(index=False, name=None))}
        used, learners, total, result = set(), set(), 0, []
        with (HIST / split / "histories.jsonl").open() as stream:
            for line in stream:
                history = json.loads(line)
                uid, events = history["uid"], history["events"]
                require(uid not in learners, "Duplicate history")
                learners.add(uid)
                total += len(events)
                q, r, target = [], [], []
                previous = -1
                for position, event in enumerate(events):
                    skill, y, order = event["skill_idx"], event["correct"], event["order_id"]
                    require(skill == self.ctx.skill[str(event["skill_id"])] and y in (0, 1)
                            and order > previous and event["model_position"] == position
                            and event["split"] == split and event["user_id"] == uid
                            and bool(event["common_target"]) == bool(position),
                            "Frozen history has incorrect skill/order/label")
                    previous = order
                    q.append(skill)
                    r.append(y)
                    index = -1
                    if position:
                        index, user, expected_order, label = targets[event["event_id"]]
                        require((uid, order, y) == (user, expected_order, label) and index not in used,
                                "Event alignment mismatch")
                        used.add(index)
                    target.append(index)
                q, r, target = (np.asarray(a, dtype=np.int64) for a in (q, r, target))
                for start, first, end in slices(len(events), self.cfg["context"], self.cfg.get("overlap", 0)):
                    ids = target[start:end].copy()
                    ids[:first - start] = -1
                    result.append(Window(q[start:end], r[start:end], ids))
        stats = self.ctx.statistics[split]
        coverage = np.concatenate([window.target[window.target >= 0] for window in result])
        require(len(learners) == stats["learners"] and total == stats["interactions"]
                and len(used) == len(table) and np.array_equal(np.sort(coverage), np.arange(len(table))),
                f"Incomplete or duplicate window coverage: {split}")
        self.cache[split] = sorted(result, key=lambda w: len(w.q))
        return self.cache[split]

    def batches(self, split, epoch=None):
        batches, bucket = [], []
        for window in self.windows(split):
            size = len(bucket) + 1
            if bucket and (size > self.cfg["batch_size"] or size * len(window.q) > self.cfg["max_batch_tokens"]):
                batches.append(bucket)
                bucket = []
            bucket.append(window)
        if bucket:
            batches.append(bucket)
        if epoch is not None:
            random.Random(self.ctx.cfg["seed"] + epoch).shuffle(batches)
        return batches

    def collate(self, windows):
        shape = len(windows), max(len(w.q) for w in windows)
        q = np.full(shape, self.pad, dtype=np.int64)
        r = np.zeros(shape, dtype=np.int64)
        ids = np.full(shape, -1, dtype=np.int64)
        for row, window in enumerate(windows):
            end = len(window.q)
            q[row, :end], r[row, :end], ids[row, :end] = window.q, window.r, window.target
        return tuple(torch.from_numpy(x) for x in (q, r, ids))
