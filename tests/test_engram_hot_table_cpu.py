#!/usr/bin/env python3
"""CPU-only check of the Engram hot-table insert policy in src/engram_tp3.cu (no GPU, no model files).

This mirrors, line for line, shadow_find(), shadow_find_pin(), shadow_begin_batch() and shadow_insert()
plus the hit/miss pass of gather_misses() / prepare_slot_bulk(). It runs the same workload twice:

  --policy old : the insert from v0.1.0-alpha (a full table overwrites the new tag's home slot)
  --policy new : the insert from this fix (a full table replaces the first entry the batch is not using)

Each batch looks up a random mix of tags. Some are already resident and some are new, and a few are
picked on purpose because their home slot holds a resident tag in the same batch. After the inserts,
every tag the batch needs must still be findable, because that is what engram_probe_tag() reads on the
device. Exit 0 = no lost rows.

    python3 tests/test_engram_hot_table_cpu.py --policy old   # expected: FAIL (lost rows)
    python3 tests/test_engram_hot_table_cpu.py --policy new   # expected: PASS
"""
import argparse
import random
import sys

M64 = (1 << 64) - 1


def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


class Table:
    def __init__(self, cap, policy):
        self.cap, self.mask, self.policy = cap, cap - 1, policy
        self.v = [0] * cap
        self.pin = [0] * cap
        self.ep = 0

    def home(self, tag):
        return splitmix64(tag) & 0xFFFFFFFF & self.mask

    def find(self, tag):
        idx = self.home(tag)
        for _ in range(self.cap):
            t = self.v[idx]
            if t == 0:
                return -1
            if t == tag:
                return idx
            idx = (idx + 1) & self.mask
        return -1

    def begin_batch(self):
        self.ep = (self.ep + 1) & 0xFFFFFFFF
        if self.ep == 0:
            self.pin = [0] * self.cap
            self.ep = 1

    def find_pin(self, tag):
        idx = self.find(tag)
        if idx >= 0 and self.policy == "new":
            self.pin[idx] = self.ep
        return idx

    def insert(self, tag):
        idx = self.home(tag)
        for _ in range(self.cap):
            if self.v[idx] == 0:
                self.v[idx] = tag
                self.pin[idx] = self.ep
                return idx
            idx = (idx + 1) & self.mask
        home = self.home(tag)
        if self.policy == "old":
            self.v[home] = tag
            return home
        idx = home
        for _ in range(self.cap):
            if self.pin[idx] != self.ep:
                break
            idx = (idx + 1) & self.mask
        if self.pin[idx] == self.ep:
            idx = home
        self.v[idx] = tag
        self.pin[idx] = self.ep
        return idx


def run(policy, cap=1024, batches=2000, batch_tags=576, seed=1):
    rng = random.Random(seed)
    t = Table(cap, policy)
    universe = 50 * cap
    lost_rows = lost_batches = 0
    for b in range(batches):
        need = set(rng.randrange(1, universe) for _ in range(batch_tags // 2))
        # add new tags whose home slot holds a tag this batch also needs (the case that loses rows)
        for _ in range(batch_tags // 2):
            cand = rng.randrange(1, universe)
            if t.v[t.home(cand)] in need:
                need.add(cand)
        t.begin_batch()
        misses = sorted(tag for tag in need if t.find_pin(tag) < 0)  # gather_misses: sort + unique
        for tag in misses:
            t.insert(tag)
        lost = [tag for tag in need if t.find(tag) < 0]
        if lost:
            lost_batches += 1
            lost_rows += len(lost)
    return lost_batches, lost_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["old", "new"], default="new")
    a = ap.parse_args()
    lb, lr = run(a.policy)
    print(f"policy={a.policy} cap=1024 batches=2000: {lb} batches lost {lr} rows they still needed")
    return 0 if lr == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
