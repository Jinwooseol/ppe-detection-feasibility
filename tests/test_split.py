"""Photographer-held-out split: grouping, near-duplicate merging, balance and the random baseline."""
from __future__ import annotations

import random
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from ppe import split
from ppe.common import CID, NAMES

K = len(NAMES)
TARGET = {"train": 0.7, "val": 0.1, "test": 0.2}     # share of the images, and of every class
NEAR = 6                                             # hash bits: at most this many differ in a near-duplicate


def no_duplicates(n):
    """A distance matrix without any near-duplicate pair, in the form hamming() returns."""
    return np.full((n, n), 64, np.uint8)


def photo_table(sizes, seed=0):
    """One row per image. Every photographer shoots the three common classes and three of the others,
    so a split that ignored classes would leave the rarer ones badly out of balance."""
    rng = np.random.default_rng(seed)
    rows = []
    for pid, n in enumerate(sizes):
        special = rng.choice(np.arange(3, K), size=3, replace=False)
        for _ in range(n):
            counts = np.zeros(K, int)
            counts[:3] = rng.random(3) < 0.8
            counts[special] = rng.random(3) < 0.6
            rows.append({"photographer_id": 100 + pid, "counts": (counts * rng.integers(1, 4, K)).tolist()})
    return rows


def scene(seed):
    """A smooth random colour pattern, 256 px square."""
    coarse = np.random.default_rng(seed).integers(0, 256, (6, 6, 3), dtype=np.uint8)
    return Image.fromarray(coarse).resize((256, 256), Image.Resampling.BICUBIC)


@pytest.fixture(scope="module")
def table():
    """784 images from 111 photographers: one source of 60 images and 110 with 1 to 12 each."""
    return photo_table([60] + np.random.default_rng(0).integers(1, 13, 110).tolist())


@pytest.fixture(scope="module")
def groups(table):
    return split.build_groups(table, no_duplicates(len(table)))[0]


@pytest.fixture(scope="module")
def group_split(table, groups):
    return split.stratified_group_split(table, groups)


# ---------------------------------------------------------------- near-duplicates and groups
def test_hamming_counts_differing_bits():
    """The distance is the number of differing hash bits; an image is never its own near-duplicate."""
    h = np.array([0b0000, 0b1011, 2**64 - 1], np.uint64)
    assert split.hamming(h).tolist() == [[64, 3, 64], [3, 64, 61], [64, 61, 64]]


def test_phash_keeps_copies_close_and_other_photos_apart(tmp_path):
    """A resized or re-encoded copy stays within the near-duplicate distance and joins the original's
    group although it comes from another photographer; an unrelated photo does not."""
    original = scene(0)
    original.save(tmp_path / "original.png")
    original.save(tmp_path / "same.png")
    original.resize((160, 120), Image.Resampling.BILINEAR).save(tmp_path / "resized.png")
    original.save(tmp_path / "reencoded.jpg", quality=75)
    scene(1).save(tmp_path / "other.png")
    names = ["original.png", "same.png", "resized.png", "reencoded.jpg", "other.png"]

    dist = split.hamming(split.phash([tmp_path / n for n in names], tmp_path / "phash64.npy"))
    assert dist[0, 1] == 0
    assert dist[0, 2] <= NEAR and dist[0, 3] <= NEAR
    assert dist[:4, 4].min() > NEAR

    groups, links = split.build_groups([{"photographer_id": p} for p in (1, 2, 3, 4, 5)], dist)
    assert groups == [0, 0, 0, 0, 1]
    assert links["photographer_merges"] == 3


def test_groups_are_photographers_merged_by_near_duplicates():
    """One group per photographer; a cross-photographer pair 6 bits apart merges two groups, 7 bits
    does not, and images without a photographer record stay on their own."""
    rows = [{"photographer_id": p} for p in (1, 1, 2, 2, 3, -1, -1)]
    dist = no_duplicates(len(rows))
    for i, j, d in ((0, 1, 2), (1, 2, NEAR), (3, 4, NEAR + 1)):
        dist[i, j] = dist[j, i] = d

    groups, links = split.build_groups(rows, dist)
    assert groups == [0, 0, 0, 0, 1, 2, 3]
    assert links == {"near_duplicate_pairs": 2, "photographer_merges": 1}


# ---------------------------------------------------------------- the split
def test_no_photographer_on_both_sides(table, group_split):
    """Every photographer's images land in exactly one of train / val / test."""
    sides = {}
    for r, s in zip(table, group_split):
        sides.setdefault(r["photographer_id"], set()).add(s)
    assert all(len(s) == 1 for s in sides.values())
    assert set(group_split) == set(TARGET)


def test_class_shares_are_near_target(table, group_split):
    """Each class has close to 70 / 10 / 20 % of its images in train / val / test, and so have the images."""
    has = np.array([np.minimum(r["counts"], 1) for r in table])
    side = np.array(group_split)
    for name, target in TARGET.items():
        share = has[side == name].sum(axis=0) / has.sum(axis=0)
        assert np.abs(share - target).max() < 0.08, name      # a split by size alone is off by 0.35 here
        assert abs((side == name).mean() - target) < 0.02, name


def test_sources_above_the_share_limit_stay_in_training(monkeypatch):
    """A source above 3 % of the images stays in train even when the test split needs images more."""
    sizes = [280, 20] + [4] * 25                     # 400 images: 70 %, 5 %, then 1 % each
    rows = [{"photographer_id": p, "counts": [1] + [0] * (K - 1)} for p, n in enumerate(sizes) for _ in range(n)]
    groups, _ = split.build_groups(rows, no_duplicates(len(rows)))

    def sides():
        out = {}
        for r, s in zip(rows, split.stratified_group_split(rows, groups)):
            out.setdefault(r["photographer_id"], set()).add(s)
        return out

    kept = sides()
    assert kept[0] == {"train"} and kept[1] == {"train"}
    # the two big sources are placed first and fill train past its target, so every small one is held out
    assert [p for p, s in kept.items() if s != {"train"}] == list(range(2, len(sizes)))

    # With train already at its 70 % target, the greedy step alone would send the 5 % source to test.
    monkeypatch.setattr(split, "MAX_HELDOUT_SHARE", 1.0)
    assert sides()[1] == {"test"}


def test_split_is_reproducible(table, groups, group_split):
    """The split depends on the fixed seed only, not on the state of the global random generator."""
    random.seed(123)
    assert split.stratified_group_split(table, groups) == group_split
    sizes = Counter(group_split)
    assert split.random_split(table, sizes) == split.random_split(table, sizes)


def test_random_baseline_has_the_same_sizes_but_leaks(table, groups, group_split):
    """The baseline assigns images, not photographers: same split sizes, photographers on both sides."""
    sizes = Counter(group_split)
    baseline = split.random_split(table, sizes)
    assert Counter(baseline) == sizes

    dist = no_duplicates(len(table))
    leak = lambda s: split.summarise(table, s, groups, dist)["test_images_whose_photographer_is_in_train"]
    assert leak(group_split) == 0.0
    assert leak(baseline) > 0.5


def test_summary_counts_leakage_per_test_image():
    """The split table of the README: sizes, photographers, and the two leakage rates of the test set."""
    def counts(**per_class):
        row = [0] * K
        for name, n in per_class.items():
            row[CID[name]] = n
        return row

    rows = [{"photographer_id": 1, "counts": counts(person=2, helmet=1)},    # train
            {"photographer_id": 1, "counts": counts(person=1)},              # test, photographer also in train
            {"photographer_id": 2, "counts": counts(person=1, helmet=2)},    # train
            {"photographer_id": 2, "counts": counts(head=1)},                # val
            {"photographer_id": 3, "counts": counts(person=3)},              # test
            {"photographer_id": 3, "counts": counts(person=1)}]              # test
    sides = ["train", "test", "train", "val", "test", "test"]
    dist = no_duplicates(len(rows))
    dist[0, 1] = dist[1, 0] = 4          # the first test image is a near-duplicate of a training image

    s = split.summarise(rows, sides, [0, 0, 1, 1, 2, 2], dist)
    assert [s[k]["images"] for k in ("train", "val", "test")] == [2, 1, 3]
    assert s["test"]["photographers"] == 2 and s["test"]["largest_photographer_share"] == 0.6667
    assert s["train"]["instances"]["helmet"] == 3 and s["train"]["images_with_class"]["helmet"] == 2
    assert s["test"]["instances"]["person"] == 5 and s["test"]["images_with_class"]["person"] == 3
    assert s["test_images_whose_photographer_is_in_train"] == 0.3333
    assert s["test_images_with_near_duplicate_in_train"] == 0.3333
