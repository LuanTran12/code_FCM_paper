"""Checks for the nested training sets of the learning curves (ML/16, ML/19, ML/20)."""

from ML.functions.learning_curve_splits import learning_curve_splits


def test_splits_are_nested_and_never_contain_the_held_out_run():
    runs = [f"r{i}" for i in range(8)]
    splits = learning_curve_splits(runs, "r3", n_permutations=4, seed=1)
    assert all("r3" not in train for _, _, train in splits)
    for permutation in range(4):
        sets = [set(train) for perm, _, train in splits if perm == permutation]
        assert all(a < b for a, b in zip(sets, sets[1:])) and len(sets[-1]) == 7


def test_splits_are_reproducible_and_respect_k_values():
    runs = [f"r{i}" for i in range(8)]
    first = learning_curve_splits(runs, "r0", n_permutations=3, seed=20261202, k_values=[1, 4, 7])
    assert first == learning_curve_splits(runs, "r0", n_permutations=3, seed=20261202, k_values=[1, 4, 7])
    assert [k for _, k, _ in first] == [1, 4, 7] * 3
