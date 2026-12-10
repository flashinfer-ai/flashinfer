from itertools import product

import pytest

from tests.infra.test_helpers.parametrize import valid_pairwise_product_cases


def _pairs(row):
    return {
        (i, row[i], j, row[j]) for i in range(len(row)) for j in range(i + 1, len(row))
    }


def test_valid_pairwise_covers_every_valid_pair_with_valid_rows():
    axes = [(1, 4, 16, 128), (64, 128, 256), (1, 4, 16), (1, 4, 16), (False, True)]

    def is_valid(row):
        return row[1] % row[0] == 0 and row[2] % row[3] == 0

    required = [(128, 256, 16, 4, False)]
    rows = valid_pairwise_product_cases(is_valid, required)(axes)

    assert all(is_valid(row) for row in rows)
    assert len(set(rows)) == len(rows)
    assert required[0] in rows
    valid_pairs = set().union(*(_pairs(r) for r in product(*axes) if is_valid(r)))
    assert valid_pairs <= set().union(*map(_pairs, rows))


def test_valid_pairwise_accepts_unhashable_values():
    axes = [({"a": 1}, {"a": 2}), ([1], [2]), (False, True)]
    rows = valid_pairwise_product_cases(lambda row: True)(axes)

    for i, j in ((0, 1), (0, 2), (1, 2)):
        for left, right in product(axes[i], axes[j]):
            assert any(row[i] == left and row[j] == right for row in rows)


def test_valid_pairwise_rejects_invalid_required_case():
    select = valid_pairwise_product_cases(lambda row: row[0] <= row[1], [(2, 1)])
    with pytest.raises(ValueError, match="not valid"):
        select([(1, 2), (1, 2)])
