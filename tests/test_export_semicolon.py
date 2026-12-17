"""CSV opened where the list separator is ";" (Russian and most European Excel).

Such a spreadsheet splits our comma-separated text on ";" (and may break a row at a line end inside
it), so a formula in the middle of a cell would start a cell of its own.
"""

import csv
import io

import pytest

from zerkalo.export import to_csv

FORMULA_STARTS = ("=", "+", "-", "@", "＝", "＋", "－", "＠")


def _cells(text, delimiter):
    return [c for row in csv.reader(io.StringIO(text[1:], newline=""), delimiter=delimiter) for c in row]


@pytest.mark.parametrize("separator", [";", "\t", "\n", "\r\n", "\r"])
@pytest.mark.parametrize("start", FORMULA_STARTS)
def test_no_cell_starts_a_formula_after_a_separator(separator, start):
    text = to_csv(("id", "text"), [{"id": 1, "text": f"ok{separator}{start}SUM(1)"}])
    for delimiter in (",", ";", "\t"):
        assert not [c for c in _cells(text, delimiter) if c.startswith(FORMULA_STARTS)]


def test_nested_values_and_column_names_are_covered():
    text = to_csv(("mean: a;=b",), [{"mean: a;=b": ["x;=SUM(1)"]}])
    assert ";=" not in text and text.count(";'=") == 2


def test_ordinary_text_and_numbers_are_unchanged():
    value = "yes; really - a=b, x@y.z\nsecond line"
    text = to_csv(("a", "b"), [{"a": value, "b": -0.5}])
    assert list(csv.reader(io.StringIO(text[1:], newline=""))) == [["a", "b"], [value, "-0.5"]]
