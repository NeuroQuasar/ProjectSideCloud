import pytest

from calculator import calc


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", 14),
        ("10 - 3", 7),
        ("2^8", 256),
        ("16 mod 3", 1),
        ("sin(radians(90))", 1),
        ("sqrt(16)", 4),
        ("abs(-7)", 7),
        ("log10(100)", 2),
        ("floor(pi)", 3),
        ("ceil(pi)", 4),
        ("pi", 3.141592653589793),
    ],
)
def test_calc(expression, expected):
    assert calc(expression) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expression",
    ["1 / 0", "__import__('os')", "open('/tmp/test')", "2 +"],
)
def test_calc_rejects_invalid_or_unsafe_input(expression):
    with pytest.raises(ValueError):
        calc(expression)
