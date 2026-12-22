"""`rime.canonical_key`: one key a structure of plain Python values, in any process."""

from __future__ import annotations

import collections
import enum
import itertools
import subprocess
import sys

import pytest
import rime

_NESTED = "{'b': [1, 2.5, None], 'a': {'x', 'y', 'z'}, ('t', 1): {frozenset({3, 4}): b'raw'}}"


def _key(value: object) -> str:
    return rime.canonical_key("test.v1", value)


def test_dicts_and_sets_key_by_what_they_hold():
    items = [("a", 1), ("b", [2, 3]), ("c", {"d": {4, 5}}), (6, None)]
    keys = {_key(dict(order)) for order in itertools.permutations(items)}
    assert len(keys) == 1
    assert _key({1, 2, 3}) == _key({3, 1, 2})


def test_values_of_another_type_order_or_nesting_key_apart():
    values = [
        None, False, True, 0, 1, -1, 2**70, 10**5000, 0.0, -0.0, 1.0, float("inf"), "", "1", b"", b"1", "a\nb",
        [], (), set(), frozenset(), {}, [1], (1,), {1}, frozenset({1}), [1, 2], [2, 1], [[1], 2], [1, [2]],
        ["ab", "c"], ["a", "bc"], {"a": 1}, {"a": True}, {"a": {"b": 1}}, {1: "a"}, [("a", 1)], [None], [[]],
    ]
    assert len({_key(value) for value in values}) == len(values)


def test_equal_values_key_alike_however_they_are_shared():
    shared = [1, "x"]
    assert _key([shared, shared]) == _key([[1, "x"], [1, "x"]])
    assert _key(float("nan")) == _key(-float("nan"))


def test_a_str_that_is_not_utf_8_has_its_own_key():
    # As POSIX reads the file names b"log-\xff" and b"log-\xfe".
    names = ["log-\udcff", "log-\udcfe", "log-\xff", "log-\ufffd", "\ud83d\ude00", "\U0001f600"]
    assert len({_key(name) for name in names}) == len(names)
    assert _key({names[0]: 1}) == _key({"log-\udcff": 1})


def test_cycles_key_by_their_shape():
    def ring(length: int) -> list:
        nodes = [[index] for index in range(length)]
        for index, node in enumerate(nodes):
            node.append(nodes[(index + 1) % length])
        return nodes[0]

    assert _key(ring(3)) == _key(ring(3))
    assert _key(ring(3)) != _key(ring(4))
    held: dict = {"n": 1}
    held["self"] = held
    again: dict = {}
    again["self"] = again
    again["n"] = 1
    assert _key(held) == _key(again)


def test_depth_is_no_limit():
    def nested(depth: int) -> list:
        value: list = []
        for _ in range(depth):
            value = [value]
        return value

    assert _key(nested(200_000)) != _key(nested(200_001))


def test_another_process_hashing_otherwise_derives_the_same_key():
    script = f"import rime; print(rime.canonical_key('test.v1', {_NESTED}))"
    keys = {
        subprocess.run(
            [sys.executable, "-c", script], env={"PYTHONHASHSEED": seed}, capture_output=True, text=True, check=True
        ).stdout.strip()
        for seed in ("0", "1", "2")
    }
    assert keys == {_key(eval(_NESTED))}


def test_domains_separate_keys():
    assert rime.canonical_key("a", [1]) != rime.canonical_key("b", [1])


class _Color(enum.IntEnum):
    RED = 1


@pytest.mark.parametrize("value", [object(), _Color.RED, collections.OrderedDict(a=1), [1j], {"a": range(3)}])
def test_other_types_are_refused_by_name(value):
    with pytest.raises(TypeError, match="canonical_key takes"):
        _key(value)
