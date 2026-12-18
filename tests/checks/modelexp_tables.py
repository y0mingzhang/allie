"""modelexp.tables finds and checks every table a policy trains on: plain, cooldown, recent tail, recent tail over a
cooldown. CPU only.

    .venv/bin/python tests/checks/modelexp_tables.py
"""

import json
import tempfile
from pathlib import Path

from allie.experiments import modelexp as mx


def names(policy, tokens=60e9):
    got = mx.tables(w, [dict(policy=policy, final_tokens=tokens)])
    return {Path(k).stem for k in got}


def refused(*args):
    try:
        names(*args)
    except AssertionError:
        return True
    return False


with tempfile.TemporaryDirectory() as tmp:
    tmp = mx.RECIPES = Path(tmp)
    w = dict(pin=tmp / "pin.json", history=tmp / "history.json")
    w["pin"].write_text(json.dumps(dict(sha256="pin", inventory={"21510": 9})))
    w["history"].write_text("{}")
    table = dict(kind="shares", pin_digest="pin", weights={"21510": 1.0}, training_tokens=60e9, basis="disk")
    for name, x in dict(a={}, b={}, old=dict(pin_digest="old"), late=dict(kind="anneal", args=dict(start=0.6))).items():
        (tmp / f"{name}.json").write_text(json.dumps(table | x))
    assert names("natural") == set()
    assert names("table:a") == names("recent90(2026-06,held):table:a") == {"a"}
    for tail in ("", "recent90(2026-06):", "recent90(2026-06,p=0.5):", "recent90(2026-06,held):"):
        assert names(f"{tail}cool60(table:a):table:b+otb_x2") == {"a", "b"}, tail
        assert names(f"{tail}cool60(table:a):table:late") == {"a", "late"}, tail
        assert names(f"{tail}cool60:table:b") == {"b"}, tail
        for bad in (
            "cool60(table:old):table:b",
            "cool60(table:a):table:old",
            "cool70(table:a):table:late",
            "table:late",
        ):
            assert refused(tail + bad), tail + bad
        assert refused(f"{tail}cool60(table:a):table:b", 25e9), tail
print("ok")
