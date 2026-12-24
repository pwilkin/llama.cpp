#!/usr/bin/env python3
"""Changes drafting settings of an installed card. usage: set.py CARD [depth=1..7] [stop=P] [drop=P]
stop: no draft is verified after one whose running confidence is below P; drop: a last draft below P is not verified either"""
import json
import re
import sys
from pathlib import Path

card, settings = Path(sys.argv[1]), dict(a.split("=") for a in sys.argv[2:])


def edit(name, *subs):
    path = card / name
    text = path.read_text()
    for pattern, value in subs:
        text, n = re.subn(pattern, lambda m: m[1] + value + m[2], text)
        assert n == 1, f"{name}: {n} matches of {pattern}"
    path.unlink()  # the file can be a hard link to another copy of the card
    path.write_text(text)


if "depth" in settings:
    depth = int(settings.pop("depth"))
    assert 1 <= depth <= 7
    edit("model.json", (r'("draft_depth": )\d+()', str(depth)))
    levels = (8192 // depth).bit_length()  # proposing blocks of an 8192-token epoch
    edit("program/prepare.loom", (r"(%block_full = scalar.constant )\d+( : i64)", str(depth)), (r"(%level_cap = scalar.constant )\d+( : i32)", str(levels)))
if "stop" in settings:
    edit("program/llm.loom", (r"(%conf_min = scalar.constant )[\d.]+( : f32)", repr(float(settings.pop("stop")))))
if "drop" in settings:
    edit("program/llm.loom", (r"(%drop_thr = scalar.constant )[\d.]+( : f32)", repr(float(settings.pop("drop")))))
assert not settings, f"unknown settings {settings}"
