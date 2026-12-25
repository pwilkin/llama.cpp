#!/usr/bin/env python3
"""Changes execution settings of an installed card. usage: set.py CARD [prefill=N] [sessions=N] [draft=N]
prefill: the prefill chunk (the programs must be built for at least N); sessions: most simultaneous conversations (the programs' HY_SESSIONS)"""
import json
import sys
from pathlib import Path

KEYS = {"prefill": "prefill_capacity", "sessions": "max_sessions", "draft": "draft_depth"}
path = Path(sys.argv[1]) / "model.json"
card = json.loads(path.read_text())
for setting in sys.argv[2:]:
    key, value = setting.split("=")
    for preset in card["presets"].values():
        preset["execution"][KEYS[key]] = int(value)
path.unlink()  # the file can be a hard link to another copy of the card
path.write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n")
