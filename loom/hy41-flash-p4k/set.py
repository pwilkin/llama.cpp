#!/usr/bin/env python3
"""Changes the prefill chunk of an installed card. usage: set.py CARD prefill=N (the programs must be built for at least N)"""
import re
import sys
from pathlib import Path

path, size = Path(sys.argv[1]) / "model.json", int(sys.argv[2].removeprefix("prefill="))
text, n = re.subn(r'("prefill_capacity": )\d+', rf"\g<1>{size}", path.read_text())
assert n == 1, n
path.unlink()  # the file can be a hard link to another copy of the card
path.write_text(text)
