"""Allow M16-M18 in the legacy registry test."""

from __future__ import annotations

from pathlib import Path

path = Path("tests/test_v2.py")
text = path.read_text(encoding="utf-8")
old = '''        "M10", "M11", "M12", "M13", "M14", "M15",
    }'''
new = '''        "M10", "M11", "M12", "M13", "M14", "M15", "M16", "M17", "M18",
    }'''
assert old in text
path.write_text(text.replace(old, new, 1), encoding="utf-8")
print("legacy test updated")
