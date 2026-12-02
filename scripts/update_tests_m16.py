"""Update the test file for the M00-M18 registry."""

from __future__ import annotations

from pathlib import Path

path = Path("tests/test_v2_extra.py")
text = path.read_text(encoding="utf-8")

text = text.replace(
    '@pytest.mark.parametrize("model_id", ["M12", "M13", "M14", "M15"])',
    '@pytest.mark.parametrize("model_id", ["M12", "M13", "M14", "M15", "M16", "M17", "M18"])',
)
text = text.replace(
    'def test_registry_has_eighteen_models():\n    assert len(MODEL_IDS) == 18\n    assert MODEL_IDS[-4:] == ("M12", "M13", "M14", "M15")',
    'def test_registry_covers_m00_to_m18():\n    assert len(MODEL_IDS) == 21\n    assert MODEL_IDS[-7:] == ("M12", "M13", "M14", "M15", "M16", "M17", "M18")',
)
path.write_text(text, encoding="utf-8")
print("tests updated")
