"""Boundary tests: enforce architectural invariants via static import checks."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src" / "speech"

BANNED_IN_PIPELINE = {"modal", "fastapi", "twilio", "websocket", "websockets"}
BANNED_IN_CHANNELS = {"torch", "transformers", "nemo", "groq", "openai"}


def _imports_of(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                mods.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mods.add(node.module.split(".")[0])
    return mods


def test_pipeline_is_channel_agnostic():
    for f in (SRC / "pipeline").rglob("*.py"):
        banned = _imports_of(f) & BANNED_IN_PIPELINE
        assert not banned, f"{f.name} imports banned transport modules: {banned}"


def test_channels_hold_no_model_sdks():
    for f in (SRC / "channels").rglob("*.py"):
        banned = _imports_of(f) & BANNED_IN_CHANNELS
        assert not banned, f"{f.name} imports provider SDKs: {banned}"


def test_no_catch_all_utility_module():
    assert not (SRC / "utils.py").exists()
    assert not (SRC / "util.py").exists()
    assert not (SRC / "helpers.py").exists()
