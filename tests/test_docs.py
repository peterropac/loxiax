"""The README's code blocks run, in order, as one script (so documentation cannot rot)."""

import re
from pathlib import Path

ROOT = Path(__file__).parents[1]


def python_blocks(path):
    return re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), re.S)


def test_readme_code_runs():
    ns = {}
    for i, block in enumerate(python_blocks(ROOT / "README.md")):
        try:
            exec(compile(block, f"README.md block {i}", "exec"), ns)  # noqa: S102
        except Exception as e:  # pragma: no cover - show which block broke
            raise AssertionError(f"README.md python block {i} failed:\n{block}") from e
