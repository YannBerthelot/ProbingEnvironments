"""The README's and the docs' examples run as written.

Contract (RELEASING.md §3, and the README's own promise): every ```python
block of README.md and of the docs pages executes without raising, each in a
fresh Python process, as a user would paste it into a new script. One block
cannot lean on what another imported. The canaries page names a placeholder,
``MyAdaptor``, which these runs bind to the package's reference agent
(tests/canaries/reference_sac.py). The examples train PPO, so this is a medium
test.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["README.md", "docs/canaries.md", "docs/upgrading.md"]
PRELUDE = {
    "docs/canaries.md": (
        "import sys; sys.path.insert(0, 'tests/canaries')\n"
        "from reference_sac import ReferenceSAC as MyAdaptor\n"
    ),
}


def _blocks():
    for page in PAGES:
        text = (ROOT / page).read_text()
        for i, block in enumerate(re.findall(r"```python\n(.*?)```", text, flags=re.S)):
            yield pytest.param(page, block, id=f"{page}#{i}")


def test_every_page_with_examples_has_some():
    assert {page for page, _ in (p.values for p in _blocks())} == set(PAGES)


@pytest.mark.medium
@pytest.mark.parametrize("page, block", _blocks())
def test_the_example_runs_alone(page, block):
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    code = PRELUDE.get(page, "") + block
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert out.returncode == 0, f"{page} block failed:\n{out.stderr[-3000:]}"
