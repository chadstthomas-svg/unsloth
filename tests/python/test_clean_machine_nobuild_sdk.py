# SPDX-License-Identifier: AGPL-3.0-only
"""The reviewed pure-Python SDK exception must not permit unreviewed builds."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = _ROOT / ".github" / "scripts"
_REVIEWED = "   Building claude-agent-sdk==0.2.178\n"


@pytest.mark.parametrize("guard", ["bash", "powershell"])
@pytest.mark.parametrize(
    "log,expected",
    [
        (_REVIEWED, 0),
        ("\x1b[36m" + _REVIEWED.rstrip("\n") + "\x1b[0m\r\n", 0),
        ("Building CLAUDE_AGENT_SDK==0.2.178\n", 0),
        ("Building claude-agent-sdk==0.2.179\n", 1),
        ("Building claude-agent-sdk==0.2.178.post1\n", 1),
        ("Building wheel for claude-agent-sdk (pyproject.toml)\n", 1),
        ("Building claude-agent-sdk @ https://example.invalid/sdk.tar.gz\n", 1),
        (_REVIEWED + "Building claude-agent-sdk==0.2.179\n", 1),
        (_REVIEWED + "Building numpy==2.4.0\n", 1),
        (_REVIEWED + "error: command 'clang' failed\n", 1),
        (_REVIEWED + "cargo: not found\n", 1),
        ("Building openai-whisper==20250625\n", 0),
    ],
)
def test_reviewed_sdk_build_is_narrow_and_does_not_mask_other_failures(tmp_path, guard, log, expected):
    log_path = tmp_path / "install.log"
    log_path.write_bytes(log.encode())
    env = dict(os.environ)
    env.pop("UNSLOTH_ALLOW_SDIST", None)
    if guard == "bash":
        executable = shutil.which("bash")
        if not executable:
            pytest.skip("bash is not installed")
        env["INSTALL_LOG"] = str(log_path)
        cmd = [executable, str(_SCRIPTS / "clean-machine-assert.sh"), "nobuild"]
    else:
        executable = shutil.which("pwsh") or shutil.which("powershell")
        if not executable:
            pytest.skip("PowerShell is not installed")
        cmd = [
            executable,
            "-NoLogo",
            "-NoProfile",
            "-File",
            str(_SCRIPTS / "assert-nobuild.ps1"),
            "-LogPath",
            str(log_path),
        ]
    run = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert run.returncode == expected, run.stdout + run.stderr
