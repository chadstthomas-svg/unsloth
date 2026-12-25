"""Exact audit snapshots must constrain the real scanner, not runtime compatibility."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from packaging.requirements import Requirement

from scripts import scan_packages as sp
from tests.security.test_scan_packages import _audited_requirements, _supported_python_versions

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "scripts" / "scan_packages_audit_snapshots.json"
PAYLOAD = b"offline test wheel bytes"
LOCKS = {"transformers": {"version": "5.5.4", "wheel_sha256": hashlib.sha256(PAYLOAD).hexdigest()}}


def _proc(rc = 0, stderr = ""):
    return SimpleNamespace(returncode = rc, stderr = stderr)


def _assert_constraint(env):
    path = Path(env["PIP_CONSTRAINT"])
    assert path.read_text() == "transformers==5.5.4\n"
    assert env["PIP_INDEX_URL"] == "https://pypi.org/simple"
    assert env["PIP_EXTRA_INDEX_URL"] == ""
    return path


def _wheel(
    dest,
    name = "transformers",
    version = "5.5.4",
    payload = PAYLOAD,
):
    path = Path(dest) / f"{name}-{version}-py3-none-any.whl"
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(payload)
    return path


@pytest.mark.parametrize("with_deps", [True, False])
def test_snapshot_applies_to_bulk_and_no_deps(tmp_path, monkeypatch, with_deps):
    monkeypatch.setenv("PIP_CONSTRAINT", "/untrusted/environment/constraint")
    calls = []

    def run(cmd, *, env, **kwargs):
        calls.append(_assert_constraint(env))
        assert "transformers==5.5.4" in cmd
        assert "transformers>=4.50,<6" not in cmd
        _wheel(cmd[cmd.index("--dest") + 1])
        return _proc()

    monkeypatch.setattr(sp.subprocess, "run", run)
    result, errors = sp.download_packages(
        ["transformers>=4.50,<6"], str(tmp_path), with_deps = with_deps, audit_locks = LOCKS
    )
    assert len(result) == 1 and not errors
    assert len(calls) == 1 and not calls[0].exists()


@pytest.mark.parametrize("dep", ["transformers>=4.50,<6", "transformers>=6"])
def test_snapshot_fallback_constrains_root_and_metadata_dependency(tmp_path, monkeypatch, dep):
    calls = []

    def run(cmd, *, env, **kwargs):
        _assert_constraint(env)
        calls.append(cmd)
        spec = cmd[-1]
        dest = cmd[cmd.index("--dest") + 1]
        if spec == "root==1.0" and "--no-deps" in cmd:
            _wheel(dest, "root", "1.0", b"root archive")
            return _proc()
        if spec == "transformers==5.5.4":
            _wheel(dest)
            return _proc()
        # bulk plus per-root dependency solve genuinely fail.
        return _proc(1, "ResolutionImpossible")

    def metadata(name, version = None):
        return {
            "info": {"requires_dist": [dep] if name == "root" else []},
            "releases": {"1.0": [{"packagetype": "bdist_wheel"}]},
            "urls": [{"packagetype": "bdist_wheel"}],
        }

    monkeypatch.setattr(sp.subprocess, "run", run)
    monkeypatch.setattr(sp, "_pypi_json", metadata)
    results, errors = sp.download_packages(
        ["root==1.0"], str(tmp_path), with_deps = True, audit_locks = LOCKS
    )
    assert any("--no-deps" in cmd for cmd in calls)
    picked = [cmd for cmd in calls if cmd[-1].startswith("transformers")]
    if dep == "transformers>=6":
        assert not picked
        assert errors and "audit snapshot conflict" in errors[0]
        assert len(results) == 1  # root remains available for scanning.
    else:
        assert len(picked) == 1 and picked[0][-1] == "transformers==5.5.4"
        assert not errors and len(results) == 2


@pytest.mark.parametrize(
    "version,payload,error",
    [
        ("5.6.0", PAYLOAD, "unexpected archive"),
        ("5.5.4", b"changed bytes", "wheel digest mismatch"),
    ],
)
def test_unexpected_snapshot_archive_is_retained_and_fails(
    tmp_path, monkeypatch, version, payload, error
):
    def run(cmd, **kwargs):
        _wheel(cmd[cmd.index("--dest") + 1], version = version, payload = payload)
        return _proc()

    monkeypatch.setattr(sp.subprocess, "run", run)
    results, errors = sp.download_packages(
        ["transformers"], str(tmp_path), with_deps = True, audit_locks = LOCKS
    )
    assert len(results) == 1, "unexpected artifacts must still be scanned"
    assert any(error in message for message in errors)


def test_audited_root_missing_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(sp.subprocess, "run", lambda *args, **kwargs: _proc())
    result, errors = sp.download_packages(
        ["transformers"], str(tmp_path), with_deps = True, audit_locks = LOCKS
    )
    assert not result
    assert errors and "root missing" in errors[0]


def test_snapshot_conflicting_direct_requirement_fails_closed(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("incompatible snapshot must not invoke pip")

    monkeypatch.setattr(sp.subprocess, "run", fail)
    result, errors = sp.download_packages(
        ["transformers>=6"], str(tmp_path), with_deps = True, audit_locks = LOCKS
    )
    assert not result
    assert errors and "audit snapshot conflict" in errors[0]


@pytest.mark.parametrize("mutation", ["wildcard", "bad-digest", "missing-python", "bad-package"])
def test_snapshot_manifest_rejects_invalid_entries(tmp_path, mutation):
    doc = json.loads(MANIFEST.read_text())
    versions = doc["profiles"]["studio"]["3.12"]
    if mutation == "wildcard":
        versions["transformers"] = "5.*"
    elif mutation == "bad-digest":
        doc["artifacts"]["transformers"]["5.5.4"]["wheel_sha256"] = "not-a-digest"
    elif mutation == "missing-python":
        del doc["profiles"]["studio"]["3.12"]
    else:
        versions["transformers\n--index-url"] = versions.pop("transformers")
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(doc))
    with pytest.raises((KeyError, ValueError)):
        sp._audit_snapshot("studio-pinned", "3.12", path = path)


def test_snapshot_workflow_and_runtime_agree():
    """Verify generated resolver locks cover all supported Python and real workflow shards.

    A snapshot does not turn the runtime range into an exemption for arbitrary packages:
    its version is selected by the scanner from this manifest and the wheel digest is
    enforced against downloaded bytes. Every snapshot must be admitted by applicable
    runtime declarations; the separate external reviewed artifact is explicitly scanned.
    """
    doc = json.loads(MANIFEST.read_text())
    workflow = yaml.safe_load((ROOT / ".github/workflows/security-audit.yml").read_text())
    # Update-time audit decisions are themselves gated, not only the scanner code.
    assert "scripts/scan_packages_audit_snapshots.json" in workflow[True]["pull_request"]["paths"]
    job = workflow["jobs"]["pip-scan-packages"]
    matrix = {item["id"]: item for item in job["strategy"]["matrix"]["shard"]}
    original = {
        "hf-stack": "unsloth-deps no-torch-runtime",
        "studio": "studio overrides extras-no-deps audio-torch210",
        "extras": "extras",
        "audio-torch290": "audio-torch290",
        "audio-torch280": "audio-torch280",
    }
    assert set(matrix) == set(doc["shards"]) | set(original)
    for name, files in original.items():
        assert matrix[name] == {"name": f"pip scan-packages :: {name}", "id": name, "files": files}
    for name in doc["shards"]:
        assert matrix[name]["snapshot"] == name
    assert matrix["hf-stack-pinned"]["files"] == original["hf-stack"]
    assert matrix["studio-pinned"]["files"] == original["studio"]
    step = next(
        x for x in job["steps"] if x.get("name") == "Scan declared + transitive Python deps"
    )
    assert step["env"]["AUDIT_SNAPSHOT"] == "${{ matrix.shard.snapshot }}"
    assert step["env"]["REVIEWED_SPEC"] == "${{ matrix.shard.package }}"
    assert step["env"]["SCAN_ENFORCE"] == "1"
    assert '--audit-snapshot "$AUDIT_SNAPSHOT"' in step["run"]
    assert 'REQ_ARGS+=( "$REVIEWED_SPEC" )' in step["run"]
    pythons = _supported_python_versions(ROOT)
    setup = next(x for x in job["steps"] if x.get("uses", "").startswith("actions/setup-python"))
    reviewed_python = setup["with"]["python-version"]
    baseline = json.loads((ROOT / "scripts/scan_packages_baseline.json").read_text())
    pinned = {sp._norm_pkg(x["package"]) for x in baseline["entries"] if x.get("file_sha256")}
    assert set(doc["artifacts"]) <= pinned
    direct = [(source, Requirement(spec)) for source, spec in _audited_requirements(ROOT)]
    for shard, profile in doc["shards"].items():
        assert profile == (
            "reviewed"
            if shard == "transformers-reviewed"
            else "studio"
            if shard == "studio-pinned"
            else "core"
        )
        if profile == "reviewed":
            locks = sp._audit_snapshot(shard, reviewed_python)
            package, lock = next(iter(locks.items()))
            version = lock["version"]
            assert len(locks) == 1
            assert matrix[shard]["package"] == f"{package}=={version}"
            assert matrix[shard]["files"] == ""
            artifact = doc["artifacts"][package][version]
            assert any(
                entry["package"] == package
                and entry["file"] == artifact["reviewed_file"]
                and entry.get("file_sha256") == artifact["file_sha256"]
                for entry in baseline["entries"]
            )
            continue
        for python in pythons:
            locks = sp._audit_snapshot(shard, python)
            assert locks.keys() == doc["artifacts"].keys()
            for package, lock in locks.items():
                declarations = [
                    req
                    for source, req in direct
                    if sp._norm_pkg(req.name) == package
                    and ((source == "pyproject.toml") == (profile == "core"))
                    and (req.marker is None or req.marker.evaluate({"python_version": python}))
                ]
                assert declarations, (shard, python, package)
                assert all(
                    req.specifier.contains(lock["version"], prereleases = True)
                    for req in declarations
                )


def test_locked_marker_dedup_selects_active_python(tmp_path, monkeypatch):
    reqs = tmp_path / "requirements.txt"
    reqs.write_text(
        'transformers==99.0; python_version >= "99.0"\n'
        'transformers==5.5.4; python_version < "99.0"\n'
    )
    monkeypatch.setattr(sp, "_audit_snapshot", lambda *args: LOCKS)
    monkeypatch.setattr(
        sys, "argv", ["scan_packages.py", "--audit-snapshot", "studio-pinned", "-r", str(reqs)]
    )

    def download(specs, dest, **kwargs):
        assert specs == ["transformers==5.5.4"]
        assert kwargs["audit_locks"] == LOCKS
        return [], []

    monkeypatch.setattr(sp, "download_packages", download)
    assert sp.main() == 0


@pytest.mark.parametrize("scanner_rc", [0, 1, 2])
def test_workflow_invocations_preserve_original_shards_and_failure(tmp_path, scanner_rc):
    """Run the actual workflow shell with a substitute scanner that records argv."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/security-audit.yml").read_text())
    job = workflow["jobs"]["pip-scan-packages"]
    step = next(
        x for x in job["steps"] if x.get("name") == "Scan declared + transitive Python deps"
    )
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "scan_packages.py").write_text(
        "import json, os, sys\n"
        "open('argv.json','w').write(json.dumps(sys.argv[1:]))\n"
        "raise SystemExit(int(os.environ['MOCK_RC']))\n"
    )
    audit_reqs = tmp_path / "audit-reqs"
    audit_reqs.mkdir()
    for shard in job["strategy"]["matrix"]["shard"]:
        files = shard["files"].split()
        for name in files:
            (audit_reqs / (name + ".txt")).write_text("packaging==26.3\n")
        snippet = step["run"].replace("${{ matrix.shard.id }}", shard["id"])
        env = dict(os.environ)
        env.update(
            SHARD_FILES = shard["files"],
            AUDIT_SNAPSHOT = shard.get("snapshot", ""),
            REVIEWED_SPEC = shard.get("package", ""),
            SCAN_ENFORCE = step["env"]["SCAN_ENFORCE"],
            GITHUB_STEP_SUMMARY = str(tmp_path / "summary.txt"),
            MOCK_RC = str(scanner_rc),
        )
        proc = subprocess.run(
            ["bash", "-e", "-o", "pipefail", "-c", snippet],
            cwd = tmp_path,
            env = env,
            capture_output = True,
            text = True,
            timeout = 30,
        )
        assert proc.returncode == scanner_rc, proc.stdout + proc.stderr
        expected = ["--with-deps"]
        if shard.get("snapshot"):
            expected.extend(["--audit-snapshot", shard["snapshot"]])
        for name in files:
            expected.extend(["-r", f"audit-reqs/{name}.txt"])
        if shard.get("package"):
            expected.append(shard["package"])
        assert json.loads((tmp_path / "argv.json").read_text()) == expected


def test_locked_direct_sdist_fallback_cannot_bypass_wheel_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(sp.subprocess, "run", lambda *a, **k: _proc(1, "no binary"))
    monkeypatch.setattr(
        sp,
        "_pypi_json",
        lambda *a, **k: {
            "info": {"requires_dist": []},
            "releases": {"5.5.4": [{"packagetype": "sdist"}]},
            "urls": [{"packagetype": "sdist"}],
        },
    )
    calls = []

    def fetch(name, version, dest, **kw):
        calls.append((name, version))
        path = Path(dest) / f"{name}-{version}.tar.gz"
        path.write_bytes(PAYLOAD)
        return str(path), None

    monkeypatch.setattr(sp, "_download_sdist_direct", fetch)
    result, errors = sp.download_packages(
        ["transformers>=4.5,<6"], str(tmp_path), with_deps = True, audit_locks = LOCKS
    )
    assert calls == [("transformers", "5.5.4")]
    assert len(result) == 1
    assert errors and "unexpected archive" in errors[0]


def test_snapshot_cannot_report_clean_with_no_active_requirements(tmp_path, monkeypatch):
    reqs = tmp_path / "requirements.txt"
    reqs.write_text('transformers==5.5.4; python_version >= "99"\n')
    monkeypatch.setattr(sp, "_audit_snapshot", lambda *args: LOCKS)
    monkeypatch.setattr(
        sys, "argv", ["scan_packages.py", "--audit-snapshot", "studio-pinned", "-r", str(reqs)]
    )
    monkeypatch.setattr(
        sp, "download_packages", lambda *args, **kwargs: pytest.fail("must fail closed")
    )
    assert sp.main() == 2
