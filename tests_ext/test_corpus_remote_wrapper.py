"""PKG-20261127-184: ``scripts/paperparse-corpus-remote`` (O8a) with a stub ``ssh`` that records its argv and runs
the remote command in ``sh`` against a fake checkout (its ``paperparse-corpus`` prints its argv as JSON)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "scripts" / "paperparse-corpus-remote"
HOSTILE = "it's \"quoted\"; rm -rf / $(touch PWNED) `touch PWNED2` $HOME\nsecond line \\ end * ?"


@pytest.fixture()
def env(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    fake = repo / "scripts" / "paperparse-corpus"
    fake.write_text("#!/usr/bin/env python3\nimport json, sys\n"
                    "data = sys.stdin.read() if '-' in sys.argv[1:] else None\n"
                    "print(json.dumps({'argv': sys.argv[1:], 'stdin': data}))\n"
                    "sys.exit(int(__import__('os').environ.get('FAKE_EXIT', '0')))\n")
    fake.chmod(0o755)
    serve = repo / "scripts" / "serve-model.sh"
    serve.write_text('#!/bin/sh\nprintf \'[{"profile": "%s", "action": "%s", "index": "%s"}]\\n\' "$1" "$2" "$PP_INDEX"\n')
    serve.chmod(0o755)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "ssh-argv.json"
    stub = bindir / "ssh"
    stub.write_text(f"""#!/usr/bin/env python3
import json, os, subprocess, sys
json.dump(sys.argv[1:], open({str(log)!r}, "w"))
if os.environ.get("STUB_SSH_FAIL"):
    sys.stderr.write("ssh: connect to host: Connection refused\\n")
    sys.exit(255)
cmd = sys.argv[-1]
sys.exit(subprocess.run(["sh", "-c", cmd], cwd={str(tmp_path)!r}).returncode)
""")
    stub.chmod(0o755)
    e = {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path), "PAPERPARSE_REMOTE": "user@server",
         "PAPERPARSE_REMOTE_REPO": str(repo), "PAPERPARSE_REMOTE_CORPUS": str(tmp_path / "full index"),
         "XDG_RUNTIME_DIR": str(tmp_path / "run")}
    return {"env": e, "log": log, "tmp": tmp_path, "repo": repo}


def _run(env, *args, extra=None, stdin=None):
    e = {**env["env"], **(extra or {})}
    return subprocess.run(["bash", str(WRAPPER), *args], capture_output=True, text=True, env=e, input=stdin,
                          timeout=60)


def test_bash_syntax_and_shellcheck():
    assert subprocess.run(["bash", "-n", str(WRAPPER)]).returncode == 0
    assert os.access(WRAPPER, os.X_OK)
    if shutil.which("shellcheck"):
        assert subprocess.run(["shellcheck", str(WRAPPER)]).returncode == 0


def test_hostile_query_arrives_as_one_argument_and_nothing_runs(env):
    r = _run(env, "search", HOSTILE, "--target", "paper", "-k", "5")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["argv"] == ["--corpus", env["env"]["PAPERPARSE_REMOTE_CORPUS"], "search", HOSTILE, "--target",
                           "paper", "-k", "5"]
    assert not (env["tmp"] / "PWNED").exists() and not (env["tmp"] / "PWNED2").exists()
    argv = json.loads(env["log"].read_text())
    assert argv[:2] == ["-o", "BatchMode=yes"] and "ControlMaster=auto" in argv and "ControlPersist=10m" in argv
    assert any(a.startswith("ControlPath=") and a.endswith("/pp-%C") for a in argv)
    assert argv[-3:-1] == ["user@server", "--"]


def test_stdin_stdout_and_exit_code_pass_through(env):
    r = _run(env, "search", "q", "--json", "-", stdin='{"x": 1}', extra={"FAKE_EXIT": "3"})
    assert r.returncode == 3 and json.loads(r.stdout)["stdin"] == '{"x": 1}'


@pytest.mark.parametrize("args,what", [(["add", "paper/"], "add"), (["rebuild"], "rebuild"), (["embed"], "embed"),
                                       (["index", "x.json"], "index"), (["spend"], "spend"),
                                       (["session", "start"], "session"),
                                       (["search", "q", "--corpus", "/etc"], "--corpus"),
                                       (["search", "q", "--corpus=/etc"], "--corpus"),
                                       (["search", "q", "--corp", "/etc"], "--corp"),
                                       (["search", "q", "--db", "/x.sqlite"], "--db"),
                                       (["--corpus", "/etc", "search", "q"], "--corpus")])
def test_refused_before_ssh(env, args, what):
    r = _run(env, *args)
    assert r.returncode == 2 and not env["log"].exists()
    err = json.loads(r.stdout)["error"]
    assert err["code"] == "usage" and what in err["message"]


@pytest.mark.parametrize("var", ["PAPERPARSE_REMOTE", "PAPERPARSE_REMOTE_REPO", "PAPERPARSE_REMOTE_CORPUS"])
def test_unset_variable_exits_2_naming_it(env, var):
    e = dict(env["env"])
    del e[var]
    r = subprocess.run(["bash", str(WRAPPER), "search", "q"], capture_output=True, text=True, env=e)
    assert r.returncode == 2 and var in json.loads(r.stdout)["error"]["message"] and not env["log"].exists()


def test_option_like_remote_is_refused(env):
    r = _run(env, "search", "q", extra={"PAPERPARSE_REMOTE": "-oProxyCommand=touch x"})
    assert r.returncode == 2 and not env["log"].exists()


def test_failing_ssh_is_remote_unreachable_exit_5(env):
    r = _run(env, "search", "q", extra={"STUB_SSH_FAIL": "1"})
    assert r.returncode == 5 and json.loads(r.stdout)["error"]["code"] == "remote_unreachable"
    assert "user@server" not in r.stdout


def test_serve_status_runs_the_query_profile_status(env):
    r = _run(env, "serve-status")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [{"profile": "query", "action": "status",
                                     "index": env["env"]["PAPERPARSE_REMOTE_CORPUS"]}]


def test_help_needs_no_settings_and_no_ssh(tmp_path):
    r = subprocess.run(["bash", str(WRAPPER), "--help"], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 0 and "PAPERPARSE_REMOTE_CORPUS" in r.stdout


def test_session_remote_through_the_wrapper_keeps_argv(env, tmp_path, monkeypatch):
    """The session layer's ``--remote`` calls the wrapper with an argv list; it reaches the server unchanged."""
    from paperparse_ext.corpus import session_cli
    for k, v in env["env"].items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv(session_cli.ENV_WRAPPER, str(WRAPPER))
    obj = session_cli._backend(["search", HOSTILE, "-k", "3"], tmp_path, True)
    assert obj["argv"][2:] == ["search", HOSTILE, "-k", "3"]
