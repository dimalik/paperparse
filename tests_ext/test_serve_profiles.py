"""PKG-173: ``scripts/serve-model.sh``, ``serve/profiles.json``, ``serve/vllm.lock`` — variables,
version guard (stub vllm), status, composite profile, no machine paths. No GPU, no network."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "serve-model.sh"
PROFILES = REPO / "serve" / "profiles.json"
LOCK = REPO / "serve" / "vllm.lock"
NEW_FILES = [SCRIPT, PROFILES, LOCK, REPO / "src/paperparse_ext/corpus/models.py",
             REPO / "src/paperparse_ext/corpus/vecstore.py", REPO / "src/paperparse_ext/index/stage_embed.py",
             REPO / "src/paperparse_ext/index/refvec.py"]


def _run(*args, env=None, timeout=60):
    e = {k: v for k, v in os.environ.items() if not k.startswith("PP_") and k != "PAPERPARSE_SERVE_DIR"}
    e.update(env or {})
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, env=e, timeout=timeout)


def _stub_vllm(tmp_path: Path, version: str) -> Path:
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    exe = venv / "bin" / "vllm"
    exe.write_text(f"#!/usr/bin/env bash\nif [ \"$1\" = --version ]; then echo 'INFO noise'; echo {version}; "
                   f"exit 0; fi\nexit 9\n")
    exe.chmod(0o755)
    return venv


def test_lock_and_profiles():
    lock = json.loads(LOCK.read_text())
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.post\d+)?", lock["vllm"]) and lock["python"] == "3.12"
    assert lock["installed_with"] == f"pip install vllm=={lock['vllm']}"
    assert lock["verified"]["embed-qwen3-0.6b"]["args"] and lock["verified"]["embed-qwen3-0.6b"]["date"]
    prof = json.loads(PROFILES.read_text())["profiles"]
    assert {"embed-qwen3-0.6b", "embed-qwen3-4b", "embed-qwen3-8b", "query"} <= set(prof)
    from paperparse_ext.corpus import models
    for name in ("embed-qwen3-0.6b", "embed-qwen3-4b", "embed-qwen3-8b"):
        p = prof[name]
        assert {"hf_id", "revision", "dir", "role", "port_base", "mem_fraction", "args", "health"} <= set(p)
        assert re.fullmatch(r"[0-9a-f]{40}", p["revision"]) and p["role"] == "embed"
        s = models.spec(p["model_id"])
        assert s.serve_profile == name and s.api_model == p["served_model_name"] == p["hf_id"]
    assert lock["verified"]["embed-qwen3-0.6b"]["args"] == prof["embed-qwen3-0.6b"]["args"]
    assert prof["query"]["role"] == "composite"


def test_no_machine_paths_or_old_vllm_in_new_files():
    for f in NEW_FILES:
        text = f.read_text()
        assert "/home/" not in text, f
        assert "0.17.0" not in text and "env-chandra" not in text and "chandra-up" not in text, f


def test_bash_syntax_and_shellcheck():
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    if shutil.which("shellcheck"):
        assert subprocess.run(["shellcheck", str(SCRIPT)], capture_output=True).returncode == 0


def test_usage_and_unset_variables(tmp_path):
    r = _run()
    assert r.returncode == 2 and "usage" in r.stderr
    r = _run("embed-qwen3-0.6b", "status")
    assert r.returncode == 2 and "PP_INDEX is not set" in r.stderr
    r = _run("no-such-profile", "status", env={"PAPERPARSE_SERVE_DIR": str(tmp_path)})
    assert r.returncode == 2 and "unknown profile" in r.stderr
    r = _run("embed-qwen3-0.6b", "start", env={"PP_INDEX": str(tmp_path)})
    assert r.returncode == 2 and "PP_VLLM is not set" in r.stderr
    venv = _stub_vllm(tmp_path, json.loads(LOCK.read_text())["vllm"])
    r = _run("embed-qwen3-0.6b", "start", env={"PP_INDEX": str(tmp_path), "PP_VLLM": str(venv)})
    assert r.returncode == 2 and "PP_MODELS is not set" in r.stderr
    r = _run("embed-qwen3-0.6b", "start", env={"PP_INDEX": str(tmp_path), "PP_VLLM": str(venv),
                                               "PP_MODELS": str(tmp_path)})
    assert r.returncode == 2 and "PP_GPUS is not set" in r.stderr


def test_version_mismatch_refuses_and_prints_both(tmp_path):
    want = json.loads(LOCK.read_text())["vllm"]
    venv = _stub_vllm(tmp_path, "0.1.2")
    r = _run("embed-qwen3-0.6b", "start", "--gpus", "0",
             env={"PP_INDEX": str(tmp_path), "PP_VLLM": str(venv), "PP_MODELS": str(tmp_path)})
    assert r.returncode == 1 and "version mismatch" in r.stderr and "0.1.2" in r.stderr and want in r.stderr
    assert not (tmp_path / "run").exists()  # nothing started


def test_print_cmd_and_missing_weights(tmp_path):
    want = json.loads(LOCK.read_text())["vllm"]
    venv = _stub_vllm(tmp_path, want)
    env = {"PP_INDEX": str(tmp_path / "idx"), "PP_VLLM": str(venv), "PP_MODELS": str(tmp_path / "w"),
           "PP_GPUS": "0,3", "PP_MEM_FRACTION": "0.25"}
    r = _run("embed-qwen3-0.6b", "start", "--print-cmd", env=env)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.strip().splitlines()
    assert len(lines) == 2 and lines[0].startswith("CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 ")
    assert f"{venv}/bin/vllm serve {tmp_path}/w/Qwen3-Embedding-0.6B --host 127.0.0.1 --port 8100" in lines[0]
    assert "--port 8103" in lines[1] and "--gpu-memory-utilization 0.25 --runner pooling" in lines[1]
    r = _run("embed-qwen3-0.6b", "start", env=env)
    assert r.returncode == 1 and "no weights" in r.stderr and "97b0c614" in r.stderr


def test_status_with_nothing_running_is_an_empty_list(tmp_path):
    for env in ({"PP_INDEX": str(tmp_path)}, {"PAPERPARSE_SERVE_DIR": str(tmp_path)}):
        r = _run("embed-qwen3-0.6b", "status", env=env)
        assert r.returncode == 0 and json.loads(r.stdout) == []


def _starttime(pid: int) -> str:
    return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[19]


def _spawn(cmd: str) -> int:
    """An orphaned process (reaped by init, like a server started with setsid nohup)."""
    return int(subprocess.run(["bash", "-c", f"setsid {cmd} >/dev/null 2>&1 < /dev/null & echo $!"],
                              capture_output=True, text=True).stdout)


def _alive(pid: int) -> bool:
    try:
        st = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[0]
    except OSError:
        return False
    return st != "Z"


def _fake_server(tmp_path: Path, port: int) -> tuple[int, int]:
    """A process whose command line looks like our server (``…vllm serve … --port PORT``) with a
    child in its process group. Returns ``(pid, child pid)``."""
    exe = tmp_path / "bin" / "vllm"
    exe.parent.mkdir(exist_ok=True)
    exe.write_text("#!/usr/bin/env bash\nsleep 60 &\necho $! > \"$(dirname \"$0\")/child-$4\"\nwait\n")
    exe.chmod(0o755)
    pid = _spawn(f"{exe} serve m --port {port}")
    for _ in range(100):
        c = tmp_path / "bin" / f"child-{port}"
        if c.exists() and c.read_text().strip():
            return pid, int(c.read_text())
        import time
        time.sleep(0.05)
    subprocess.run(["kill", "-9", "--", f"-{pid}"], capture_output=True)
    raise AssertionError("fake server did not start")


def test_stop_verifies_identity_and_kills_the_process_group(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    pid, child = _fake_server(tmp_path, 8201)
    try:
        (run_dir / "embed-qwen3-4b-gpu1.pid").write_text(f"{pid} {_starttime(pid)}\n")
        r = _run("embed-qwen3-4b", "status", env={"PP_INDEX": str(tmp_path)})
        assert json.loads(r.stdout) == [{"gpu": 1, "port": 8201, "up": False, "url": "http://127.0.0.1:8201/v1",
                                         "pid": pid}]
        r = _run("embed-qwen3-4b", "stop", env={"PP_INDEX": str(tmp_path)})
        assert r.returncode == 0 and json.loads(r.stdout)["stopped_gpus"] == [1]
        import time
        for _ in range(50):
            if not _alive(pid) and not _alive(child):
                break
            time.sleep(0.1)
        assert not _alive(pid) and not _alive(child)  # the whole group
        assert not (run_dir / "embed-qwen3-4b-gpu1.pid").exists()
    finally:
        for x in (pid, child):
            subprocess.run(["kill", "-9", str(x)], capture_output=True)


@pytest.mark.parametrize("content", ["not-a-pid 123\n", "{pid}\n", "{pid} 1\n", "{pid} {st}\n"])
def test_stop_never_signals_a_process_that_is_not_our_server(tmp_path, content):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    pid = _spawn("sleep 60")  # an unrelated process (its cmdline has no vllm / --port)
    try:
        f = run_dir / "embed-qwen3-0.6b-gpu0.pid"
        f.write_text(content.format(pid=pid, st=_starttime(pid)))
        r = _run("embed-qwen3-0.6b", "stop", env={"PP_INDEX": str(tmp_path)})
        assert r.returncode == 0 and json.loads(r.stdout)["stopped_gpus"] == []
        assert _alive(pid) and not f.exists()
    finally:
        subprocess.run(["kill", "-9", str(pid)], capture_output=True)


def test_stale_start_time_is_not_signalled(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    pid, child = _fake_server(tmp_path, 8100)
    try:
        (run_dir / "embed-qwen3-0.6b-gpu0.pid").write_text(f"{pid} {int(_starttime(pid)) + 1}\n")  # a reused pid
        r = _run("embed-qwen3-0.6b", "stop", env={"PP_INDEX": str(tmp_path)})
        assert json.loads(r.stdout)["stopped_gpus"] == [] and _alive(pid)
        (run_dir / "embed-qwen3-0.6b-gpu0.pid").write_text(f"{pid} {_starttime(pid)}\n")  # wrong port's profile
        r = _run("embed-qwen3-4b", "stop", "--gpus", "0", env={"PP_INDEX": str(tmp_path)})
        assert json.loads(r.stdout)["stopped_gpus"] == [] and _alive(pid)
    finally:
        for x in (pid, child):
            subprocess.run(["kill", "-9", str(x)], capture_output=True)


@pytest.mark.parametrize("gpus", ["0,", "a", "0;rm -rf x", "1,,2", " 0"])
def test_gpu_list_is_validated(tmp_path, gpus):
    r = _run("embed-qwen3-0.6b", "status", "--gpus", gpus, env={"PP_INDEX": str(tmp_path)})
    assert r.returncode == 2 and "bad GPU list" in r.stderr
    r = _run("embed-qwen3-0.6b", "status", env={"PP_INDEX": str(tmp_path), "PP_GPUS": gpus})
    assert r.returncode == 2


def test_print_cmd_is_shell_quoted(tmp_path):
    want = json.loads(LOCK.read_text())["vllm"]
    venv = _stub_vllm(tmp_path / "a b", want)
    r = _run("embed-qwen3-0.6b", "start", "--print-cmd", "--gpus", "0",
             env={"PP_INDEX": str(tmp_path), "PP_VLLM": str(venv), "PP_MODELS": str(tmp_path / "w x")})
    assert r.returncode == 0 and "a\\ b/venv/bin/vllm" in r.stdout and "w\\ x/Qwen3-Embedding-0.6B" in r.stdout


def test_start_warns_on_another_weights_revision(tmp_path):
    want = json.loads(LOCK.read_text())["vllm"]
    venv = _stub_vllm(tmp_path, want)
    w = tmp_path / "w" / "Qwen3-Embedding-4B"  # port 8200: nothing of the laptop listens there
    (w / ".cache" / "huggingface" / "download").mkdir(parents=True)
    (w / "config.json").write_text("{}")
    (w / ".cache" / "huggingface" / "download" / "config.json.metadata").write_text("deadbeef\nx\n")
    r = _run("embed-qwen3-4b", "start", "--gpus", "0",
             env={"PP_INDEX": str(tmp_path / "i"), "PP_VLLM": str(venv), "PP_MODELS": str(tmp_path / "w"),
                  "PP_SERVE_TIMEOUT": "5"})
    assert "WARNING weights" in r.stderr and "deadbeef" in r.stderr
    assert r.returncode == 1  # the stub exits at once: "the server on GPU 0 exited"


def test_query_profile_follows_the_index(tmp_path):
    idx = tmp_path / "idx"
    idx.mkdir()
    r = _run("query", "status", env={"PP_INDEX": str(idx)})  # PKG-179: status reads the pid files, not the index
    assert r.returncode == 0 and json.loads(r.stdout) == []
    r = _run("query", "start", "--print-cmd", "--gpus", "0", env={"PP_INDEX": str(idx)})
    assert r.returncode == 2 and "no embedder named" in r.stderr
    (idx / "index.json").write_text(json.dumps({"embedders": ["qwen3-embedding-4b"]}))
    want = json.loads(LOCK.read_text())["vllm"]
    venv = _stub_vllm(tmp_path, want)
    r = _run("query", "start", "--print-cmd", "--gpus", "0",
             env={"PP_INDEX": str(idx), "PP_VLLM": str(venv), "PP_MODELS": str(tmp_path)})
    assert r.returncode == 0 and "Qwen3-Embedding-4B --host 127.0.0.1 --port 8200" in r.stdout
    (idx / "release.json").write_text(json.dumps({"defaults": {"embedder": "qwen3-embedding-0.6b"}}))
    r = _run("query", "start", "--print-cmd", "--gpus", "0",
             env={"PP_INDEX": str(idx), "PP_VLLM": str(venv), "PP_MODELS": str(tmp_path)})
    assert "Qwen3-Embedding-0.6B" in r.stdout
    r = _run("query", "status", env={"PP_INDEX": str(idx)})
    assert r.returncode == 0 and json.loads(r.stdout) == []


def test_serve_status_from_python(tmp_path, monkeypatch):
    from paperparse_ext.corpus import embed as embed_mod
    from paperparse_ext.corpus.embed import local_endpoints, serve_status
    monkeypatch.setenv("PAPERPARSE_SERVE_DIR", str(tmp_path))
    assert serve_status("embed-qwen3-0.6b") == [] and local_endpoints("embed-qwen3-0.6b") == []
    monkeypatch.delenv("PAPERPARSE_SERVE_DIR")
    assert serve_status("embed-qwen3-0.6b") == []  # the script fails (no variable): nothing
    seen = {}

    def spy(args, **kw):
        seen.update(kw["env"])
        return subprocess.CompletedProcess(args, 0, "[]", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret")
    monkeypatch.setattr(embed_mod.subprocess, "run", spy)
    assert serve_status("embed-qwen3-0.6b", index=str(tmp_path)) == []
    assert seen["PP_INDEX"] == str(tmp_path) and "OPENROUTER_API_KEY" not in seen


def test_preflight_checks_the_vllm_version(tmp_path, monkeypatch):
    from index_helpers import clean_tree, init, run
    idx = tmp_path / "idx"
    init(idx, clean_tree(tmp_path, 1))
    rc, out, _ = run("preflight", "--index", idx)
    c = {x["name"]: x for x in out["checks"]}["vllm"]
    assert c["ok"] and not c["required"] and "PP_VLLM not set" in c["detail"]
    monkeypatch.setenv("PP_VLLM", str(_stub_vllm(tmp_path, "0.1.2")))
    rc, out, _ = run("preflight", "--index", idx)
    c = {x["name"]: x for x in out["checks"]}["vllm"]
    assert rc == 2 and "vllm" in out["failed"] and "0.1.2" in c["detail"]


def test_cmdline_read_error_is_silent(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "embed-qwen3-0.6b-gpu0.pid").write_text("999999999 5\n")  # no such process
    r = _run("embed-qwen3-0.6b", "status", env={"PP_INDEX": str(tmp_path)})
    assert r.returncode == 0 and json.loads(r.stdout) == [] and r.stderr == ""
