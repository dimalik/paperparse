"""PKG-20261127-185: ``docs/RUNBOOK-h100-index-85k.md`` against the built tools (``index.runbook_check``): every
command parses with the real parsers, the operator rules hold (no /home path, user, host, key, parsing environment,
loose model name, written-out vLLM version), every block has Takes / Writes / Check / If it fails, the preflight step
is there, no conditional about the machine's resources, and every script answers ``--help``."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from paperparse_ext.index import runbook_check as RC

ROOT = Path(__file__).resolve().parents[1]
RUNBOOK = ROOT / "docs" / "RUNBOOK-h100-index-85k.md"
HOME = "/" + "home" + "/"          # spelled out so this file names no machine path
OLD_VLLM = "0.1" + "7.0"           # the parsing environment's vLLM version
PARSE_ENV = "env-" + "chandra"


@pytest.fixture(scope="module")
def report():
    return RC.check_runbook(RUNBOOK)


def test_every_command_parses_and_follows_the_rules(report):
    assert report["errors"] == []
    assert report["bash_blocks"] >= 40 and report["tool_commands"] >= 120
    assert report["hosted_usd"] + report["bakeoff_usd"] <= RC.HOSTED_CEILING_USD


def test_every_bash_block_has_the_four_lines():
    text = RUNBOOK.read_text()
    n = sum(1 for b in RC.blocks(text) if b["lang"] == "bash")
    for f in RC.FOUR:
        assert sum(1 for ln in text.splitlines() if ln.startswith(f)) == n, f


def test_the_vllm_install_reads_the_lock_and_the_preflight_step_is_there():
    text = RUNBOOK.read_text()
    installs = [ln for ln in text.splitlines() if "pip install" in ln and "vllm==" in ln]
    assert installs and all("serve/vllm.lock" in ln for ln in installs)
    assert "scripts/paperparse-index preflight --index $PP_INDEX" in text
    assert OLD_VLLM not in text and PARSE_ENV not in text and "chandra-up" not in text


def test_every_script_answers_help(report):
    assert RC.help_checks(report["scripts"]) == []


def test_the_rehearsal_script_is_valid_bash_and_has_help():
    r = subprocess.run(["bash", "-n", str(ROOT / "scripts" / "index-rehearsal.sh")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run(["bash", str(ROOT / "scripts" / "index-rehearsal.sh"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "PP_REHEARSAL_PARSES" in r.stdout


def _one(cmd: str, section: str = "3"):
    cs = RC.split_commands(cmd)
    assert len(cs) == 1, cs
    return RC.check_command(cs[0], section)[1]


@pytest.mark.parametrize("cmd,needle", [
    ("scripts/paperparse-index run embed --index $PP_INDEX --modle x", "unrecognized"),
    ("scripts/paperparse-index run nosuchstage --index $PP_INDEX", "no such stage"),
    ("scripts/paperparse-index run bench --index $PP_INDEX --steps 1-12", "--steps"),
    ("scripts/paperparse-index plan --index $PP_INDEX --what", "unrecognized"),
    ("scripts/paperparse-index init --index $PP_INDEX --config configs/nope.json --parsed $PP_PARSED", "no such file"),
    ("scripts/paperparse-findbench sweep run --index $PP_INDEX --where X", "invalid choice"),
    ("scripts/paperparse-corpus --corpus $PP_INDEX search q --target pages", "invalid choice"),
    ("scripts/serve-model.sh embed-qwen3-16b start", "unknown profile"),
    ("scripts/serve-model.sh llm-laptop-gguf start", "laptop-only"),
    ("$PP_VLLM/bin/hf download Qwen/Qwen3-Embedding-4B --revision main --local-dir $PP_MODELS/Qwen3-Embedding-4B",
     "--revision"),
    ("$PP_VLLM/bin/pip install vllm==0.34.0", "serve/vllm.lock"),
    (f"scripts/paperparse-index run lex --index {HOME}someone/idx", "home directories"),
    ("scripts/paperparse-index run lex --index $PP_INDEX --force", "--force"),
    (f"ls $PP_REPO/../{PARSE_ENV}", "parsing environment"),
    ("export OPENROUTER_API_KEY=sk-or-v1-abcdefabcdef", "key"),
    ("for m in a b; do scripts/paperparse-index status --index $PP_INDEX; done", "loop"),
    ("scripts/paperparse-corpus-remote search q --corpus /etc", "--corpus"),
])
def test_bad_commands_are_reported(cmd, needle):
    err = _one(cmd) if not cmd.startswith("for ") else RC.check_command(RC.split_commands(cmd)[0], "3")[1]
    assert err and needle in err, err


def test_model_names_only_where_allowed():
    assert _one("scripts/paperparse-index run embed --index $PP_INDEX --model qwen3-embedding-4b", "3") is None
    assert "model name" in _one("scripts/paperparse-index run embed --index $PP_INDEX --model qwen3-embedding-4b", "5")
    assert _one("scripts/paperparse-index run embed --index $PP_INDEX --model $PP_EMBEDDER", "5") is None
    assert "model name" in _one("scripts/paperparse-corpus --corpus $PP_INDEX search Qwen/Qwen3-Embedding-4B", "3")
    assert _one("scripts/serve-model.sh embed-qwen3-4b start", "5") is None


def test_missing_four_lines_hedges_and_caps_are_caught(tmp_path):
    rb = tmp_path / "rb.md"
    rb.write_text("## 3. X\n\n```bash\nscripts/paperparse-index preflight --index $PP_INDEX\n```\n"
                  "**Takes:** s.\n**Writes:** n.\n**Check:** ok.\n\n"
                  "If the server has no internet, copy the cache.\n\n"
                  "```bash\nscripts/paperparse-index run embed --index $PP_INDEX --model "
                  "openai/text-embedding-3-large@1024 --max-usd 60\n```\n"
                  "**Takes:** s.\n**Writes:** n.\n**Check:** ok.\n**If it fails:** stop.\n")
    errs = RC.check_runbook(rb)["errors"]
    assert any("not followed by" in e for e in errs)
    assert any("resources" in e for e in errs)
    assert any("hosted caps add up" in e for e in errs)


def test_subshell_tool_commands_are_checked():
    cs = RC.split_commands('eval "$(scripts/paperparse-index plan --index $PP_INDEX --vars)"')
    assert cs[0]["inner"] == ["scripts/paperparse-index plan --index $PP_INDEX --vars"]
    inner = RC.split_commands(cs[0]["inner"][0])[0]
    assert RC.check_command(inner, "5") == ("paperparse-index", None)


def test_visit_two_names_no_model():
    text = RUNBOOK.read_text()
    visit2 = text.split("## 5.", 1)[1].split("## 8.", 1)[0]
    names = RC._model_names()
    for b in RC.blocks("## 5. x\n" + visit2):
        for c in RC.split_commands(b["body"]):
            assert not any(t in names or t.split("@")[0] in names for t in c["argv"]), c["raw"]
    assert re.search(r"eval \"\$\(scripts/paperparse-index plan --index \$PP_INDEX --vars\)\"", visit2)
