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
    assert "--fast (default)" in r.stdout and "--full" in r.stdout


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


def test_hosted_arms_and_unprefixed_starts_are_refused_in_the_operators_part():
    rb = "## 3. X\n```bash\n{}\n```\n**Takes:** s.\n**Writes:** n.\n**Check:** ok.\n**If it fails:** stop.\n"
    for cmd, needle in (
            ("scripts/paperparse-index run embed --index $PP_INDEX --model openai/text-embedding-3-small@1024 "
             "--max-usd 4", "hosted"),
            ("scripts/paperparse-findbench sweep plan --index $PP_INDEX --where S --allow-hosted --max-usd 56", "hosted"),
            ("scripts/serve-model.sh embed-qwen3-4b start", "PP_GPUS")):
        errs = [e for e in RC.check_runbook_text(rb.format(cmd))["errors"] if "preflight" not in e]
        assert any(needle in e for e in errs), (cmd, errs)
    ok = RC.check_runbook_text(rb.format("PP_GPUS=1 scripts/serve-model.sh embed-qwen3-4b start"))["errors"]
    assert not [e for e in ok if "PP_GPUS" in e]


def test_variables_are_defined_before_use_and_the_order_is_checked():
    rb = ("## 3. X\n```bash\nscripts/paperparse-index run lex --index $PP_NOWHERE\n"
          "scripts/paperparse-index run bench --index $PP_INDEX --steps 10 --rerank-profile rerank-qwen3-4b\n```\n"
          "**Takes:** s.\n**Writes:** n.\n**Check:** ok.\n**If it fails:** stop.\n")
    errs = RC.check_runbook_text(rb)["errors"]
    assert any("$PP_NOWHERE is used before" in e for e in errs)
    assert any("before `preflight`" in e for e in errs)
    assert any("order bench 1-9" in e for e in errs)


def test_hosted_arms_in_3_16_without_a_key_and_l3_as_the_fallback(report):
    """PKG-189: the server provides its keys; 3.16 checks presence without printing, then the capped lines;
    Appendix L.3 is the laptop fallback with the same caps; no key is typed, stored or printed anywhere.
    PKG-191: the hosted subset, embed-batch prepare per arm (--max-usd 2 / 10 / 11; the approved caps 4 / 22 / 26
    unchanged), the harness skill, embed-batch ingest per arm, the bake-off: $24 with the bake-off."""
    text = RUNBOOK.read_text()
    operator, appendix = text.split("## Appendix L", 1)
    s316 = operator.split("### 3.16 ", 1)[1].split("### 3.17", 1)[0]
    assert "OPENROUTER" not in operator and "API_KEY" not in operator   # the server names no key
    cmds = [ln for ln in operator.splitlines() if ln.startswith("scripts/")]
    assert not [ln for ln in cmds if "--parity" in ln or "--hosted-fallback" in ln]   # nothing there calls OpenRouter
    for where, sec in (("$PP_INDEX", s316), ("$PP_LOCAL", appendix)):
        assert sec.index(f"hosted-subset --index {where}") < sec.index("embed-batch prepare --index") < \
            sec.index("give each" if where == "$PP_INDEX" else "results are in") < \
            sec.index(f"embed-batch ingest --index {where} --model openai")
        for m, d, usd in (("openai/text-embedding-3-small@1024", "openai--text-embedding-3-small@1024", 2),
                          ("openai/text-embedding-3-large@1024", "openai--text-embedding-3-large@1024", 10),
                          ("google/gemini-embedding-001@1536", "google--gemini-embedding-001@1536", 11)):
            assert (f"embed-batch prepare --index {where} --model {m} --papers {where}/bench/hosted-subset.json "
                    f"--out {where}/batch/{d} --max-usd {usd}") in sec
            assert f"embed-batch ingest --index {where} --model {m} --results {where}/batch/{d}" in sec
            if where == "$PP_INDEX":
                assert f"--results {where}/batch/{d} --parity" not in sec
        assert f"bakeoff --index {where} --max-usd 1" in sec
        assert "batch-parity" not in sec
    assert "sweep plan --index $PP_INDEX --where S --allow-hosted --max-usd 56" in s316
    assert "--allow-hosted --max-usd 56" in operator.split("### 3.17 ", 1)[1].split("### 3.18", 1)[0]
    from paperparse_ext.index.stage_embed import HOSTED_CAPS
    assert HOSTED_CAPS == {"openai/text-embedding-3-small": 4.0, "openai/text-embedding-3-large": 22.0,
                           "google/gemini-embedding-001": 26.0}  # the approved caps are unchanged
    assert report["hosted_key_check"] is False   # the server names no key (Appendix L has none either)
    assert report["hosted_usd"] + report["bakeoff_usd"] == pytest.approx(24.01)  # + the 20-text Gemini test batch
    assert "--out $PP_INDEX/batch/gemini-test --limit 20 --max-usd 0.01" in s316
    assert s316.index("--limit 20") < s316.index("--model openai/text-embedding-3-small@1024")
    assert report["laptop_hosted_usd"] + report["laptop_bakeoff_usd"] == 24.0
    named = [ln for ln in text.splitlines() if "API_KEY" in ln and not ln.startswith(("**", "-", " ", "`"))]
    assert all(RC.KEY_CHECK.match(ln.strip()) for ln in named if not ln.startswith(("The ", "First"))), named
    assert "read -rs" not in text and "export OPENROUTER_API_KEY" not in text and "printenv" not in text
    assert "OPENAI_API_KEY" not in text and "GEMINI_API_KEY" not in text  # the harness skill has its own settings


@pytest.mark.parametrize("line", [
    'echo "$OPENROUTER_API_KEY"', "read -rs OPENROUTER_API_KEY && export OPENROUTER_API_KEY", "printenv",
    "export OPENROUTER_API_KEY", 'test -n "${OPENROUTER_API_KEY:-}" && echo "$OPENROUTER_API_KEY" || echo no', "env"])
def test_a_key_is_never_typed_stored_or_printed(line):
    four = "**Takes:** s.\n**Writes:** n.\n**Check:** ok.\n**If it fails:** x.\n"
    rb = f"## 3. X\n### 3.16 K\n```bash\n{line}\n```\n{four}"
    errs = RC.check_runbook_text(rb)["errors"]
    assert any("key" in e or "environment" in e for e in errs), (line, errs)


def test_server_part_names_no_key_and_calls_no_openrouter():
    four = "**Takes:** s.\n**Writes:** n.\n**Check:** ok.\n**If it fails:** x.\n"
    key = 'test -n "${OPENROUTER_API_KEY:-}" && echo "present" || echo "absent"'
    arm = ("scripts/paperparse-index embed-batch prepare --index $PP_INDEX --model openai/text-embedding-3-small@1024 "
           "--max-usd 2")
    # the present / absent check is refused on the server, allowed in Appendix L
    assert any("names no key" in e for e in RC.check_runbook_text(f"## 3. X\n### 3.16 H\n```bash\n{key}\n```\n{four}")["errors"])
    assert not [e for e in RC.check_runbook_text(f"## Appendix L — x\n### L.3 H\n```bash\n{key}\n```\n{four}")["errors"]
                if "key" in e]
    for cmd in ("scripts/paperparse-index embed-batch ingest --index $PP_INDEX --model openai/text-embedding-3-small@1024 --parity",
                "scripts/paperparse-index parity --index $PP_INDEX --hosted-fallback",
                "scripts/paperparse-index run embed --index $PP_INDEX --model openai/text-embedding-3-small@1024 --max-usd 4"):
        errs = RC.check_runbook_text(f"## 3. X\n### 3.16 H\n```bash\n{cmd}\n```\n{four}")["errors"]
        assert any("calls OpenRouter" in e for e in errs), (cmd, errs)
    elsewhere = f"## 3. X\n### 3.12 Q\n```bash\n{arm}\n```\n{four}"
    assert any("outside the optional server step" in e for e in RC.check_runbook_text(elsewhere)["errors"])
    rep = RC.check_runbook_text(f"## 3. X\n### 3.16 H\n```bash\n{arm}\n```\n{four}")
    assert not [e for e in rep["errors"] if "hosted" in e or "key" in e or "OpenRouter" in e]


@pytest.mark.parametrize("cmd", [
    "ssh $PP_SERVER true", "scp $PP_SERVER:/srv/x .", "rsync -a $PP_INDEX/ owner@laptop:/srv/copy/",
    "rsync -a --partial --files-from=$PP_INDEX/release-files-sample.txt $PP_INDEX/ laptop:/srv/x",
    "rsync -a -e ssh $PP_INDEX/ /srv/x", "scripts/paperparse-index pull --from $PP_SERVER:$PP_INDEX --to $PP_LOCAL",
    "scripts/paperparse-corpus-remote serve-status",
    "scripts/paperparse-corpus --corpus $PP_LOCAL session search q --remote --session s1"])
def test_anything_needing_ssh_is_refused(cmd):
    rb = f"## L. X\n```bash\n{cmd}\n```\n**Takes:** s.\n**Writes:** n.\n**Check:** ok.\n**If it fails:** x.\n"
    errs = RC.check_runbook_text(rb.replace("## L. X", "## Appendix L — x"))["errors"]
    assert any("needs SSH" in e for e in errs), (cmd, errs)
    assert RC.ssh_error(RC.split_commands("rsync -a $PP_INDEX/ /srv/local/copy/")[0]) is None


def test_the_runbook_has_no_ssh_and_hands_back_one_exported_directory():
    text = RUNBOOK.read_text()
    for b in RC.blocks(text):
        if b["lang"] == "bash":
            for c in RC.split_commands(b["body"]):
                assert RC.ssh_error(c) is None, c["raw"]
    assert not re.search(r"\brsync\b|\bssh \w|scp ", text.split("## 9.", 1)[0].replace("needs SSH", ""))
    s4 = text.split("## 4. ", 1)[1].split("## 5. ", 1)[0]
    s6 = text.split("## 6. ", 1)[1].split("## 7. ", 1)[0]
    assert "scripts/paperparse-index export --index $PP_INDEX --out $PP_OUT/transfer-s1" in s4 and "--tier B" in s4
    assert "scripts/paperparse-index export --index $PP_SAMPLE --out $PP_OUT/transfer-s2" in s6
    assert "Give the directory" in s4 and "Give the directory" in s6
    appendix = text.split("## Appendix L", 1)[1]
    assert "scripts/paperparse-index pull --from-dir $PP_BUNDLE --to $PP_LOCAL" in appendix
    assert "not available in this setup" in appendix.split("### L.5", 1)[1]


@pytest.mark.parametrize("cmd,needle", [
    ("scripts/paperparse-index export --index $PP_INDEX", "--out"),
    ("scripts/paperparse-index export --index $PP_INDEX --out $PP_OUT/t --part-bytes 0", "positive"),
    ("scripts/paperparse-index pull --to $PP_LOCAL", "--from-dir"),
    ("scripts/paperparse-index pull --from-dir $PP_BUNDLE --from x:y --to $PP_LOCAL", "not allowed"),
])
def test_export_and_pull_from_dir_are_parsed(cmd, needle):
    err = _one(cmd)
    assert err and needle in err, err
    assert _one("scripts/paperparse-index pull --from-dir $PP_BUNDLE --to $PP_LOCAL --tier T1") is None


def test_the_rehearsal_exports_and_imports_without_ssh():
    text = (ROOT / "scripts" / "index-rehearsal.sh").read_text()
    assert '$PI export --index "$SMP" --out "$DIR/transfer"' in text
    assert '$PI pull --from-dir "$DIR/transfer" --to "$PUL"' in text
    assert "pull --from \"localhost" not in text and "with_ssh $PI pull" not in text


def _section_commands(section: str) -> list[list[str]]:
    out = []
    for b in RC.blocks(RUNBOOK.read_text()):
        if b["lang"] == "bash" and b["section"] == section:
            out += [c["argv"] for c in RC.split_commands(b["body"]) if c["argv"]]
    return out


def test_the_pilot_plan_matches_the_runbook(tmp_path):
    """3.4's serve lines are the plan's start lines (same GPUs), and section 3 runs the stages in the plan's order."""
    import io
    import json
    from contextlib import redirect_stderr, redirect_stdout

    from index_helpers import clean_tree

    from paperparse_ext.index import config
    parsed = clean_tree(tmp_path, 2)
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        assert config.main(["init", "--index", str(tmp_path / "i"), "--config", str(ROOT / "configs" /
                            "index-85k-pilot.json"), "--parsed", str(parsed)]) == 0
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(io.StringIO()):
        assert config.main(["plan", "--index", str(tmp_path / "i")]) == 0
    plan = json.loads(out.getvalue())
    starts = {c for r in plan["stages"] for c in r["commands"] if c.endswith(" start") and "query" not in c}
    text = RUNBOOK.read_text()
    sec34 = text.split("### 3.4 ", 1)[1].split("### 3.4b", 1)[0]
    runbook_starts = {ln.strip() for ln in sec34.splitlines() if ln.strip().endswith(" start")}
    assert starts == runbook_starts
    order = []
    for a in _section_commands("3"):
        if a[:2] == ["scripts/paperparse-index", "run"] and a[2] not in order and "--smoke" not in a:
            order.append(a[2])
    plan_order = []
    for r in plan["stages"]:
        if r["run"]:
            name = r["stage"].split(" ")[0]
            if name not in plan_order:
                plan_order.append(name)
    assert order == plan_order


def test_s2_is_real_commands_on_pp_index():
    text = RUNBOOK.read_text()
    s2 = text.split("### 5.13", 1)[1].split("## 6.", 1)[0]
    for line in ("export PP_FULL=$PP_INDEX", "export PP_INDEX=$PP_SAMPLE", "--sample-of $PP_FULL",
                 "export PP_INDEX=$PP_FULL"):
        assert line in s2
    assert "-m \"not slow\"" in text


REHEARSAL = ROOT / "scripts" / "index-rehearsal.sh"


def _rehearsal(tmp_path, *args):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path / "home")}
    return subprocess.run(["bash", str(REHEARSAL), str(tmp_path / "r"), *args], capture_output=True, text=True,
                          env=env, timeout=120)


def test_rehearsal_guard_refuses_a_readable_key_without_deny_consent(tmp_path):
    keydir = tmp_path / "home" / ".config" / "paperparse"
    keydir.mkdir(parents=True)
    (keydir / "openrouter.env").write_text("OPENROUTER_API_KEY=x\n")
    rel = tmp_path / "r" / "index" / "release.json"
    rel.parent.mkdir(parents=True)
    rel.write_text('{"defaults": {"hosted_fallback": "openai/text-embedding-3-small", "rerank_hosted_fallback": null}}')
    r = _rehearsal(tmp_path, "--guard-only")
    assert r.returncode == 2 and "refused" in r.stderr and "hosted_fallback" in r.stderr
    rel.write_text('{"defaults": {"hosted_fallback": null, "rerank_hosted_fallback": null}}')
    r = _rehearsal(tmp_path, "--guard-only")
    assert r.returncode == 0 and "key readable yes; hosted consent deny" in r.stderr
    (keydir / "openrouter.env").unlink()
    rel.write_text('{"defaults": {"hosted_fallback": "openai/text-embedding-3-small"}}')
    r = _rehearsal(tmp_path, "--guard-only")
    assert r.returncode == 0 and "key readable no" in r.stderr


def test_rehearsal_steps_treat_a_crash_as_unexpected_and_skip_done_steps(tmp_path):
    r = _rehearsal(tmp_path, "--self-test")
    assert r.returncode == 1, r.stderr
    rows = [ln.split("\t") for ln in r.stdout.strip().splitlines()]
    assert ["st-1", "1", "expected"] in rows and ["st-2", "1", "UNEXPECTED"] in rows
    assert sum(1 for x in rows if x[0] == "st-1") == 1  # the done step was not run again


def test_rehearsal_keeps_the_mode_a_dir_was_started_in(tmp_path):
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "mode").write_text("full\n")
    r = _rehearsal(tmp_path, "--fast")
    assert r.returncode == 2 and "started with --full" in r.stderr
    r = _rehearsal(tmp_path, "--bogus")
    assert r.returncode == 2 and "unknown argument" in r.stderr


def test_the_fast_rehearsal_is_unattended_and_the_full_one_kept():
    text = REHEARSAL.read_text()
    assert 'MODE=${MODE_ARG:-${MODE_WAS:-fast}}' in text  # --fast is the default
    fast = text.split('if [ "$MODE" = fast ]; then', 1)[1].split("\nelse\n", 1)[0]
    assert "configs/index-rehearsal-fast.json" in fast and "LLMP=llm-small" in fast
    assert 'need_phase() {' in text and '[ "$MODE" = fast ] && { fast_servers; return; }' in text
    assert "trap 'vllm_stop_all' EXIT" in text  # its own servers are stopped however it exits
    # --full: the laptop's llama-server Qwen and the earlier config, unchanged
    full = text.split('if [ "$MODE" = fast ]; then', 1)[1].split("\nelse\n", 1)[1].split("\nfi\n", 1)[0]
    assert "configs/index-rehearsal.json" in full and "LLMP=llm-laptop-gguf" in full
    # the same runbook stages in both modes: no step is conditional on the mode
    steps = re.findall(r"^step (\S+) ", text, flags=re.M)
    assert len(steps) == len(set(steps)) and "79-export" in steps and "80-pull" in steps
