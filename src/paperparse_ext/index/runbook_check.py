"""Check the operator runbook against the built command-line tools (PKG-20261127-185).

``python -m paperparse_ext.index.runbook_check [--runbook FILE] [--no-help]`` reads every fenced ``bash`` block of
``docs/RUNBOOK-h100-index-85k.md`` and

- parses every command of the repository's tools with their real ``argparse`` parsers (``paperparse-index`` incl.
  ``plan`` / ``init --config`` and ``python -m paperparse_ext.index``, ``paperparse-findbench`` (both parsers),
  ``paperparse-corpus``, ``paperparse-corpus-remote``), checks ``serve-model.sh`` profiles and actions against
  ``serve/profiles.json``, ``hf download`` lines against the profiles' ids, revisions and weight directories, and the
  vLLM install line against ``serve/vllm.lock`` (the version is read from the lock, never written out);
- refuses: a path under the home directories, this machine's user or host name, anything naming the parsing environment, a key,
  ``--force``, a ``for`` / ``while`` loop (each command is written out), and a model name outside a ``serve-model.sh``
  profile argument, ``hf download`` arguments and — in the visit-1 sections and Appendix L only — the value of
  ``--model``; the hosted caps of the server's optional step (3.16) and of Appendix L's laptop fallback (L.3) each
  add up to at most the $56 ceiling;
- refuses anything that needs SSH (PKG-20261128-189: GitHub is the only laptop → server channel, files come back by
  hand): ``ssh`` / ``scp`` / ``sftp``, ``rsync`` to or from a ``host:`` path or over ``-e``, ``paperparse-index pull
  --from`` (the SSH form; the runbook uses ``export`` and ``pull --from-dir``), ``scripts/paperparse-corpus-remote``
  and ``session … --remote``;
- keys: the operator's part names none and calls nothing through OpenRouter (no ``embed-batch … --parity``, no
  ``parity --hosted-fallback``, no interactive hosted ``run embed``); Appendix L may hold the present / absent check
  ``test -n "${OPENROUTER_API_KEY:-}" && echo "…" || echo "…"`` (never typed, stored or printed: no ``read`` /
  ``export`` / ``echo`` of a key, no ``printenv``, no bare ``env``); a hosted (paid) arm in the operator's part only
  in 3.16 / 3.17;
- requires the four lines **Takes / Writes / Check / If it fails** after every ``bash`` block, the ``preflight``
  step, and no conditional about the server's network, GPUs or disk in the operator's sections;
- runs ``--help`` of every script the runbook names (and of each subcommand used) unless ``--no-help``.

Prints one JSON object; exit 0 when nothing is wrong, 1 otherwise.
"""

from __future__ import annotations

import argparse
import getpass
import io
import json
import os
import re
import shlex
import socket
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

__all__ = ["RUNBOOK", "VARS", "FOUR", "blocks", "split_commands", "check_command", "check_runbook",
           "check_runbook_text", "variable_errors", "order_errors", "help_checks", "ssh_error",
           "main", "HOSTED_CEILING_USD", "KEY_CHECK", "HOSTED_STEP"]

RUNBOOK = Path("docs") / "RUNBOOK-h100-index-85k.md"
FOUR = ("**Takes:**", "**Writes:**", "**Check:**", "**If it fails:**")
HOSTED_CEILING_USD = 56.0
HOME_ROOT = "/" + "home" + "/"  # spelled so that this file itself names no machine path
# values the parsers see for the runbook's variables (shapes only; nothing is run)
VARS = {"PP_REPO": "/srv/pp/repo", "PP_PARSED": "/srv/pp/parsed", "PP_INDEX": "/srv/pp/index",
        "PP_SAMPLE": "/srv/pp/sample", "PP_MODELS": "/srv/pp/models", "PP_VLLM": "/srv/pp/env-vllm",
        "PP_OUT": "/srv/pp/out", "PP_GPUS": "0,1", "PP_EXPECTED": "85000", "PP_EMBEDDER": "qwen3-embedding-4b",
        "PP_EMBED_PROFILE": "embed-qwen3-4b", "PP_TEXT_FORM": "hdr", "PP_LLM_PROFILE": "llm-qwen3.8-27b",
        "PP_RERANK_PROFILE": "rerank-qwen3-4b", "PP_SERVER": "server", "PP_LOCAL": "/srv/laptop/sample",
        "PP_REPO_REMOTE": "/srv/pp/repo", "PP_BUNDLE": "/srv/laptop/transfer-s1", "PP_RECEIVED": "/srv/laptop/extra",
        "OPENROUTER_API_KEY": "", "HOME": "/srv/pp"}
SUBSHELLS = {"llm_eps": "--endpoint http://127.0.0.1:8412/v1"}
SEPARATORS = {";", "&&", "||", "|", "&"}
SKIP_FIRST = {"export", "eval", "read", "unset", "cd", "mkdir", "cp", "tar", "ls", "du", "df", "env", "grep", "sort",
              "tail", "head", "wc", "echo", "test", "curl", "nvidia-smi", "git", "python3", "python3.12", "sed",
              "llm_eps", "source", "cat"}
LOOP_WORDS = {"for", "while", "until", "do", "done", "if", "then", "fi"}
VISIT1_SECTIONS = ("0", "1", "2", "3", "4", "L")
# phrases that would hedge about the machine (the owner confirmed network, GPUs and disk)
HEDGES = [r"\b(no|without) (internet|network|outbound)", r"\bfewer GPUs\b", r"\bcannot reach\b",
          r"\bif (the )?(server|machine) (has|is) (no|not)\b", r"\bnot enough (GPUs|disk|memory)\b",
          r"\bon the laptop instead\b", r"\blaptop alternative\b"]
FUNC_DEF = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_]*\(\)\s*\{")
ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
KEY_VALUE = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|API_KEY=\S+|hf_[A-Za-z0-9]{20,})")
# the one allowed line naming a key: present / absent, never its value (PKG-189 rule 0)
KEY_CHECK = re.compile(r'^test -n "\$\{OPENROUTER_API_KEY:-\}" && echo "[^"$`\\]*" \|\| echo "[^"$`\\]*"$')
SERVER_ENV = {"OPENROUTER_API_KEY"}  # provided by the server's own environment (never defined by the runbook)
HOSTED_STEP = "3.16"
HOSTED_STEPS = ("3.16", "3.17")  # the optional server step and the sweeps that read its vectors
NO_SSH = ("needs SSH, which this setup does not have (GitHub is the only laptop → server channel; files come back "
          "by hand): use `paperparse-index export` and `pull --from-dir`")


def _repo() -> Path:
    from .layout import repo_root
    return repo_root()


# --- the document -------------------------------------------------------------------------------------------

def blocks(text: str) -> list[dict]:
    """Every fenced block: ``{lang, start (line number of the fence), body, section, sub, after (the lines that
    follow)}``. ``section`` is the number of the enclosing ``## N.`` heading (``L`` for the appendix), ``sub`` that of
    the enclosing ``### N.M`` heading (``3.16``, ``L.3``; empty before the first)."""
    lines = text.splitlines()
    out, section, sub, i = [], "", "", 0
    while i < len(lines):
        ln = lines[i]
        m = re.match(r"^## (?:(\d+)\.|Appendix (\w+))", ln)
        if m:
            section = m.group(1) or m.group(2)
            sub = ""
        m = re.match(r"^### ((?:\d+|[A-Z])\.\d+[a-z]?)\b", ln)
        if m:
            sub = m.group(1)
        if ln.startswith("```"):
            lang = ln[3:].strip()
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            k = j + 1
            while k < len(lines) and not lines[k].strip():
                k += 1
            para = []
            while k < len(lines) and lines[k].strip() and not lines[k].startswith(("```", "#")):
                para.append(lines[k])
                k += 1
            after = [x for x in para if x.startswith("**")][:4]
            if para and not para[0].startswith("**"):
                after = []
            out.append({"lang": lang, "start": i + 1, "body": "\n".join(lines[i + 1:j]), "section": section,
                        "sub": sub, "after": after})
            i = j + 1
            continue
        i += 1
    return out


def _subshells(line: str) -> tuple[str, list[str]]:
    """``line`` with every ``$(…)`` replaced (``llm_eps`` by endpoint options, others by a word) and the inner texts."""
    out, inner, i = [], [], 0
    while i < len(line):
        if line.startswith("$(", i):
            depth, j = 1, i + 2
            while j < len(line) and depth:
                if line.startswith("$(", j):
                    depth += 1
                    j += 2
                    continue
                if line[j] == "(":
                    depth += 1
                elif line[j] == ")":
                    depth -= 1
                j += 1
            body = line[i + 2:j - 1]
            inner.append(body)
            head = body.strip().split()[0] if body.strip() else ""
            rep = SUBSHELLS.get(head, "SUBST")
            if head == "llm_eps" and "judge-endpoint" in body:
                rep = "--judge-endpoint http://127.0.0.1:8412/v1"
            if "serve/vllm.lock" in body:
                rep = "LOCKVERSION"
            out.append(rep)
            i = j
            continue
        out.append(line[i])
        i += 1
    return "".join(out), inner


def _expand(tok: str) -> str:
    def rep(m):
        return VARS.get(m.group(1) or m.group(2), m.group(0))
    return re.sub(r"\$\{(\w+)\}|\$(\w+)", rep, tok)


def split_commands(body: str) -> list[dict]:
    """The commands of a block: ``{raw, argv, expanded, inner}`` (continuations joined, comments dropped, split at
    ``;``, ``&&``, ``||``, ``|``, ``&``; leading ``NAME=value`` assignments kept in ``env``)."""
    logical, cur = [], ""
    for ln in body.splitlines():
        if ln.rstrip().endswith("\\"):
            cur += ln.rstrip()[:-1] + " "
            continue
        logical.append(cur + ln)
        cur = ""
    if cur:
        logical.append(cur)
    out = []
    for line in logical:
        if not line.strip() or line.strip().startswith("#"):
            continue
        if FUNC_DEF.match(line):
            out.append({"raw": line.strip(), "argv": [], "env": {}, "kind": "function", "inner": []})
            continue
        text, inner = _subshells(line)
        lex = shlex.shlex(text, posix=True, punctuation_chars=";&|")
        lex.whitespace_split = True
        lex.commenters = "#"
        try:
            toks = list(lex)
        except ValueError as e:
            out.append({"raw": line.strip(), "argv": [], "env": {}, "kind": "unparsable", "error": str(e),
                        "inner": inner})
            continue
        seg: list[str] = []
        for t in toks + [";"]:
            if t in SEPARATORS:
                if seg:
                    env = {}
                    while seg and ASSIGN.match(seg[0]) and seg[0] != "=":
                        k, _, v = seg.pop(0).partition("=")
                        env[k] = v
                    out.append({"raw": line.strip(), "argv": seg, "env": env, "kind": "command", "inner": inner})
                seg = []
            else:
                seg.append(t)
    return out


# --- one command ---------------------------------------------------------------------------------------------

def _parse(parser, argv: list[str]) -> str | None:
    out, err = io.StringIO(), io.StringIO()
    try:
        with redirect_stdout(out), redirect_stderr(err):
            parser.parse_args(argv)
    except SystemExit as e:
        if e.code not in (0, None):
            return (err.getvalue().strip().splitlines() or [f"exit {e.code}"])[-1]
    except Exception as e:  # noqa: BLE001 - the CLIs' own usage errors (JSON on stdout instead of argparse's text)
        return f"{type(e).__name__}: {e}"
    return None


def _index_check(argv: list[str]) -> str | None:
    from . import cli, config
    if not argv:
        return "no subcommand"
    if argv[0] == "plan":
        return _parse(config.build_plan_parser(), argv[1:])
    if argv[0] == "init" and any(a == "--config" or a.startswith("--config=") for a in argv[1:]):
        err = _parse(config.build_init_parser(), argv[1:])
        if err:
            return err
        cfgi = argv.index("--config") + 1 if "--config" in argv else None
        if cfgi and cfgi < len(argv):
            f = _repo() / argv[cfgi]
            if f.name == "index-85k-full.json" and not f.is_file():  # written by `sweep emit-config` before visit 2
                f = f.with_name("index-85k-full.template.json")
            if not f.is_file():
                return f"--config {argv[cfgi]}: no such file in the repository"
            if not f.name.endswith(".template.json") and f.name != "index-85k-full.json":
                try:
                    config.load_config_file(f)
                except config.ConfigError as e:
                    return str(e)
        return None
    err = _parse(cli._build(), argv)
    if err:
        return err
    if argv[0] == "run":
        from .stages import registry
        if argv[1] not in {s.name for s in registry()}:
            return f"run {argv[1]}: no such stage"
        if "--steps" in argv:
            from ..findbench.ladder import parse_steps
            try:
                parse_steps(argv[argv.index("--steps") + 1])
            except ValueError as e:
                return f"--steps: {e}"
        if "--types" in argv:
            from .stage_ann import _types_option
            from .stages import StageError
            try:
                _types_option(argv[argv.index("--types") + 1])
            except StageError as e:
                return f"--types: {e}"
        if "--model" in argv:
            from ..corpus import models
            try:
                models.spec(argv[argv.index("--model") + 1])
            except ValueError as e:
                return f"--model: {e}"
    if argv[0] == "rerank-smoke" and "--profile" in argv:
        p = argv[argv.index("--profile") + 1]
        if (_profiles().get(p) or {}).get("role") != "rerank":
            return f"--profile {p}: not a rerank profile"
    if argv[0] == "mark-profile" and "--profile" in argv:  # PKG-188: a written-out profile must be markable
        p = argv[argv.index("--profile") + 1]
        if not p.startswith("$") and p in _profiles() and (_profiles().get(p) or {}).get("role") not in ("embed",
                                                                                                          "rerank"):
            return f"--profile {p}: only embed and rerank profiles can be marked unsupported"
        if not p.startswith("$") and p not in _profiles():
            return f"--profile {p}: no such serve profile"
        if "--unsupported" in argv and "--reason" not in argv:
            return "mark-profile --unsupported needs --reason"
    if argv[0] == "run" and len(argv) > 1 and argv[1] in ("derive", "ann") and "--adopted" in argv and (
            "--model" in argv or "--dims" in argv):
        return f"run {argv[1]} --adopted resolves the model and width from index.json: give neither --model nor --dims"
    return None


def _findbench_check(argv: list[str]) -> str | None:
    from ..findbench import eval_cli, sets_cli
    if argv and argv[0] in ("ladder", "bakeoff", "hosted-subset", "regress", "audit-apply", "add-set", "sweep"):
        return _parse(eval_cli.build_parser(), argv)
    return _parse(sets_cli._parser(), argv)


def _corpus_check(argv: list[str]) -> str | None:
    from ..corpus import cli
    return _parse(cli._build(), argv)


def _remote_check(argv: list[str]) -> str | None:
    if argv[:1] == ["serve-status"]:
        return None if len(argv) == 1 else "serve-status takes no arguments"
    if any(a.startswith("--corpus") or a.startswith("--db") for a in argv):
        return "the remote wrapper refuses --corpus / --db"
    return _corpus_check(argv)


def _profiles() -> dict:
    try:
        return json.loads((_repo() / "serve" / "profiles.json").read_text(encoding="utf-8"))["profiles"]
    except (OSError, ValueError, KeyError):
        return {}


def _serve_check(argv: list[str]) -> str | None:
    if len(argv) < 2:
        return "serve-model.sh needs <profile> <action>"
    prof, action, rest = argv[0], argv[1], argv[2:]
    if prof not in _profiles():
        return f"serve-model.sh: unknown profile {prof}"
    if (_profiles()[prof] or {}).get("laptop_only"):
        return f"serve-model.sh: profile {prof} is laptop-only"
    if action not in ("start", "stop", "status"):
        return f"serve-model.sh: unknown action {action}"
    i = 0
    while i < len(rest):
        if rest[i] == "--gpus" and i + 1 < len(rest) and re.fullmatch(r"\d+(,\d+)*", rest[i + 1]):
            i += 2
        elif rest[i] == "--print-cmd":
            i += 1
        else:
            return f"serve-model.sh: unexpected argument {rest[i]}"
    return None


def _hf_check(argv: list[str], raw_argv: list[str]) -> str | None:
    if argv[:1] != ["download"] or len(argv) < 2:
        return "hf: only `hf download REPO --revision REV --local-dir $PP_MODELS/DIR` is used"
    repo_id = argv[1]
    opts = dict(zip(argv[2::2], argv[3::2]))
    raw_opts = dict(zip(raw_argv[2::2], raw_argv[3::2]))
    match = [p for p in _profiles().values() if p.get("hf_id") == repo_id and p.get("dir")]
    if not match:
        return f"hf download {repo_id}: no serve profile has this hf_id"
    p = match[0]
    if opts.get("--revision") != p.get("revision"):
        return f"hf download {repo_id}: --revision {opts.get('--revision')} != the profile's {p.get('revision')}"
    if raw_opts.get("--local-dir") != f"$PP_MODELS/{p['dir']}":
        return f"hf download {repo_id}: --local-dir must be $PP_MODELS/{p['dir']}"
    return None


def _model_names() -> set[str]:
    from ..corpus import models
    from ..corpus.rerank import RERANK_MODELS
    names = set(models.MODELS) | set(RERANK_MODELS) | set(models.HOSTED_ARMS)
    for p in _profiles().values():
        for k in ("model_id", "hf_id", "served_model_name"):
            if p.get(k):
                names.add(p[k])
    return {n for n in names if n}


def _is_model(tok: str, names: set[str]) -> bool:
    t = tok.split("@", 1)[0]
    return tok in names or t in names


def check_command(cmd: dict, section: str = "") -> tuple[str, str | None]:
    """``(program, error or None)`` for one command of ``split_commands``."""
    raw = cmd["raw"]
    if cmd["kind"] == "function":
        return "function", None
    if cmd["kind"] == "unparsable":
        return "?", f"cannot split: {cmd.get('error')}"
    for pat, what in ((HOME_ROOT, "a path under the home directories"), (r"(?i)chandra", "the parsing environment"),
                      (r"0\.17\.0", "the old vLLM version"), (r"--force\b", "--force")):
        if re.search(pat, raw):
            return "?", f"names {what}"
    user = getpass.getuser()
    if user and re.search(rf"\b{re.escape(user)}\b", raw):
        return "?", "names this machine's user"
    host = socket.gethostname().split(".")[0]
    if host and host != "localhost" and re.search(rf"\b{re.escape(host)}\b", raw):
        return "?", "names this machine's host"
    if KEY_VALUE.search(raw):
        return "?", "holds a key"
    raw_argv = cmd["argv"]
    argv = [_expand(a) for a in raw_argv]
    if not argv:
        return "?", None
    head = raw_argv[0]
    if head in LOOP_WORDS:
        return head, "a shell loop or condition: write each command out"
    names = _model_names()
    prog, rest, raw_rest = head, argv[1:], raw_argv[1:]
    if head == "$PP_VLLM/bin/python" and raw_argv[1:3] == ["-m", "paperparse_ext.index"]:
        prog, rest, raw_rest = "paperparse-index", argv[3:], raw_argv[3:]
    elif head == "scripts/paperparse-index":
        prog = "paperparse-index"
    # model names: only as serve-model.sh profiles (not model names), hf download arguments, and --model values in
    # the visit-1 sections / Appendix L
    if not (head == "$PP_VLLM/bin/hf"):
        for i, t in enumerate(raw_rest):
            if not _is_model(t, names):
                continue
            prev = raw_rest[i - 1] if i else ""
            if prev == "--model" and section in VISIT1_SECTIONS:
                continue
            return prog, f"model name {t!r} outside the allowed places"
    if prog == "paperparse-index":
        return prog, _index_check(rest)
    if head == "scripts/paperparse-findbench":
        return head, _findbench_check(rest)
    if head == "scripts/paperparse-corpus":
        return head, _corpus_check(rest)
    if head == "scripts/paperparse-corpus-remote":
        return head, _remote_check(rest)
    if head == "scripts/serve-model.sh":
        return head, _serve_check(rest)
    if head == "$PP_VLLM/bin/hf":
        return head, _hf_check(rest, raw_rest)
    if head in ("$PP_VLLM/bin/pip", ".venv/bin/pip"):
        pins = [t for t in raw_rest if t.startswith("vllm==") or t.startswith("vllm>")]
        if pins and not ("serve/vllm.lock" in raw or "LOCKVERSION" in " ".join(argv)):
            return head, "the vLLM version must be read from serve/vllm.lock"
        if pins and any(re.search(r"vllm==\d", t) for t in raw_rest):
            return head, "the vLLM version is written out instead of read from serve/vllm.lock"
        return head, None
    return head, None


# --- the whole runbook ---------------------------------------------------------------------------------------

def check_runbook(path: str | Path | None = None) -> dict:
    p = Path(path) if path else _repo() / RUNBOOK
    return check_runbook_text(p.read_text(encoding="utf-8"), name=str(p))


def check_runbook_text(text: str, *, name: str = "runbook") -> dict:
    p = name
    errors: list[str] = []
    bs = blocks(text)
    n_cmd = n_tool = 0
    scripts: dict[str, set] = {}
    caps = {"server": [0.0, 0.0], "laptop": [0.0, 0.0]}  # (embed, bake-off) caps per group
    preflight, key_checked = False, False
    for b in bs:
        if b["lang"] != "bash":
            continue
        heads = [ln.split("**")[1] for ln in b["after"] if ln.startswith("**")]
        if [ln[:len(f)] for ln, f in zip(b["after"], FOUR)] != list(FOUR):
            errors.append(f"line {b['start']}: the block is not followed by {', '.join(FOUR)} (found {heads})")
        for line in b["body"].splitlines():  # keys: the operator's part names none; L only a present / absent check
            code = line.split("  #", 1)[0].strip()
            if "API_KEY" in code or re.search(r"(^|[;&|]\s*)printenv\b", code):
                if KEY_CHECK.match(code) and b["section"] == "L":
                    key_checked = True
                elif KEY_CHECK.match(code):
                    errors.append(f"line {b['start']}: {code[:100]}: the server part names no key (nothing there "
                                  f"calls OpenRouter; the harness skill makes the paid calls)")
                else:
                    errors.append(f"line {b['start']}: {code[:100]}: would type, store or print a key (the server "
                                  f"provides keys in its own environment; only the present / absent check names one)")
        for c in split_commands(b["body"]):
            n_cmd += 1
            prog, err = check_command(c, b["section"])
            if err:
                errors.append(f"line {b['start']}: {c['raw'][:120]}: {err}")
            serr = ssh_error(c)
            if serr:
                errors.append(f"line {b['start']}: {c['raw'][:120]}: {serr}")
            if prog in ("paperparse-index", "scripts/paperparse-findbench", "scripts/paperparse-corpus",
                        "scripts/paperparse-corpus-remote", "scripts/serve-model.sh", "$PP_VLLM/bin/hf"):
                n_tool += 1
            argv = c["argv"]
            if argv and argv[0].startswith("scripts/"):
                scripts.setdefault(argv[0], set())
                if argv[0] != "scripts/serve-model.sh" and len(argv) > 1 and not argv[1].startswith("-"):
                    scripts[argv[0]].add(argv[1])
            if argv == ["env"] and "grep '^PP_'" not in c["raw"]:
                errors.append(f"line {b['start']}: {c['raw'][:100]}: prints the whole environment (keys included); "
                              f"filter it: env | grep '^PP_'")
            if prog == "paperparse-index" and "preflight" in argv:
                preflight = True
            operator_section = b["section"] not in ("L",)
            if operator_section and _calls_openrouter(argv):
                errors.append(f"line {b['start']}: {c['raw'][:100]}: calls OpenRouter, which the server has no "
                              f"key for (hosted arms there go through embed-batch and the harness skill only)")
            if operator_section and ("--allow-hosted" in argv or _hosted_model(argv) or
                                     (len(argv) > 1 and argv[1] == "bakeoff")):
                if b["sub"] not in HOSTED_STEPS:
                    errors.append(f"line {b['start']}: {c['raw'][:100]}: a hosted (paid) arm outside the optional "
                                  f"server step {HOSTED_STEP} (and the sweeps of 3.17 that read its vectors)")

            if (operator_section and argv[:1] == ["scripts/serve-model.sh"] and len(argv) > 2 and argv[2] == "start"
                    and "PP_GPUS" not in c["env"] and "--gpus" not in argv):
                errors.append(f"line {b['start']}: {c['raw'][:100]}: a server start without its PP_GPUS= prefix "
                              f"or --gpus")
            if "--max-usd" in argv:
                usd = float(argv[argv.index("--max-usd") + 1])
                group = caps["server" if operator_section else "laptop"]
                if "embed" in argv or ("embed-batch" in argv and "prepare" in argv):  # PKG-191: the batch path
                    group[0] += usd
                elif "bakeoff" in argv:
                    group[1] += usd
                elif "--allow-hosted" in argv and usd > HOSTED_CEILING_USD:
                    errors.append(f"line {b['start']}: --max-usd {usd:g} above the ${HOSTED_CEILING_USD:g} ceiling")
            for inner in c["inner"]:  # a tool command inside $(…) is checked too
                for ic in split_commands(inner):
                    if ic["argv"] and ic["argv"][0].startswith("scripts/"):
                        n_cmd += 1
                        _, ierr = check_command(ic, b["section"])
                        if ierr:
                            errors.append(f"line {b['start']}: $({inner[:80]}): {ierr}")
    for group, (h, k) in caps.items():  # the laptop's L.3 is the fallback of 3.16, never both
        if h + k > HOSTED_CEILING_USD:
            errors.append(f"hosted caps add up to ${h + k:g} > ${HOSTED_CEILING_USD:g} ({group})")
    if not preflight:
        errors.append("no `paperparse-index preflight` step")
    errors += variable_errors(bs) + order_errors(bs)
    operator = text.split("## Appendix L", 1)[0]
    for pat in HEDGES:
        m = re.search(pat, operator, flags=re.IGNORECASE)
        if m:
            errors.append(f"a conditional about the machine's resources: {m.group(0)!r}")
    return {"runbook": p, "bash_blocks": sum(1 for b in bs if b["lang"] == "bash"), "commands": n_cmd,
            "tool_commands": n_tool, "hosted_usd": caps["server"][0], "bakeoff_usd": caps["server"][1],
            "laptop_hosted_usd": caps["laptop"][0], "laptop_bakeoff_usd": caps["laptop"][1],
            "hosted_key_check": key_checked,
            "scripts": {k: sorted(v) for k, v in sorted(scripts.items())}, "errors": errors}


_HOST_PATH = re.compile(r"^(?:[A-Za-z0-9._%+-]+@)?[A-Za-z0-9][A-Za-z0-9.-]*:(?!//)")


def ssh_error(cmd: dict) -> str | None:
    """Why a command needs SSH (None: it does not)."""
    argv = cmd.get("argv") or []
    if not argv:
        return None
    head = argv[0]
    if head in ("ssh", "scp", "sftp", "sshfs"):
        return NO_SSH
    if head == "rsync" and (any(_HOST_PATH.match(_expand(a)) for a in argv[1:] if not a.startswith("-"))
                            or "-e" in argv or any(a.startswith(("--rsh", "-e")) for a in argv[1:])):
        return NO_SSH
    if head == "scripts/paperparse-corpus-remote":
        return f"the remote wrapper {NO_SSH}; search the sample copy instead"
    rest = argv[3:] if argv[1:3] == ["-m", "paperparse_ext.index"] else argv[1:]
    if (head in ("scripts/paperparse-index", "$PP_VLLM/bin/python") and rest[:1] == ["pull"]
            and any(a == "--from" or a.startswith("--from=") for a in rest)):
        return f"`pull --from` (rsync over SSH) {NO_SSH}"
    if head == "scripts/paperparse-corpus" and "session" in argv and "--remote" in argv:
        return f"`--remote` {NO_SSH}"
    return None


def _calls_openrouter(argv: list[str]) -> bool:
    """A command that would call OpenRouter: the opt-in ingest parity sample, the hosted-fallback parity, or an
    interactive hosted embed run (the server's hosted arms go through ``embed-batch`` and its harness skill only)."""
    if "embed-batch" in argv and "--parity" in argv:
        return True
    if "parity" in argv and "--hosted-fallback" in argv:
        return True
    return len(argv) > 2 and argv[1:3] == ["run", "embed"] and bool(_hosted_model(argv))


def _hosted_model(argv: list[str]) -> bool:
    if "--model" not in argv or argv.index("--model") + 1 >= len(argv):
        return False
    from ..corpus import models
    m = _expand(argv[argv.index("--model") + 1])
    try:
        return not models.spec(m).local
    except ValueError:
        return False


VAR_USE = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)")
VAR_DEF = re.compile(r"(?:^|[\s;&|(])(?:export\s+)?((?:[A-Za-z_][A-Za-z0-9_]*=\S*\s*)+)")
PLAN_VARS = ("PP_EMBEDDER", "PP_EMBED_PROFILE", "PP_TEXT_FORM", "PP_LLM_PROFILE", "PP_RERANK_PROFILE")
ALWAYS_DEFINED = {"HOME", "PATH", "USER"} | SERVER_ENV


def variable_errors(bs: list[dict]) -> list[str]:
    """Every ``$VAR`` a command uses is defined by an earlier line of the document (``export``, an assignment,
    ``read``, or the ``eval`` of ``plan --vars``), in document order; ``PP_GPUS=…`` before a command counts only there."""
    defined = set(ALWAYS_DEFINED)
    errs = []
    for b in bs:
        if b["lang"] != "bash":
            continue
        for line in b["body"].splitlines():
            code = line.split("  #", 1)[0]
            if not code.strip() or code.strip().startswith("#") or FUNC_DEF.match(code):
                continue
            local = set()
            for c in split_commands(code):
                local |= set(c["env"])
            text = re.sub(r"'[^']*'", "", code)  # single-quoted text is not expanded
            for v in VAR_USE.findall(text):
                if v not in defined and v not in local:
                    errs.append(f"line {b['start']}: ${v} is used before any line defines it: {code.strip()[:80]}")
            for m in re.finditer(r"(?:^|;|&&)\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*=[^;&|]*)", code):
                for part in m.group(1).split():
                    if "=" in part and ASSIGN.match(part):
                        defined.add(part.split("=", 1)[0])
                    else:
                        break
            mr = re.search(r"\bread\b(?:\s+-\w+)*\s+([A-Za-z_][A-Za-z0-9_]*)", code)
            if mr:
                defined.add(mr.group(1))
            if "eval" in code and "plan" in code and "--vars" in code:
                defined |= set(PLAN_VARS)
    return errs


def order_errors(bs: list[dict]) -> list[str]:
    """Visit 1 (section 3): preflight before the first `run`, then bench 1-9 → judge,report → 10 → judge,report →
    sweeps → release. Visit 2 (section 5): preflight before the first `run`."""
    errs = []
    for sec in ("3", "5"):
        seq = []
        for b in bs:
            if b["lang"] == "bash" and b["section"] == sec:
                for c in split_commands(b["body"]):
                    a = c["argv"]
                    if a[:1] == ["scripts/paperparse-index"] and len(a) > 1:
                        steps = a[a.index("--steps") + 1] if "--steps" in a else ""
                        seq.append((a[1], a[2] if a[1] == "run" and len(a) > 2 else "", steps))
        pf = next((i for i, x in enumerate(seq) if x[0] == "preflight"), None)
        first_run = next((i for i, x in enumerate(seq) if x[0] == "run"), None)
        if first_run is not None and (pf is None or pf > first_run):
            errs.append(f"section {sec}: the first `run` comes before `preflight`")
        if sec != "3":
            continue

        def first(pred, after=-1):
            return next((i for i, x in enumerate(seq) if i > after and pred(x)), None)
        b19 = first(lambda x: x[1] == "bench" and x[2] == "1-9")
        j1 = first(lambda x: x[1] == "bench" and "judge" in x[2], b19 if b19 is not None else -1)
        t10 = first(lambda x: x[1] == "bench" and x[2] == "10", j1 if j1 is not None else -1)
        j2 = first(lambda x: x[1] == "bench" and "judge" in x[2], t10 if t10 is not None else -1)
        sw = first(lambda x: x[1] == "sweeps", j2 if j2 is not None else -1)
        rel = first(lambda x: x[1] == "release", sw if sw is not None else -1)
        chain = [("bench --steps 1-9", b19), ("judge,report", j1), ("--steps 10", t10),
                 ("judge,report after step 10", j2), ("run sweeps", sw), ("run release", rel)]
        for name, pos in chain:
            if pos is None:
                errs.append(f"section 3: the order bench 1-9 → judge,report → 10 → judge,report → sweeps → release "
                            f"is broken at {name}")
                break
        if any(x[1] == "bench" and x[2] == "10" for x in seq[:t10 or 0]):
            errs.append("section 3: a rerank step 10 comes before the first judge,report")
    return errs


def help_checks(scripts: dict[str, list[str]], *, extra: tuple = ("scripts/index-rehearsal.sh",)) -> list[str]:
    """``--help`` of every script (and of every subcommand the runbook uses); returns the failures."""
    repo = _repo()
    env = {k: v for k, v in os.environ.items() if not k.startswith("PP_") and not k.startswith("PAPERPARSE_")}
    todo = [(s, []) for s in sorted(set(scripts) | set(extra))]
    todo += [(s, [sub]) for s, subs in sorted(scripts.items()) for sub in subs
             if not s.endswith("paperparse-corpus-remote")]  # the wrapper's help is its own; subcommands run remotely
    bad = []
    for script, sub in todo:
        exe = repo / script
        if not exe.is_file():
            bad.append(f"{script}: missing")
            continue
        try:
            r = subprocess.run(["bash", str(exe), *sub, "--help"], cwd=repo, env=env, capture_output=True, text=True,
                               timeout=180)
        except subprocess.TimeoutExpired:
            bad.append(f"{script} {' '.join(sub)} --help: timed out")
            continue
        if script.endswith("serve-model.sh"):  # its usage line is its help (exit 2 by design)
            if "usage" not in (r.stderr + r.stdout).lower():
                bad.append(f"{script} --help: no usage text (exit {r.returncode})")
            continue
        if r.returncode != 0 or not (r.stdout + r.stderr).strip():
            bad.append(f"{script} {' '.join(sub)} --help: exit {r.returncode}: {(r.stderr or r.stdout)[-300:]}")
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="runbook_check", description=__doc__.split("\n")[0])
    ap.add_argument("--runbook", help=f"default {RUNBOOK} of this checkout")
    ap.add_argument("--no-help", action="store_true", help="skip running --help of the scripts")
    a = ap.parse_args(argv)
    rep = check_runbook(a.runbook)
    if not a.no_help:
        rep["help_failures"] = help_checks(rep["scripts"])
        rep["errors"] += rep["help_failures"]
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    for e in rep["errors"]:
        print(f"ERROR {e}", file=sys.stderr)
    return 0 if not rep["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
