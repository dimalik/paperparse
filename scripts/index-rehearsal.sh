#!/usr/bin/env bash
# The laptop rehearsal of docs/RUNBOOK-h100-index-85k.md (PKG-20261127-185): the runbook's commands, typed as the
# operator types them, on the open fold papers with small models. Never run on the server. A plumbing rehearsal
# (does every runbook command work end to end?), not a quality measurement.
#
#   scripts/index-rehearsal.sh DIR [--fast|--full]   run (or resume) the rehearsal in DIR (new or a previous one's)
#   scripts/index-rehearsal.sh DIR --guard-only      only the no-paid-call guard (exit 0 passes, 2 refuses)
#   scripts/index-rehearsal.sh DIR --self-test       the step bookkeeping on fake commands (no model, no network)
#   scripts/index-rehearsal.sh --help                this text
#
# Modes (a DIR keeps the mode it was started in, DIR/mode; another mode on the same DIR is refused, exit 2):
#   --fast (default)  unattended: configs/index-rehearsal-fast.json, the LLM role on serve profile llm-small (Qwen3.5-4B
#                     on the pinned vLLM) beside the 0.6B embedder and reranker (the `query` profile of DIR/index), all
#                     three on GPU 0 at once (memory shares 0.12 / 0.15 / 0.55 of 24 GB), started and stopped by this
#                     script through serve-model.sh: no GPU switch, no NEXT step. PP_REHEARSAL_PAPERS (default 10) of
#                     the fold papers, shards of 2 papers, 8 workers, 16 LLM threads, 8 judge workers, halved query
#                     sets, S2 = --sample 6, latency --n 20. The smokes may exit 1 (a small model's validity is a
#                     quality result).
#                     The servers are stopped whenever the script exits (also on a failure).
#   --full            the earlier rehearsal: configs/index-rehearsal.json, every fold paper, the laptop's llama-server
#                     Qwen 27B (PP_REHEARSAL_LLM) as the LLM; the GPU holds either that Qwen or the vLLM servers, so
#                     the script stops / asks for switches (NEXT:, exit 3; about ten).
#
# Environment:
#   PP_REHEARSAL_PARSES  a directory of parsed open-fold papers (one sub-directory per PDF with its parse JSON,
#                        Markdown and figures). Only directories whose first page carries an arXiv stamp are used;
#                        each becomes DIR/parsed/<arXiv id><version>.chandra/. Paths naming a blind split are refused.
#   PP_VLLM, PP_MODELS   the pinned vLLM environment (serve/vllm.lock) and the weights directory holding
#                        Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B (and, --fast, Qwen3.5-4B) at their profiles'
#                        revisions.
#   PP_REHEARSAL_PAPERS  --fast: how many of the arXiv-stamped papers (first in name order; default 10).
#   PP_REHEARSAL_LLM     --full: the LLM base URL (default http://127.0.0.1:9931/v1, the laptop's llama-server Qwen; its
#                        /v1/models must list the served_model_name of serve/profiles.json llm-laptop-gguf). --fast
#                        uses llm-small's own port (http://127.0.0.1:8900/v1).
# The script runs the code of the checkout it lives in (PYTHONPATH=<checkout>/src; <checkout>/.venv must exist).
#
# No paid call: before anything and before every step a guard runs. OPENROUTER_API_KEY is removed from the
# environment; when a hosted key is still readable (the key file of corpus/embed.py) the guard refuses (exit 2) unless
# hosted consent is deny everywhere: every release.json under DIR has defaults.hosted_fallback and
# rerank_hosted_fallback null (the default; `defaults set` would enable a paid fallback). No step passes a hosted
# model, --allow-hosted or allow-hosted. The guard's verdict is the first line of DIR/rehearsal.tsv's notes.
#
# --full: the GPU holds either the local Qwen (LLM steps) or the small vLLM servers (embedding / rerank steps), not
# both. Every GPU step first ensures its server (an idempotent start; serve-model.sh leaves a running one alone). When
# the next step needs the other GPU state the script stops its own vLLM servers (when the LLM is next), prints NEXT:
# (stop / start the local Qwen) and exits 3. Run it again after doing that: finished steps are skipped
# (DIR/rehearsal.tsv). Expect about ten switches (from a stopped Qwen). --fast: the first GPU step starts the three
# servers (a row srv-up in the table) when GPU 0 has room for them, else NEXT: (free the GPU) and exit 3; a server
# that is already up (ours or not) is used and never stopped unless this script started it.
#
# Builds: DIR/index (the fold papers as a full build: no sample; the 0.6B embedder, plus the same model at 512
# dimensions as an extra arm for the bake-off path; the 0.6B reranker; reduced query sets), DIR/ctx (--sample 2 of the
# same papers: the context-sentence pass and the hdr_llm vectors on a small subset), DIR/sample (--sample 10, --fast 6,
# --sample-of DIR/index), DIR/transfer (the sample exported as the operator does in sections 4 / 6: `export`, with
# the sweeps bundle under extra/), DIR/pulled (that directory imported with `pull --from-dir`, as Appendix L.1: no
# ssh, no rsync). Steps 89-90 exercise the remote wrapper (kept code, not in the runbook: it needs SSH) through
# `ssh localhost` when key-based login works, else a stub ssh in DIR/bin that runs the command here; the table says
# which. Each step's stdout /
# stderr: DIR/logs/<step>.{out,err}. Table: DIR/rehearsal.tsv (step, phase, seconds, exit, expected exits, verdict,
# note), printed at the end with the total. An exit 1 whose JSON error.code is stage_failed or error (a crash) is
# always UNEXPECTED.
# Exit: 0 every step done with an expected exit code; 3 a GPU switch is needed (NEXT: …); 1 a step exited with an
# unexpected code (the table and its log name it); 2 usage or the guard refused.
set -u

usage() { sed -n '2,/^set -u/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  ""|-*) usage >&2; exit 2 ;;
esac
GUARD_ONLY=0; SELF_TEST=0; MODE_ARG=""
for a in "${@:2}"; do
  case $a in
    --guard-only) GUARD_ONLY=1 ;;
    --self-test) SELF_TEST=1 ;;
    --fast) MODE_ARG=fast ;;
    --full) MODE_ARG=full ;;
    *) echo "rehearsal: unknown argument $a" >&2; usage >&2; exit 2 ;;
  esac
done

REPO=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
DIR=$(mkdir -p "$1" && cd "$1" && pwd) || { echo "rehearsal: cannot create $1" >&2; exit 2; }
cd "$REPO" || exit 2
unset OPENROUTER_API_KEY
PY=$REPO/.venv/bin/python
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}  # this checkout's code (the venv's editable install may be another)

guard() {  # the no-paid-call guard (see the header); prints its verdict, exit 2 when it refuses
  PYTHONPATH=src "$PY" - "$DIR" <<'PY'
import json, os, sys
from pathlib import Path
from paperparse_ext.corpus import embed
root = Path(sys.argv[1])
key = bool(os.environ.get("OPENROUTER_API_KEY")) or os.access(embed.KEY_FILE, os.R_OK)
granted = []
for rel in sorted(root.glob("*/release.json")):
    try:
        d = json.loads(rel.read_text(encoding="utf-8")).get("defaults") or {}
    except (OSError, ValueError):
        continue
    for k in ("hosted_fallback", "rerank_hosted_fallback"):
        if d.get(k) is not None:
            granted.append(f"{rel.parent.name}: {k} = {d[k]}")
if key and granted:
    print(f"refused: a hosted key is readable and hosted consent is not deny ({'; '.join(granted)}); reset it with "
          f"`paperparse-index defaults set <key> null --index DIR` or remove the key", file=sys.stderr)
    sys.exit(2)
print(f"no-paid-call guard: key readable {'yes' if key else 'no'}; hosted consent deny")
PY
}
verdict=$(guard) || exit 2
echo "$verdict" >&2
[ "$GUARD_ONLY" = 1 ] && exit 0

IDX=$DIR/index; CTX=$DIR/ctx; SMP=$DIR/sample; PUL=$DIR/pulled
TABLE=$DIR/rehearsal.tsv; LOGS=$DIR/logs
# the mode: the argument, else the one DIR was started in (DIR/mode; a table without it is an earlier --full run)
MODE_FILE=$DIR/mode; MODE_WAS=""
if [ -f "$MODE_FILE" ]; then MODE_WAS=$(cat "$MODE_FILE")
elif [ -f "$TABLE" ] && grep -q '^00-stage' "$TABLE"; then MODE_WAS=full; fi
MODE=${MODE_ARG:-${MODE_WAS:-fast}}
if [ "$SELF_TEST" = 0 ] && [ -n "$MODE_WAS" ] && [ "$MODE_WAS" != "$MODE" ]; then
  echo "rehearsal: $DIR was started with --$MODE_WAS; resume it with --$MODE_WAS or use a new DIR for --$MODE" >&2
  exit 2
fi
prof_field() { "$PY" -c 'import json,sys; print(json.load(open("serve/profiles.json"))["profiles"][sys.argv[1]][sys.argv[2]])' "$1" "$2"; }
QWEN=${PP_REHEARSAL_LLM:-http://127.0.0.1:9931/v1}  # --full: the laptop's llama-server Qwen
if [ "$MODE" = fast ]; then
  CONFIG=configs/index-rehearsal-fast.json; LLMP=llm-small
  LLM=http://127.0.0.1:$(prof_field $LLMP port_base)/v1
  NPAPERS=${PP_REHEARSAL_PAPERS:-10}; S2N=6; WORKERS=(--workers 8); SMOKE_OK=0,1; LATN=(--n 20)
  JUDGE=(); for _ in 1 2 3 4 5 6 7 8; do JUDGE+=(--endpoint "$LLM"); done  # one judge worker per --endpoint
  MEM_EMBED=0.12; MEM_RERANK=0.15; MEM_LLM=0.55  # measured together on the 24 GB laptop GPU (serve/profiles.json llm-small)
else
  CONFIG=configs/index-rehearsal.json; LLMP=llm-laptop-gguf; LLM=$QWEN
  NPAPERS=0; S2N=10; WORKERS=(); SMOKE_OK=0; JUDGE=(--endpoint "$LLM"); LATN=()
fi
LLM_HEALTH=${LLM%/v1}/health
export PP_GPUS=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
EMB=embed-qwen3-0.6b; RR=rerank-qwen3-0.6b; A1=qwen3-embedding-0.6b; A2=qwen3-embedding-0.6b@512
PI=scripts/paperparse-index; FB=scripts/paperparse-findbench; PC=scripts/paperparse-corpus
mkdir -p "$LOGS"
[ -f "$TABLE" ] || printf 'step\tphase\tseconds\texit\texpected\tverdict\tnote\n' > "$TABLE"
grep -q '^00-guard' "$TABLE" || printf '00-guard\tC\t0\t0\t0\tok\t%s\n' "$verdict" >> "$TABLE"

done_step() { awk -F'\t' -v s="$1" '$1 == s && ($6 == "ok" || $6 == "expected") {f=1} END {exit !f}' "$TABLE"; }
llm_up() { curl -sf -m 3 "$LLM_HEALTH" >/dev/null 2>&1; }
vllm_stop_all() {  # the vLLM servers this script started (pid files under DIR); a server started by hand is left alone
  local i p
  for i in "$IDX" "$CTX" "$SMP" "$PUL"; do
    [ -d "$i/run" ] || continue
    for p in query $EMB $RR llm-small; do PP_INDEX=$i scripts/serve-model.sh $p stop >/dev/null 2>&1 || true; done
  done
}
print_table() {  # the table with the total of the step times
  local total
  total=$(awk -F'\t' 'NR > 1 && $3 ~ /^[0-9]+$/ {s += $3} END {print s + 0}' "$TABLE")
  { cat "$TABLE"
    printf 'TOTAL\t-\t%s\t-\t-\t-\t%dh %02dm %02ds (sum of the rows)\n' "$total" $((total / 3600)) $((total % 3600 / 60)) $((total % 60))
  } | if command -v column >/dev/null 2>&1; then column -t -s $'\t' >&2; else cat >&2; fi
}
up() { PP_INDEX=$1 scripts/serve-model.sh "$2" status 2>/dev/null | "$PY" -c 'import json,sys; s=json.load(sys.stdin); sys.exit(0 if s and all(e.get("up") for e in s) else 1)'; }
ensure() {  # ensure INDEX KIND: the server a GPU step needs (idempotent: a running server is left alone)
  local i=$1 kind=$2
  case $kind in
    e) up "$i" $EMB || { query_down; PP_INDEX=$i PP_MEM_FRACTION=0.30 scripts/serve-model.sh $EMB start >> "$LOGS/servers.log" 2>&1; } ;;
    r) up "$i" $RR || { query_down; PP_INDEX=$i PP_MEM_FRACTION=0.30 scripts/serve-model.sh $RR start >> "$LOGS/servers.log" 2>&1; } ;;
    q) up "$i" query || { vllm_stop_all; PP_INDEX=$i PP_MEM_FRACTION_EMBED=0.12 PP_MEM_FRACTION_RERANK=0.15 scripts/serve-model.sh query start >> "$LOGS/servers.log" 2>&1; } ;;
  esac || { echo "rehearsal: could not start the $kind server; see $LOGS/servers.log" >&2; exit 1; }
}
query_down() {  # a standalone server shares GPU 0's ports with the query members: stop any query profile first
  local i
  for i in "$IDX" "$CTX" "$SMP" "$PUL"; do
    [ -d "$i/run" ] && PP_INDEX=$i scripts/serve-model.sh query stop >/dev/null 2>&1 || true
  done
}
gpu_room() {  # --fast: GPU 0 has room for the three servers (no nvidia-smi: assume it has)
  local free total need
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  read -r free total < <(nvidia-smi -i 0 --query-gpu=memory.free,memory.total --format=csv,noheader,nounits | tr -d ',') \
    || return 0
  need=$(awk -v t="$total" -v a="$MEM_EMBED" -v b="$MEM_RERANK" -v c="$MEM_LLM" 'BEGIN {printf "%d", t * (a + b + c) + 512}')
  [ "$free" -ge "$need" ] && return 0
  echo "rehearsal: GPU 0 has $free MiB free, the three servers need about $need MiB" >&2
  return 1
}
fast_servers() {  # --fast: the query profile of DIR/index (embedder + reranker) and llm-small, together on GPU 0
  local t0=$SECONDS
  up "$IDX" query && up "$IDX" $LLMP && return 0
  if ! up "$IDX" query && ! up "$IDX" $LLMP && ! gpu_room; then
    if curl -sf -m 3 "${QWEN%/v1}/health" >/dev/null 2>&1; then
      echo "NEXT: stop the local Qwen server on ${QWEN%/v1} (it holds the GPU), then run: scripts/index-rehearsal.sh $DIR" >&2
    else
      echo "NEXT: free GPU 0 (nvidia-smi names the processes), then run: scripts/index-rehearsal.sh $DIR" >&2
    fi
    exit 3
  fi
  echo "=== servers: query ($EMB $MEM_EMBED + $RR $MEM_RERANK) and $LLMP $MEM_LLM on GPU 0" >&2
  { up "$IDX" query || PP_INDEX=$IDX PP_MEM_FRACTION_EMBED=$MEM_EMBED PP_MEM_FRACTION_RERANK=$MEM_RERANK \
      scripts/serve-model.sh query start >> "$LOGS/servers.log" 2>&1; } &&
  { up "$IDX" $LLMP || PP_INDEX=$IDX PP_MEM_FRACTION=$MEM_LLM scripts/serve-model.sh $LLMP start >> "$LOGS/servers.log" 2>&1; } \
    || { echo "rehearsal: could not start the servers; see $LOGS/servers.log" >&2; exit 1; }
  printf 'srv-up\tG\t%s\t0\t0\tinfo\t%s\n' $((SECONDS - t0)) "servers started (query + $LLMP)" >> "$TABLE"
  echo "    servers up ($((SECONDS - t0)) s)" >&2
}
need_phase() {  # PHASE INDEX: G<e|r|q> the vLLM servers (Qwen down) and that server; L the local Qwen (ours down)
  local phase=$1 idx=$2
  [ "$MODE" = fast ] && { fast_servers; return; }
  case $phase in
    G*)
      if llm_up; then
        echo "NEXT: stop the local Qwen server (it holds the GPU), then run: scripts/index-rehearsal.sh $DIR" >&2
        exit 3
      fi
      ensure "$idx" "${phase#G}" ;;
    L)
      vllm_stop_all
      if ! llm_up; then
        echo "NEXT: start the local Qwen server on ${LLM%/v1} (our vLLM servers are stopped), then run: scripts/index-rehearsal.sh $DIR" >&2
        exit 3
      fi ;;
  esac
}
crashed() {  # the step's JSON says error.code stage_failed / error (a crash, never an expected exit 1)
  "$PY" - "$1" <<'PY'
import json, sys
t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
i = t.rfind("\n{")
i = 0 if i < 0 and t.startswith("{") else i
try:
    obj = json.loads(t[i:].strip()) if i >= 0 else {}
except ValueError:
    obj = {}
code = ((obj or {}).get("error") or {}).get("code") if isinstance(obj, dict) else None
sys.exit(0 if code in ("stage_failed", "error") else 1)
PY
}
# step ID PHASE INDEX EXPECTED NOTE -- COMMAND…  (PHASE: C cpu, L the LLM, Ge / Gr / Gq a vLLM server for INDEX;
# EXPECTED: allowed exit codes, comma-separated, the first is the normal one)
step() {
  local id=$1 phase=$2 sidx=$3 expected=$4 note=$5; shift 6
  done_step "$id" && return 0
  guard >/dev/null || exit 2
  [ "$phase" = C ] || need_phase "$phase" "$sidx"
  echo "=== $id: $*" >&2
  local t0=$SECONDS rc verdict
  "$@" > "$LOGS/$id.out" 2> "$LOGS/$id.err"; rc=$?
  if [ "$rc" = "${expected%%,*}" ]; then verdict=ok
  elif [[ ",$expected," == *",$rc,"* ]]; then verdict=expected
  else verdict=UNEXPECTED; fi
  if [ "$rc" = 1 ] && crashed "$LOGS/$id.out"; then verdict=UNEXPECTED; note="crash (error.code); $note"; fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$id" "$phase" $((SECONDS - t0)) "$rc" "$expected" "$verdict" "$note" >> "$TABLE"
  echo "    exit $rc ($verdict, $((SECONDS - t0)) s)" >&2
  if [ "$verdict" = UNEXPECTED ]; then
    echo "rehearsal: step $id exited $rc (expected $expected); see $LOGS/$id.err" >&2
    tail -n 20 "$LOGS/$id.err" >&2
    print_table
    exit 1
  fi
}
llm_model_check() {  # the LLM serves its profile's model id; --fast also: one json_schema answer (non-thinking)
  local want got
  want=$(prof_field $LLMP served_model_name)
  got=$(curl -sf -m 10 "$LLM/models" | "$PY" -c 'import json,sys;print("\n".join(str(m.get("id")) for m in json.load(sys.stdin).get("data") or []))') || return 5
  echo "served: $got; profile $LLMP: $want"
  if ! grep -qxF "$want" <<< "$got"; then
    [ "$MODE" = full ] && echo "restart the local Qwen with --alias $want" >&2
    return 1
  fi
  [ "$MODE" = fast ] || return 0
  "$PY" - "$LLM" "$want" <<'PY'
import json, sys, time
from paperparse_ext.enrich import llm
c = llm.ChatClient(sys.argv[1], model=sys.argv[2], transport=llm.TRANSPORT)
schema = {"type": "object", "additionalProperties": False, "required": ["keywords", "summary"],
          "properties": {"keywords": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 5},
                         "summary": {"type": "string"}}}
t = time.time()
obj, usage = c.complete_json([{"role": "user", "content": "Paper: residual connections ease the training of very deep "
                               "convolutional networks on ImageNet. Answer as JSON: keywords and a one-line summary."}],
                             schema, max_tokens=256, seed=20261127)
print(json.dumps({"json_schema_answer": obj, "usage": usage, "seconds": round(time.time() - t, 2)}))
PY
}
stage_parses() {  # the open fold papers as <arXiv id><version>.chandra directories (--fast: the first NPAPERS)
  PYTHONPATH=src "$PY" - "$PP_REHEARSAL_PARSES" "$DIR/parsed" "$NPAPERS" <<'PY'
import json, re, shutil, sys
from pathlib import Path
from paperparse_ext.lit.local import first_page_ids
src, dst, limit = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), int(sys.argv[3])
if re.search(r"gold_gen|gold_shadow|blind|fold[-_]?c\b", str(src), re.I):
    sys.exit(f"refused: {src} names a blind split")
dst.mkdir(parents=True, exist_ok=True)
n = skipped = 0
for d in sorted(p for p in src.iterdir() if p.is_dir()):
    if limit and n >= limit:
        break
    js = sorted(d.glob("*.json"))
    if len(js) != 1 or not js[0].with_suffix(".md").is_file():
        skipped += 1
        continue
    ids = first_page_ids(json.loads(js[0].read_text(encoding="utf-8")))
    if not ids.get("arxiv"):
        skipped += 1
        continue
    out = dst / f"{ids['arxiv']}{ids.get('arxiv_version') or ''}.chandra"
    if not out.exists():
        tmp = out.with_name(out.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(d, tmp, ignore=shutil.ignore_patterns("*.log"))
        tmp.rename(out)
    n += 1
print(json.dumps({"papers": n, "skipped": skipped, "limit": limit or None, "parsed": str(dst)}))
PY
}
ssh_mode() {  # real ssh to localhost when key-based login works, else a stub that runs the command here
  if ssh -o BatchMode=yes -o ConnectTimeout=5 localhost true >/dev/null 2>&1; then echo real; return; fi
  mkdir -p "$DIR/bin"
  cat > "$DIR/bin/ssh" <<'SH'
#!/bin/sh
# stub ssh (rehearsal): drop the options and the host, run the command here
while [ $# -gt 1 ]; do case $1 in -o|-e|-p|-l|-i) shift 2 ;; -*) shift ;; *) shift; break ;; esac; done
[ "${1:-}" = -- ] && shift
exec sh -c "$*"
SH
  chmod +x "$DIR/bin/ssh"; echo stub
}
with_ssh() { if [ "$(cat "$DIR/ssh-mode" 2>/dev/null)" = stub ]; then PATH=$DIR/bin:$PATH "$@"; else "$@"; fi; }
serve_status_pid() { PP_INDEX=$1 scripts/serve-model.sh "$2" status | "$PY" -c 'import json,sys; s=json.load(sys.stdin); print(s); sys.exit(0 if s and all(e.get("pid") for e in s) else 1)'; }
first_work() { $PC --corpus "$PUL" list | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["papers"][0]["paper_id"])'; }

if [ "$SELF_TEST" = 1 ]; then  # the step bookkeeping on two fake commands (tests_ext/test_runbook_commands.py)
  fake_gate_fail() { echo '{"gate": "fail", "checks": []}'; return 1; }
  fake_crash() { echo '{"error": {"code": "stage_failed", "message": "boom"}}'; return 1; }
  ( step st-1 C - 0,1 "a failed gate is an allowed exit 1" -- fake_gate_fail )
  ( step st-2 C - 0,1 "a crash is never allowed" -- fake_crash ); rc=$?
  ( step st-1 C - 0,1 "done steps are skipped" -- false )
  cut -f1,4,6 "$TABLE"
  exit $rc
fi
: "${PP_REHEARSAL_PARSES:?set PP_REHEARSAL_PARSES (the parsed open-fold papers)}"
: "${PP_VLLM:?set PP_VLLM (the pinned vLLM environment)}"
: "${PP_MODELS:?set PP_MODELS (the weights directory)}"
export PP_VLLM PP_MODELS
[ -f "$MODE_FILE" ] || echo "$MODE" > "$MODE_FILE"
echo "rehearsal mode: --$MODE ($CONFIG; LLM $LLMP at $LLM)" >&2
# --fast: the servers this script started are stopped however it exits (a resumed run starts them again)
[ "$MODE" = fast ] && { trap 'vllm_stop_all' EXIT; trap 'exit 130' INT TERM; }

# --- the build of the fold papers (sections 2-3 of the runbook, as a full build) -------------------------------
step 00-stage C - 0 "open fold papers with an arXiv stamp" -- stage_parses
step 01-init C - 0 "" -- $PI init --index "$IDX" --config "$CONFIG" --parsed "$DIR/parsed" --workers "${WORKERS[1]:-4}"
step 02-preflight C - 0 "--min-free-gb 2: the laptop disk" -- $PI preflight --index "$IDX" --min-free-gb 2
step 03-plan C - 0 "" -- $PI plan --index "$IDX" --gpus 1
step 04-inventory C - 0 "" -- $PI run inventory --index "$IDX"
step 05-bundle C - 0 "" -- $PI run bundle --index "$IDX"
step 06-meta C - 0,1 "export.arxiv.org; found_share on few ids" -- $PI run meta --index "$IDX"
step 07-identity C - 0,1 "quality gates at this size" -- $PI run identity --index "$IDX"
step 08-refs C - 0,1 "precision gates at this size" -- $PI run refs --index "$IDX"
step 09-chunk C - 0 "" -- $PI run chunk --index "$IDX"
step 10-lex C - 0,1 "latency / known-item gates at this size" -- $PI run lex --index "$IDX"
step 11-search-bm25 C - 0 "" -- $PC --corpus "$IDX" search "attention is all you need" --mode bm25 -k 3
step 12-graph-stats C - 0 "" -- $PC --corpus "$IDX" graph stats
step 13-plan-census C - 0 "" -- $PI plan --index "$IDX" --gpus 1
step 14-llm-model L - 0 "$LLMP: served id$([ "$MODE" = fast ] && echo '; one json_schema answer')" -- llm_model_check
step 15-enrich-smoke L - $SMOKE_OK "" -- $PI run enrich --index "$IDX" --smoke --endpoint "$LLM"
step 16-enrich L - 0,1 "failed / grounded gates at this size" -- $PI run enrich --index "$IDX" --endpoint "$LLM"
step 17-results-smoke L - $SMOKE_OK "" -- $PI run results --index "$IDX" --smoke --endpoint "$LLM"
step 18-results L - 0,1 "tables_per_paper 2" -- $PI run results --index "$IDX" --endpoint "$LLM"
step 19-find-results L - 0 "" -- $PC --corpus "$IDX" find-results --task "classification" -k 5
step 20-sets-fetch L - 0,1 "litsearch_mteb only (34 MB)" -- $FB sets fetch --index "$IDX" --only litsearch_mteb
step 20b-benchsets L - 0,1 "G150 cannot complete at this size" -- $PI run benchsets --index "$IDX" --endpoint "$LLM"
step 20c-sets-status L - 0 "" -- $FB sets status --index "$IDX"
step 21-embed-status Ge "$IDX" 0 "first start: every pid non-null" -- serve_status_pid "$IDX" $EMB
step 22-rerank-smoke Gr "$IDX" 0 "3.4b: 6/6 within the reference" -- $PI rerank-smoke --index "$IDX" --profile $RR
step 23-embed-a1 Ge "$IDX" 0 "" -- $PI run embed --index "$IDX" --model $A1 --text-form hdr
step 24-embed-a2 Ge "$IDX" 0 "extra arm (not in embedders): 512 dimensions" -- $PI run embed --index "$IDX" --model $A2
step 25-ann-a1 Ge "$IDX" 0,1 "G-ANN on ≈ 3 k vectors" -- $PI run ann --index "$IDX" --model $A1 --text-form hdr --types hnsw,binary,ivfpq
step 26-ann-a2 Ge "$IDX" 0,1 "G-ANN on ≈ 3 k vectors" -- $PI run ann --index "$IDX" --model $A2 --types hnsw,binary,ivfpq
step 27-cards-a1 Ge "$IDX" 0 "" -- $PI run cards --index "$IDX" --model $A1
step 28-cards-a2 Ge "$IDX" 0 "" -- $PI run cards --index "$IDX" --model $A2
step 29-cards-search Ge "$IDX" 0 "" -- $PC --corpus "$IDX" search "gradient boosting" --mode bm25 --target paper --lists card-bm25,chunk-bm25,facet -k 5
step 30-qvecs-a1 Ge "$IDX" 0 "" -- $PI run bench --index "$IDX" --steps qvecs --model $A1
step 31-qvecs-a2 Ge "$IDX" 0 "" -- $PI run bench --index "$IDX" --steps qvecs --model $A2
step 32-bench-1-9 Ge "$IDX" 0 "" -- $PI run bench --index "$IDX" --steps 1-9
step 33-judge L - 0 "judge before step 10" -- $PI run bench --index "$IDX" --steps judge,report "${JUDGE[@]}"
step 34-rerank-smoke-2 Gr "$IDX" 0 "3.14" -- $PI rerank-smoke --index "$IDX" --profile $RR
step 35-bench-10 Gr "$IDX" 0 "" -- $PI run bench --index "$IDX" --steps 10 --rerank-profile $RR
step 36-judge-rr L - 0 "judges the rerank pools" -- $PI run bench --index "$IDX" --steps judge,report "${JUDGE[@]}"
step 37-bench-11 L - 0 "" -- $PI run bench --index "$IDX" --steps 11
step 38-sweeps-S L - 0 "run sweeps --where S smoke (S-A, judge require)" -- $PI run sweeps --index "$IDX" --where S --judge require --only S-A "${JUDGE[@]}"
step 39-sweeps-L L - 0 "sweep run --where L (S-B2)" -- $FB sweep run --index "$IDX" --where L --only S-B2 --judge auto "${JUDGE[@]}"
step 40-sweep-status L - 0 "" -- $FB sweep status --index "$IDX"
step 41-sweep-bundle L - 0 "" -- $FB sweep bundle --index "$IDX" --out "$DIR/sweeps-bundle.tar.gz"
step 42-query-status Gq "$IDX" 0 "embed 0.12 + rerank 0.15 on one GPU" -- env PP_INDEX="$IDX" scripts/serve-model.sh query status
step 43-regress-update Gq "$IDX" 0 "the full build's baseline (query up)" -- $FB regress --index "$IDX" --update
step 44-release Gq "$IDX" 0 "full build: G-PAR / G-REL with full thresholds (advisory)" -- $PI run release --index "$IDX"
step 45-verify-release Gq "$IDX" 0 "" -- $PI verify-release --index "$IDX"
step 46-gate-pilot Gq "$IDX" 0,1 "set minimums at this size" -- $PI gate pilot --index "$IDX"
step 47-regress Gq "$IDX" 0 "" -- $FB regress --index "$IDX"
step 48-report-tar Gq "$IDX" 0 "" -- $PI report --tar --index "$IDX"

# --- the context-sentence arm on a 2-paper subset (runbook 3.5, 5.7's hdr_llm embedding) ------------------------
step 50-ctx-init C - 0 "" -- $PI init --index "$CTX" --config "$CONFIG" --sample 2 --parsed "$DIR/parsed" "${WORKERS[@]}"
for s in inventory bundle meta identity refs chunk; do
  case $s in meta|identity|refs) ok=0,1 ;; *) ok=0 ;; esac
  step "51-ctx-$s" C - $ok "" -- $PI run $s --index "$CTX"
done
step 52-ctx L - 0,1 "2 papers" -- $PI run ctx --index "$CTX" --endpoint "$LLM"
step 53-ctx-embed-hdr Ge "$CTX" 0 "base form first" -- $PI run embed --index "$CTX" --model $A1 --text-form hdr
step 54-ctx-embed-llm Ge "$CTX" 0 "then the adopted form" -- $PI run embed --index "$CTX" --model $A1 --text-form hdr_llm
step 55-ctx-ann-llm Ge "$CTX" 0,1 "" -- $PI run ann --index "$CTX" --model $A1 --text-form hdr_llm --types binary

# --- the sample S2 under the same configuration (section 5.13) -------------------------------------------------
step 60-s2-init C - 0 "" -- $PI init --index "$SMP" --config "$CONFIG" --sample $S2N --sample-of "$IDX" --parsed "$DIR/parsed" "${WORKERS[@]}"
step 61-s2-plan C - 0 "" -- $PI plan --index "$SMP" --gpus 1
for s in inventory bundle meta identity refs chunk lex; do
  case $s in meta|identity|refs|lex) ok=0,1 ;; *) ok=0 ;; esac
  step "62-s2-$s" C - $ok "" -- $PI run $s --index "$SMP"
done
step 63-s2-enrich L - 0,1 "" -- $PI run enrich --index "$SMP" --endpoint "$LLM"
step 64-s2-results L - 0,1 "" -- $PI run results --index "$SMP" --endpoint "$LLM"
step 65-s2-benchsets L - 0,1 "set minimums at $S2N papers" -- $PI run benchsets --index "$SMP" --endpoint "$LLM"
step 66-s2-embed-a1 Ge "$SMP" 0 "" -- $PI run embed --index "$SMP" --model $A1 --text-form hdr
step 67-s2-embed-a2 Ge "$SMP" 0 "" -- $PI run embed --index "$SMP" --model $A2
step 68-s2-ann-a1 Ge "$SMP" 0,1 "" -- $PI run ann --index "$SMP" --model $A1 --text-form hdr
step 69-s2-cards-a1 Ge "$SMP" 0 "" -- $PI run cards --index "$SMP" --model $A1
step 70-s2-qvecs-a1 Ge "$SMP" 0 "" -- $PI run bench --index "$SMP" --steps qvecs --model $A1
step 71-s2-bench-1-9 Ge "$SMP" 0 "" -- $PI run bench --index "$SMP" --steps 1-9
step 72-s2-judge L - 0 "freezes the sample's regression pack" -- $PI run bench --index "$SMP" --steps judge,report "${JUDGE[@]}"
step 73-s2-release C - 0 "--allow-incomplete-sweeps: build 1 was not made from an emitted config" -- $PI run release --index "$SMP" --allow-incomplete-sweeps
step 74-s2-verify C - 0 "" -- $PI verify-release --index "$SMP"

# --- the hand-over (sections 4 / 6: export) and the laptop side (Appendix L: pull --from-dir) --------------------
step 79-export C - 0 "the operator's transfer directory (parts <= 4 GB)" -- $PI export --index "$SMP" --out "$DIR/transfer" --tier T1 --tier T2 --tier T3 --tier T4 --tier B --add "$DIR/sweeps-bundle.tar.gz"
step 80-pull C - 0 "offline import: no ssh, no rsync" -- $PI pull --from-dir "$DIR/transfer" --to "$PUL"
step 81-verify-pulled C - 0 "" -- $PI verify-release --index "$PUL"
step 82-regress-update-pulled Gq "$PUL" 0 "freezes the sample baseline" -- $FB regress --index "$PUL" --update
step 83-regress-pulled Gq "$PUL" 0 "" -- $FB regress --index "$PUL"
step 84-parity-serving Gq "$PUL" 0 "" -- $PI parity --index "$PUL" --serving
step 85-latency Gq "$PUL" 0,1 "G-REL thresholds on the laptop" -- $PI latency --index "$PUL" "${LATN[@]}"
step 86-search-paper Gq "$PUL" 0 "" -- $PC --corpus "$PUL" search "gradient boosting trees" --target paper -k 5
step 87-search-table Gq "$PUL" 0 "" -- $PC --corpus "$PUL" search "top-1 accuracy ImageNet" --target table -k 5
step 88-graph-related Gq "$PUL" 0 "" -- $PC --corpus "$PUL" graph related "$(first_work)" --direction cited-by
[ -f "$DIR/ssh-mode" ] || ssh_mode > "$DIR/ssh-mode"
step 89-remote-status Gq "$PUL" 0 "ssh $(cat "$DIR/ssh-mode")" -- with_ssh env PAPERPARSE_REMOTE=localhost PAPERPARSE_REMOTE_REPO="$REPO" PAPERPARSE_REMOTE_CORPUS="$IDX" scripts/paperparse-corpus-remote serve-status
step 90-remote-search Gq "$PUL" 0 "ssh $(cat "$DIR/ssh-mode")" -- with_ssh env PAPERPARSE_REMOTE=localhost PAPERPARSE_REMOTE_REPO="$REPO" PAPERPARSE_REMOTE_CORPUS="$IDX" scripts/paperparse-corpus-remote search "batch normalization" --target paper -k 5

vllm_stop_all
echo "rehearsal done (--$MODE): $TABLE" >&2
print_table
exit 0
