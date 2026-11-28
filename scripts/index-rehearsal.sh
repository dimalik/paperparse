#!/usr/bin/env bash
# The laptop rehearsal of docs/RUNBOOK-h100-index-85k.md (PKG-20261127-185): the runbook's commands, typed as the
# operator types them, on the open fold papers with small models. Never run on the server.
#
#   scripts/index-rehearsal.sh DIR        run (or resume) the rehearsal in DIR (new or a previous rehearsal's)
#   scripts/index-rehearsal.sh --help     this text
#
# Environment:
#   PP_REHEARSAL_PARSES  a directory of parsed open-fold papers (one sub-directory per PDF with its parse JSON,
#                        Markdown and figures). Only directories whose first page carries an arXiv stamp are used;
#                        each becomes DIR/parsed/<arXiv id><version>.chandra/. Paths naming a blind split are refused.
#   PP_VLLM, PP_MODELS   the pinned vLLM environment (serve/vllm.lock) and the weights directory holding
#                        Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B at their profiles' revisions.
#   PP_REHEARSAL_LLM     the LLM base URL (default http://127.0.0.1:9931/v1, the laptop's llama-server Qwen; its
#                        /v1/models must list the served_model_name of serve/profiles.json llm-laptop-gguf).
#
# The GPU holds either the local Qwen (LLM steps) or the small vLLM servers (embedding / rerank steps), not both.
# The script runs every step it can in the current GPU state; when the next step needs the other state it stops its
# own vLLM servers (when the LLM is next), prints NEXT: (stop / start the local Qwen) and exits 3. Run it again after
# doing that: finished steps are skipped (DIR/rehearsal.tsv). Expect about ten switches (from a stopped Qwen).
#
# Builds: DIR/index (the fold papers as a full build: no sample; two arms, the 0.6B embedder at 1 024 and at 512
# dimensions; the 0.6B reranker; reduced query sets), DIR/sample (--sample 10 --sample-of DIR/index), DIR/pulled (the
# sample pulled through rsync on local paths: `ssh localhost` when key-based login works, else a stub ssh in DIR/bin
# that runs the command here; the table says which). Each step's stdout / stderr: DIR/logs/<step>.{out,err}.
# Table: DIR/rehearsal.tsv (step, phase, seconds, exit, expected exits, verdict, note).
# Exit: 0 every step done with an expected exit code; 3 a GPU switch is needed (NEXT: …); 1 a step exited with an
# unexpected code (the table and its log name it); 2 usage.
set -u

usage() { sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; }
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  "") usage >&2; exit 2 ;;
esac

REPO=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
DIR=$(mkdir -p "$1" && cd "$1" && pwd) || { echo "rehearsal: cannot create $1" >&2; exit 2; }
: "${PP_REHEARSAL_PARSES:?set PP_REHEARSAL_PARSES (the parsed open-fold papers)}"
: "${PP_VLLM:?set PP_VLLM (the pinned vLLM environment)}"
: "${PP_MODELS:?set PP_MODELS (the weights directory)}"
LLM=${PP_REHEARSAL_LLM:-http://127.0.0.1:9931/v1}
LLM_HEALTH=${LLM%/v1}/health
IDX=$DIR/index; SMP=$DIR/sample; PUL=$DIR/pulled
TABLE=$DIR/rehearsal.tsv; LOGS=$DIR/logs
mkdir -p "$LOGS"
[ -f "$TABLE" ] || printf 'step\tphase\tseconds\texit\texpected\tverdict\tnote\n' > "$TABLE"
cd "$REPO" || exit 2
export PP_VLLM PP_MODELS PP_GPUS=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset OPENROUTER_API_KEY
EMB=embed-qwen3-0.6b; RR=rerank-qwen3-0.6b; A1=qwen3-embedding-0.6b; A2=qwen3-embedding-0.6b@512
PI=scripts/paperparse-index; FB=scripts/paperparse-findbench; PC=scripts/paperparse-corpus

done_step() { awk -F'\t' -v s="$1" '$1 == s && ($6 == "ok" || $6 == "expected") {f=1} END {exit !f}' "$TABLE"; }
llm_up() { curl -sf -m 3 "$LLM_HEALTH" >/dev/null 2>&1; }
vllm_stop_all() {
  local i
  for i in "$IDX" "$SMP" "$PUL"; do
    [ -d "$i/run" ] || continue
    for p in query $EMB $RR; do PP_INDEX=$i scripts/serve-model.sh $p stop >/dev/null 2>&1 || true; done
  done
}
need_phase() {  # G: the vLLM servers (Qwen down); L: the local Qwen (our servers down)
  if [ "$1" = G ] && llm_up; then
    echo "NEXT: stop the local Qwen server (it holds the GPU), then run: scripts/index-rehearsal.sh $DIR" >&2
    exit 3
  fi
  if [ "$1" = L ]; then
    vllm_stop_all
    if ! llm_up; then
      echo "NEXT: start the local Qwen server on ${LLM%/v1} (our vLLM servers are stopped), then run: scripts/index-rehearsal.sh $DIR" >&2
      exit 3
    fi
  fi
}
# step ID PHASE EXPECTED NOTE -- COMMAND…   (EXPECTED: allowed exit codes, comma-separated; the first is the normal one)
step() {
  local id=$1 phase=$2 expected=$3 note=$4; shift 5
  done_step "$id" && return 0
  [ "$phase" = C ] || need_phase "$phase"
  echo "=== $id: $*" >&2
  local t0=$SECONDS rc verdict
  "$@" > "$LOGS/$id.out" 2> "$LOGS/$id.err"; rc=$?
  if [ "$rc" = "${expected%%,*}" ]; then verdict=ok
  elif [[ ",$expected," == *",$rc,"* ]]; then verdict=expected
  else verdict=UNEXPECTED; fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$id" "$phase" $((SECONDS - t0)) "$rc" "$expected" "$verdict" "$note" >> "$TABLE"
  echo "    exit $rc ($verdict, $((SECONDS - t0)) s)" >&2
  if [ "$verdict" = UNEXPECTED ]; then
    echo "rehearsal: step $id exited $rc (expected $expected); see $LOGS/$id.err" >&2
    tail -n 20 "$LOGS/$id.err" >&2
    exit 1
  fi
}
llm_model_check() {  # the LLM serves the laptop profile's model id
  local want got
  want=$(.venv/bin/python -c 'import json;print(json.load(open("serve/profiles.json"))["profiles"]["llm-laptop-gguf"]["served_model_name"])')
  got=$(curl -sf -m 10 "$LLM/models" | .venv/bin/python -c 'import json,sys;print("\n".join(str(m.get("id")) for m in json.load(sys.stdin).get("data") or []))') || return 5
  echo "served: $got; profile llm-laptop-gguf: $want"
  grep -qxF "$want" <<< "$got" || { echo "restart the local Qwen with --alias $want" >&2; return 1; }
}
stage_parses() {  # the open fold papers as <arXiv id><version>.chandra directories
  PYTHONPATH=src .venv/bin/python - "$PP_REHEARSAL_PARSES" "$DIR/parsed" <<'PY'
import json, re, shutil, sys
from pathlib import Path
from paperparse_ext.lit.local import first_page_ids
src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
if re.search(r"gold_gen|gold_shadow|blind|fold[-_]?c\b", str(src), re.I):
    sys.exit(f"refused: {src} names a blind split")
dst.mkdir(parents=True, exist_ok=True)
n = skipped = 0
for d in sorted(p for p in src.iterdir() if p.is_dir()):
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
print(json.dumps({"papers": n, "skipped": skipped, "parsed": str(dst)}))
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
serve() { PP_INDEX=$1 PP_MEM_FRACTION=${3:-0.30} scripts/serve-model.sh "$2" start; }
serve_status_pid() { PP_INDEX=$1 scripts/serve-model.sh "$2" status | .venv/bin/python -c 'import json,sys; s=json.load(sys.stdin); print(s); sys.exit(0 if s and all(e.get("pid") for e in s) else 1)'; }
first_work() { $PC --corpus "$PUL" list | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["papers"][0]["paper_id"])'; }
run_sweeps_L() { $FB sweep run --index "$IDX" --where L --only S-B2 --only S-A --judge auto --endpoint "$LLM"; }

# --- the build of the fold papers (sections 2-3 of the runbook, as a full build) -------------------------------
step 00-stage C 0 "open fold papers with an arXiv stamp" -- stage_parses
step 01-init C 0 "" -- $PI init --index "$IDX" --config configs/index-rehearsal.json --parsed "$DIR/parsed" --workers 4
step 02-preflight C 0 "--min-free-gb 2: the laptop disk" -- $PI preflight --index "$IDX" --min-free-gb 2
step 03-plan C 0 "" -- $PI plan --index "$IDX" --gpus 1
step 04-inventory C 0 "" -- $PI run inventory --index "$IDX"
step 05-bundle C 0 "" -- $PI run bundle --index "$IDX"
step 06-meta C 0,1 "export.arxiv.org; found_share on 28 ids" -- $PI run meta --index "$IDX"
step 07-identity C 0,1 "quality gates at this size" -- $PI run identity --index "$IDX"
step 08-refs C 0,1 "precision gates at this size" -- $PI run refs --index "$IDX"
step 09-chunk C 0 "" -- $PI run chunk --index "$IDX"
step 10-lex C 0,1 "latency / known-item gates at this size" -- $PI run lex --index "$IDX"
step 11-search-bm25 C 0 "" -- $PC --corpus "$IDX" search "attention is all you need" --mode bm25 -k 3
step 12-graph-stats C 0 "" -- $PC --corpus "$IDX" graph stats
step 13-plan-census C 0 "" -- $PI plan --index "$IDX" --gpus 1
step 14-llm-model L 0 "laptop llama-server id" -- llm_model_check
step 15-enrich-smoke L 0 "" -- $PI run enrich --index "$IDX" --smoke --endpoint "$LLM"
step 16-enrich L 0,1 "failed / grounded gates on 28 papers" -- $PI run enrich --index "$IDX" --endpoint "$LLM"
step 17-results-smoke L 0 "" -- $PI run results --index "$IDX" --smoke --endpoint "$LLM"
step 18-results L 0,1 "tables_per_paper 2" -- $PI run results --index "$IDX" --endpoint "$LLM"
step 19-find-results L 0 "" -- $PC --corpus "$IDX" find-results --task "classification" -k 5
step 20-benchsets L 0,1 "G150 cannot complete on 28 works" -- $PI run benchsets --index "$IDX" --endpoint "$LLM"
step 21-embed-start G 0 "PP_MEM_FRACTION 0.30" -- serve "$IDX" $EMB
step 22-embed-status G 0 "first start: every pid non-null" -- serve_status_pid "$IDX" $EMB
step 23-embed-a1 G 0 "" -- $PI run embed --index "$IDX" --model $A1
step 24-embed-a2 G 0 "second arm: 512 dimensions" -- $PI run embed --index "$IDX" --model $A2
step 25-ann-a1 G 0,1 "G-ANN on ≈ 3 k vectors" -- $PI run ann --index "$IDX" --model $A1 --types hnsw,binary,ivfpq
step 26-ann-a2 G 0,1 "G-ANN on ≈ 3 k vectors" -- $PI run ann --index "$IDX" --model $A2 --types hnsw,binary,ivfpq
step 27-cards-a1 G 0 "" -- $PI run cards --index "$IDX" --model $A1
step 28-cards-a2 G 0 "" -- $PI run cards --index "$IDX" --model $A2
step 29-cards-search G 0 "" -- $PC --corpus "$IDX" search "gradient boosting" --mode bm25 --target paper --lists card-bm25,chunk-bm25,facet -k 5
step 30-qvecs-a1 G 0 "" -- $PI run bench --index "$IDX" --steps qvecs --model $A1
step 31-qvecs-a2 G 0 "" -- $PI run bench --index "$IDX" --steps qvecs --model $A2
step 32-bench-1-9 G 0 "" -- $PI run bench --index "$IDX" --steps 1-9
step 33-judge L 0 "judge before step 10" -- $PI run bench --index "$IDX" --steps judge,report --endpoint "$LLM"
step 34-rerank-start G 0 "" -- serve "$IDX" $RR
step 35-rerank-smoke G 0 "6/6 within the reference" -- $PI rerank-smoke --index "$IDX" --profile $RR
step 36-bench-10 G 0 "" -- $PI run bench --index "$IDX" --steps 10 --rerank-profile $RR
step 37-judge-rr L 0 "judges the rerank pools" -- $PI run bench --index "$IDX" --steps judge,report --endpoint "$LLM"
step 38-bench-11 L 0 "" -- $PI run bench --index "$IDX" --steps 11
step 39-sweeps-L L 0 "two sweeps, where L" -- run_sweeps_L
step 40-sweep-status L 0 "" -- $FB sweep status --index "$IDX"
step 41-sweep-bundle L 0 "" -- $FB sweep bundle --index "$IDX" --out "$DIR/sweeps-bundle.tar.gz"
step 42-query-start G 0 "embed 0.12 + rerank 0.15 on one GPU" -- env PP_INDEX="$IDX" PP_MEM_FRACTION_EMBED=0.12 PP_MEM_FRACTION_RERANK=0.15 scripts/serve-model.sh query start
step 43-query-status G 0 "" -- env PP_INDEX="$IDX" scripts/serve-model.sh query status
step 44-release G 0 "full build: G-PAR / G-REL with full thresholds (advisory)" -- $PI run release --index "$IDX"
step 45-verify-release G 0 "" -- $PI verify-release --index "$IDX"
step 46-gate-pilot G 0,1 "set minimums at this size" -- $PI gate pilot --index "$IDX"
step 47-regress-update G 0 "the full build's baseline" -- $FB regress --index "$IDX" --update
step 48-regress G 0 "" -- $FB regress --index "$IDX"
step 49-report-tar G 0 "" -- $PI report --tar --index "$IDX"
step 50-query-stop G 0 "" -- env PP_INDEX="$IDX" scripts/serve-model.sh query stop

# --- the sample S2 under the same configuration (section 5.13) -------------------------------------------------
step 51-s2-init C 0 "" -- $PI init --index "$SMP" --config configs/index-rehearsal.json --sample 10 --sample-of "$IDX" --parsed "$DIR/parsed"
step 52-s2-plan C 0 "" -- $PI plan --index "$SMP" --gpus 1
for s in inventory bundle meta identity refs chunk lex; do
  case $s in meta|identity|refs|lex) ok=0,1 ;; *) ok=0 ;; esac
  step "53-s2-$s" C $ok "" -- $PI run $s --index "$SMP"
done
step 54-s2-enrich L 0,1 "" -- $PI run enrich --index "$SMP" --endpoint "$LLM"
step 55-s2-results L 0,1 "" -- $PI run results --index "$SMP" --endpoint "$LLM"
step 56-s2-benchsets L 0,1 "set minimums at 10 papers" -- $PI run benchsets --index "$SMP" --endpoint "$LLM"
step 57-s2-embed-start G 0 "" -- serve "$SMP" $EMB
step 58-s2-embed-a1 G 0 "" -- $PI run embed --index "$SMP" --model $A1
step 59-s2-embed-a2 G 0 "" -- $PI run embed --index "$SMP" --model $A2
step 60-s2-ann-a1 G 0,1 "" -- $PI run ann --index "$SMP" --model $A1
step 61-s2-cards-a1 G 0 "" -- $PI run cards --index "$SMP" --model $A1
step 62-s2-qvecs-a1 G 0 "" -- $PI run bench --index "$SMP" --steps qvecs --model $A1
step 63-s2-bench-1-9 G 0 "" -- $PI run bench --index "$SMP" --steps 1-9
step 64-s2-judge L 0 "freezes the sample's regression pack" -- $PI run bench --index "$SMP" --steps judge,report --endpoint "$LLM"
step 65-s2-release C 0 "--allow-incomplete-sweeps: build 1 was not made from an emitted config" -- $PI run release --index "$SMP" --allow-incomplete-sweeps
step 66-s2-verify C 0 "" -- $PI verify-release --index "$SMP"

# --- the laptop side (Appendix L) ------------------------------------------------------------------------------
[ -f "$DIR/ssh-mode" ] || ssh_mode > "$DIR/ssh-mode"
step 67-pull C 0 "ssh $(cat "$DIR/ssh-mode")" -- with_ssh $PI pull --from "localhost:$SMP" --to "$PUL"
step 68-verify-pulled C 0 "" -- $PI verify-release --index "$PUL"
step 69-query-start-pulled G 0 "" -- env PP_INDEX="$PUL" PP_MEM_FRACTION_EMBED=0.12 PP_MEM_FRACTION_RERANK=0.15 scripts/serve-model.sh query start
step 70-regress-update-pulled G 0 "freezes the sample baseline" -- $FB regress --index "$PUL" --update
step 71-regress-pulled G 0 "" -- $FB regress --index "$PUL"
step 72-parity-serving G 0 "" -- $PI parity --index "$PUL" --serving
step 73-latency G 0,1 "G-REL thresholds on the laptop" -- $PI latency --index "$PUL"
step 74-search-paper G 0 "" -- $PC --corpus "$PUL" search "gradient boosting trees" --target paper -k 5
step 75-search-table G 0 "" -- $PC --corpus "$PUL" search "top-1 accuracy ImageNet" --target table -k 5
step 76-graph-related G 0 "" -- $PC --corpus "$PUL" graph related "$(first_work)" --direction cited-by
step 77-remote-status G 0 "ssh $(cat "$DIR/ssh-mode")" -- with_ssh env PAPERPARSE_REMOTE=localhost PAPERPARSE_REMOTE_REPO="$REPO" PAPERPARSE_REMOTE_CORPUS="$IDX" scripts/paperparse-corpus-remote serve-status
step 78-remote-search G 0 "ssh $(cat "$DIR/ssh-mode")" -- with_ssh env PAPERPARSE_REMOTE=localhost PAPERPARSE_REMOTE_REPO="$REPO" PAPERPARSE_REMOTE_CORPUS="$IDX" scripts/paperparse-corpus-remote search "batch normalization" --target paper -k 5
step 79-query-stop-pulled G 0 "" -- env PP_INDEX="$PUL" scripts/serve-model.sh query stop

vllm_stop_all
echo "rehearsal done: $TABLE" >&2
column -t -s $'\t' "$TABLE" >&2 2>/dev/null || cat "$TABLE" >&2
exit 0
