#!/usr/bin/env bash
# Model servers for the index build and for query time, from serve/profiles.json, on the vLLM
# version pinned in serve/vllm.lock (design §2.3, §4.3; PKG-173).
#
#   scripts/serve-model.sh <profile> start  [--gpus LIST] [--print-cmd]
#   scripts/serve-model.sh <profile> stop   [--gpus LIST]
#   scripts/serve-model.sh <profile> status [--gpus LIST]
#
# Environment (no path of any one machine is written here):
#   PP_VLLM    the virtualenv with the pinned vLLM (start: $PP_VLLM/bin/vllm)
#   PP_MODELS  the directory holding the weights (<dir> of the profile)
#   PP_GPUS    GPU indices, comma-separated (or --gpus); one server per GPU on port_base + index
#   PP_INDEX   the index: logs to $PP_INDEX/logs/, pid files to $PP_INDEX/run/
#              (without an index, e.g. on the laptop: PAPERPARSE_SERVE_DIR instead)
#   optional:  PP_MEM_FRACTION (overrides the profile's), PP_SERVE_TIMEOUT (seconds, default 900),
#              PP_PYTHON (python3 used to read the JSON files)
#
# start: first compares `$PP_VLLM/bin/vllm --version` with serve/vllm.lock and refuses on a
# mismatch; then starts `vllm serve $PP_MODELS/<dir>` per GPU (HF_HUB_OFFLINE=1, 127.0.0.1),
# waits up to 15 minutes for the health URL and prints the endpoint URLs as a JSON list.
# stop: kills the servers by pid file. status: a JSON list of {gpu, port, up, url, pid} for the
# servers this script started (an empty list when none). The composite profile `query` acts on the
# embedder of the index (release.json defaults.embedder, else index.json embedders[0]) and on its
# reranker (release.json defaults.reranker, else index.json reranker; PKG-179; a reranker without a
# serve profile, e.g. a hosted id, is skipped with a warning). start: each member gets
# PP_MEM_FRACTION_EMBED / PP_MEM_FRACTION_RERANK, else (both members) the composite's mem_fractions[role],
# else its own profile's fraction; PP_MEM_FRACTION is ignored here; shares above 0.95 together on one
# GPU are refused (exit 2). start records the members it started in $RUN/<composite>.members; stop /
# status act only on those (whatever the index names now; never on servers started by hand), and stop
# removes the record.
# A profile argument "{model_path}" stands for $PP_MODELS/<dir> (e.g. the checkpoint's chat template).
# A profile whose "status" starts with "unsupported" is refused at start (exit 1, its status_note).
# Exit: 0 ok, 1 failed (version mismatch, a server died or did not come up, unsupported profile),
# 2 usage / unset variable.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
PROFILES=$REPO/serve/profiles.json
LOCKFILE=$REPO/serve/vllm.lock
PY=${PP_PYTHON:-python3}

die() { echo "serve-model: $1" >&2; exit "${2:-1}"; }
usage() { die "usage: serve-model.sh <profile> start|stop|status [--gpus LIST] [--print-cmd]" 2; }
need() { [ -n "${!1:-}" ] || die "$1 is not set ($2)" 2; }

[ $# -ge 2 ] || usage
PROFILE=$1; ACTION=$2; shift 2
GPUS=${PP_GPUS:-}; PRINT_CMD=0
while [ $# -gt 0 ]; do
  case $1 in
    --gpus) [ $# -ge 2 ] || usage; GPUS=$2; shift 2 ;;
    --print-cmd) PRINT_CMD=1; shift ;;
    *) usage ;;
  esac
done
case $ACTION in start|stop|status) ;; *) usage ;; esac
if [ -n "$GPUS" ] && ! [[ $GPUS =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  die "bad GPU list '$GPUS' (--gpus / PP_GPUS: indices like 0,1,2)" 2
fi
[ -f "$PROFILES" ] || die "missing $PROFILES"

# one field of the profile as text (lists and objects as JSON); empty when absent
field() {
  "$PY" - "$PROFILES" "$PROFILE" "$1" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))["profiles"].get(sys.argv[2])
if p is None:
    sys.exit(3)
v = p.get(sys.argv[3])
print("" if v is None else (json.dumps(v) if isinstance(v, (list, dict)) else v))
PY
}
role=$(field role) || die "unknown profile $PROFILE (see $PROFILES)" 2
backend=$(field backend); backend=${backend:-vllm}
pstatus=$(field status)
if [ "$ACTION" = start ] && [[ $pstatus == unsupported* ]]; then
  die "profile $PROFILE is marked $pstatus and is not started: $(field status_note)" 1
fi
[ "$backend" = vllm ] || [ "$role" = composite ] || die "profile $PROFILE has backend $backend; this script starts vLLM profiles only (llama.cpp: start llama-server --embedding --pooling last by hand)" 2

# --- the run directory ---------------------------------------------------------------------------
if [ -n "${PP_INDEX:-}" ]; then
  RUN=$PP_INDEX/run; LOGS=$PP_INDEX/logs
elif [ -n "${PAPERPARSE_SERVE_DIR:-}" ]; then
  RUN=$PAPERPARSE_SERVE_DIR/run; LOGS=$PAPERPARSE_SERVE_DIR/logs
else
  die "PP_INDEX is not set (the index directory; without an index set PAPERPARSE_SERVE_DIR)" 2
fi

# --- composite profile: act on its members ------------------------------------------------------
if [ "$role" = composite ]; then
  members=$("$PY" - "$PROFILES" "$PROFILE" "${PP_INDEX:-}" "$ACTION" "$RUN" \
            "${PP_MEM_FRACTION_EMBED:-}" "${PP_MEM_FRACTION_RERANK:-}" "${PP_MEM_FRACTION:-}" <<'PY'
import json, os, sys
profiles = json.load(open(sys.argv[1]))["profiles"]
prof = profiles[sys.argv[2]]
idx, action, run = sys.argv[3], sys.argv[4], sys.argv[5]
role_env = {"embed": sys.argv[6], "rerank": sys.argv[7]}
if sys.argv[8]:
    print("serve-model: PP_MEM_FRACTION is ignored by the composite profile; use PP_MEM_FRACTION_EMBED / "
          "PP_MEM_FRACTION_RERANK", file=sys.stderr)
embed_p = prof.get("model_profiles") or {}
rerank_p = prof.get("rerank_profiles") or {}
if action in ("stop", "status"):  # the members this composite started (its record), not what the index names now
    try:
        recorded = open(os.path.join(run, f"{sys.argv[2]}.members")).read().split()
    except OSError:
        recorded = []
    known = set(embed_p.values()) | set(rerank_p.values())
    for name in dict.fromkeys(recorded):
        if name in known:
            print(name, "-")
    sys.exit(0)


def pick(rel_key, idx_key, first=False):
    if not idx:
        return None
    try:
        v = (json.load(open(os.path.join(idx, "release.json"))).get("defaults") or {}).get(rel_key)
    except (OSError, ValueError, AttributeError):
        v = None
    if v:
        return v
    try:
        v = json.load(open(os.path.join(idx, "index.json"))).get(idx_key)
    except (OSError, ValueError, AttributeError):
        v = None
    if first:
        v = v[0] if isinstance(v, list) and v else None
    return v if isinstance(v, str) and v else None


model = pick("embedder", "embedders", first=True)
if not model:
    sys.exit(4)
m = embed_p.get(model.split("@")[0])
if not m:
    sys.exit(5)
out = [(m, "embed")]
rr = pick("reranker", "reranker")
if rr:
    r = rerank_p.get(rr)
    if r:
        out.append((r, "rerank"))
    else:
        print(f"serve-model: the index's reranker {rr} has no serve profile (rerank_profiles of {sys.argv[2]}); "
              f"starting the embedder alone", file=sys.stderr)
shares = prof.get("mem_fractions") or {}
total, lines = 0.0, []
for name, role in out:
    f = role_env[role] or (str(shares[role]) if len(out) > 1 and role in shares else "")
    try:
        total += float(f or profiles[name].get("mem_fraction") or 0)
    except ValueError:
        print(f"serve-model: bad memory fraction {f!r} for {role}", file=sys.stderr)
        sys.exit(2)
    lines.append(f"{name} {f or '-'}")
if total > 0.95 + 1e-9:
    print(f"serve-model: the members' memory fractions sum to {total:.2f} on one GPU (> 0.95); lower "
          f"PP_MEM_FRACTION_EMBED / PP_MEM_FRACTION_RERANK", file=sys.stderr)
    sys.exit(7)
print("\n".join(lines))
PY
) || { rc=$?; [ "$rc" = 7 ] && exit 2; [ "$rc" = 2 ] && exit 2
       die "profile $PROFILE: no embedder named in \$PP_INDEX/release.json defaults.embedder or index.json embedders (PP_INDEX must point at the index)" 2; }
  args=(); [ -n "$GPUS" ] && args+=(--gpus "$GPUS"); [ "$PRINT_CMD" = 1 ] && args+=(--print-cmd)
  record=$RUN/$PROFILE.members
  if [ "$ACTION" = start ] && [ "$PRINT_CMD" = 0 ]; then  # before starting: a failed start can still be stopped
    mkdir -p "$RUN"
    { [ -f "$record" ] && cat "$record"; while read -r m _; do [ -n "$m" ] && echo "$m"; done <<< "$members"; } \
      | sort -u > "$record.tmp" && mv "$record.tmp" "$record"
  fi
  out="["; sep=""
  while read -r m mfrac; do
    [ -n "$m" ] || continue
    if [ "$mfrac" = - ]; then
      r=$(env -u PP_MEM_FRACTION bash "$0" "$m" "$ACTION" "${args[@]}") || exit $?
    else
      r=$(env PP_MEM_FRACTION="$mfrac" bash "$0" "$m" "$ACTION" "${args[@]}") || exit $?
    fi
    if [ "$ACTION" = stop ] || [ "$PRINT_CMD" = 1 ]; then echo "$r"; continue; fi
    inner=${r#[}; inner=${inner%]}
    [ -n "$inner" ] && { out="$out$sep$inner"; sep=","; }
  done <<< "$members"
  [ "$ACTION" = stop ] && rm -f "$record"
  [ "$ACTION" = stop ] || [ "$PRINT_CMD" = 1 ] || echo "$out]"
  exit 0
fi

port_base=$(field port_base)
health=$(field health); health=${health:-/health}

pidfile() { echo "$RUN/$PROFILE-gpu$1.pid"; }
is_up() { curl -sf -m 3 "http://127.0.0.1:$1$health" >/dev/null 2>&1; }
alive() { [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; }
# the kernel's start time of a process (field 22 of /proc/<pid>/stat, after the command name)
starttime() { local st; st=$(cat "/proc/$1/stat" 2>/dev/null) || return 1; st=${st##*) }; set -- $st; echo "${20}"; }
# A pid file holds "<pid> <start time>". server_pid FILE PORT prints the pid only when that process
# still is our server: same start time, a command line holding vllm and "--port PORT". Anything
# else (a reused pid, a hand-edited file, a non-numeric pid) removes the file and signals nothing.
server_pid() {
  local f=$1 port=$2 pid st now cmd
  [ -f "$f" ] || return 1
  read -r pid st _ < "$f" || true
  if ! [[ ${pid:-} =~ ^[0-9]+$ ]] || ! [[ ${st:-} =~ ^[0-9]+$ ]]; then
    echo "serve-model: $f does not hold '<pid> <start time>'; removed, nothing signalled" >&2
    rm -f "$f"; return 1
  fi
  now=$(starttime "$pid") || now=""
  cmd=$( { tr '\0' ' ' < "/proc/$pid/cmdline"; } 2>/dev/null) || cmd=""  # the shell's redirect error too
  if [ "$now" != "$st" ] || [[ $cmd != *vllm* ]] || [[ " $cmd " != *" --port $port "* ]]; then
    rm -f "$f"; return 1  # not our server any more (it exited, or the pid was reused)
  fi
  echo "$pid"
}
# signal the server's process group (setsid makes the server its leader), else the process
signal_server() {
  local sig=$1 pid=$2 pgid
  pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
  if [ "$pgid" = "$pid" ]; then kill "-$sig" -- "-$pid" 2>/dev/null || true; else kill "-$sig" "$pid" 2>/dev/null || true; fi
}

# GPUs with a pid file of this profile
known_gpus() {
  local f g
  for f in "$RUN/$PROFILE"-gpu*.pid; do
    [ -e "$f" ] || continue
    g=${f##*-gpu}; g=${g%.pid}
    echo "$g"
  done
}

status_json() {
  local list g port pid up out sep
  if [ -n "$GPUS" ]; then list=${GPUS//,/ }; else list=$(known_gpus); fi
  out="["; sep=""
  for g in $list; do
    port=$((port_base + g))
    pid=$(server_pid "$(pidfile "$g")" "$port") || pid=""
    up=false; is_up "$port" && up=true
    if [ "$up" = false ] && [ -z "$pid" ]; then continue; fi
    out="$out$sep{\"gpu\": $g, \"port\": $port, \"up\": $up, \"url\": \"http://127.0.0.1:$port/v1\", \"pid\": ${pid:-null}}"
    sep=", "
  done
  echo "$out]"
}

case $ACTION in
  status)
    status_json
    exit 0 ;;
  stop)
    stopped=()
    for g in $(if [ -n "$GPUS" ]; then echo "${GPUS//,/ }"; else known_gpus; fi); do
      f=$(pidfile "$g"); [ -f "$f" ] || continue
      if pid=$(server_pid "$f" "$((port_base + g))"); then
        signal_server TERM "$pid"
        for _ in $(seq 60); do alive "$pid" || break; sleep 0.5; done
        alive "$pid" && signal_server KILL "$pid"
        stopped+=("$g")
      fi
      rm -f "$f"
    done
    echo "{\"profile\": \"$PROFILE\", \"stopped_gpus\": [$(IFS=,; echo "${stopped[*]:-}")]}"
    exit 0 ;;
esac

# --- start ----------------------------------------------------------------------------------------
need PP_VLLM "the virtualenv with the vLLM version of serve/vllm.lock"
[ -f "$LOCKFILE" ] || die "missing $LOCKFILE"
want=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["vllm"])' "$LOCKFILE")
[ -x "$PP_VLLM/bin/vllm" ] || die "no vllm executable in \$PP_VLLM/bin (PP_VLLM=$PP_VLLM)"
have=$("$PP_VLLM/bin/vllm" --version 2>/dev/null | tail -n 1 | tr -d '[:space:]') || have=""
[ "$have" = "$want" ] || die "vLLM version mismatch: installed ${have:-unknown} in \$PP_VLLM, serve/vllm.lock pins $want; install vllm==$want into \$PP_VLLM"
need PP_MODELS "the directory with the model weights"
[ -n "$GPUS" ] || die "PP_GPUS is not set (GPU indices, comma-separated, or --gpus LIST)" 2
dir=$(field dir); served=$(field served_model_name)
mem=${PP_MEM_FRACTION:-$(field mem_fraction)}
model_path=$PP_MODELS/$dir
mapfile -t extra < <("$PY" -c 'import json,sys; [print(a.replace("{model_path}", sys.argv[2])) for a in json.loads(sys.argv[1] or "[]")]' "$(field args)" "$model_path")

cmd_for() {  # the serve command for GPU $1, one argument per line
  local port=$((port_base + $1))
  printf '%s\n' "$PP_VLLM/bin/vllm" serve "$model_path" --host 127.0.0.1 --port "$port" \
    --served-model-name "$served" --gpu-memory-utilization "$mem" "${extra[@]}"
}

if [ "$PRINT_CMD" = 1 ]; then
  for g in ${GPUS//,/ }; do
    mapfile -t c < <(cmd_for "$g")
    printf 'CUDA_VISIBLE_DEVICES=%s HF_HUB_OFFLINE=1' "$g"; printf ' %q' "${c[@]}"; printf '\n'
  done
  exit 0
fi

[ -f "$model_path/config.json" ] || die "no weights in \$PP_MODELS/$dir (download $(field hf_id) at revision $(field revision))"
rev=$(field revision)
meta=$model_path/.cache/huggingface/download/config.json.metadata
got=$(head -n 1 "$meta" 2>/dev/null || true)
[ "$got" = "$rev" ] || echo "serve-model: WARNING weights in \$PP_MODELS/$dir are at revision ${got:-unknown}, the profile pins $rev" >&2
mkdir -p "$RUN" "$LOGS"
for g in ${GPUS//,/ }; do
  port=$((port_base + g)); f=$(pidfile "$g")
  if is_up "$port"; then echo "serve-model: $PROFILE already up on GPU $g :$port" >&2; continue; fi
  if pid=$(server_pid "$f" "$port"); then echo "serve-model: $PROFILE starting on GPU $g (pid $pid)" >&2; continue; fi
  mapfile -t c < <(cmd_for "$g")
  log=$LOGS/$PROFILE-gpu$g.log
  echo "=== serve-model $PROFILE gpu $g vllm $have: ${c[*]}" >> "$log"
  CUDA_VISIBLE_DEVICES=$g HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
    setsid nohup "${c[@]}" >> "$log" 2>&1 < /dev/null &
  pid=$!
  st=""; for _ in 1 2 3 4 5; do st=$(starttime "$pid") && [ -n "$st" ] && break; sleep 0.1; done
  if [ -z "$st" ]; then  # without a start time the pid file could later name another process
    signal_server KILL "$pid"
    die "could not read the start time of the server on GPU $g (pid $pid, exited at once?); see $log"
  fi
  echo "$pid $st" > "$f"
  echo "serve-model: started $PROFILE on GPU $g :$port (pid $!, log $log)" >&2
done

timeout=${PP_SERVE_TIMEOUT:-900}
t0=$SECONDS
for g in ${GPUS//,/ }; do
  port=$((port_base + g)); f=$(pidfile "$g")
  spid=""; [ -f "$f" ] && { read -r spid _ < "$f" || spid=""; }
  until is_up "$port"; do
    alive "$spid" || die "the server on GPU $g exited; see $LOGS/$PROFILE-gpu$g.log (tail -50)"
    [ $((SECONDS - t0)) -lt "$timeout" ] || die "the server on GPU $g did not answer $health within ${timeout} s; see $LOGS/$PROFILE-gpu$g.log"
    sleep 2
  done
done
out="["; sep=""
for g in ${GPUS//,/ }; do out="$out$sep\"http://127.0.0.1:$((port_base + g))/v1\""; sep=", "; done
echo "$out]"
