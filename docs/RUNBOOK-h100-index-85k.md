# Runbook: build the search index of the parsed arXiv papers on the H100 machine (paperparse)

You are building the search index over the papers you parsed with the bulk-parse runbook. Two visits:
**visit 1** builds a pilot on 5 000 of the papers, measures every option and writes one transfer directory (reports
and a sample) that you hand to the owner; **visit 2** (weeks later, after the owner's review) builds the full index
from a committed configuration and writes a second transfer directory (reports and a second sample). The full index
stays on this machine.

Every step below is one block of commands followed by four lines:
**Takes** (wall time on this machine), **Writes** (what appears), **Check** (how you know it worked) and
**If it fails** (what to do and what to send). Type the commands exactly as written, in order, from the
repository checkout (`cd $PP_REPO`). The `scripts/paperparse-*` commands print one JSON object on stdout and
readable lines on stderr; the exit code is what the checks name (`echo $?` right after a command prints it).

Section list: 0 rules · 1 variables · 2 setup · 3 visit 1 (pilot) · 4 send back after visit 1 ·
5 visit 2 (full) · 6 send back after visit 2 · 7 the owner's queries · 8 failures · 9 time and disk ·
Appendix L (owner's laptop, not for you).

## 0. Hard rules

- Keys: this machine provides its API keys through its own environment (`OPENROUTER_API_KEY` for OpenRouter), and its
  harness skill makes the provider batch calls with its own settings. Never type, store or print a key. The only step
  that names one is the optional 3.16: it checks that the OpenRouter key is present (printing only "present" or
  "absent"; it is used only for an advisory parity sample).
- No SSH either way: nothing here connects to the owner's laptop, and the owner does not connect here. Code and
  configuration arrive through GitHub (`git fetch`); what goes back is the directory that `paperparse-index export`
  writes (sections 4 and 6), which you hand to the owner on any medium (its parts are below 4 GB, so FAT / exFAT
  media work). Failure archives (8.4) go the same way: the files in `$PP_OUT`, by hand.
- Never edit, move or delete files under `$PP_PARSED` (the parse output) once `run bundle` has run.
- One stage at a time. A second `run` while one is active stops with exit 4; wait for the first.
- Never delete anything inside an index directory by hand. A stage that must start over is run again with
  `--redo` only where this runbook says so. Never use `--force`.
- The parsing environment of the bulk-parse runbook is not used and not modified. The model servers run from
  the new environment `$PP_VLLM` (step 2.3) only.
- Model names are fixed by this runbook (visit 1) or by the committed configuration (visit 2); you never
  choose one.
- When a check fails and the step does not say what to do: stop, make the failure archive (8.4) and send it.

## 1. Variables

```bash
export PP_REPO=/path/to/paperparse              # the checkout used for the bulk parse
export PP_PARSED=/path/to/parse/out              # the root holding the parsed paper directories (depth ≤ 3)
export PP_INDEX=/path/to/index-pilot             # visit 1: new and empty; visit 2: see 5.3
export PP_SAMPLE=/path/to/index-sample-s2        # visit 2 only: new and empty
export PP_MODELS=/path/to/weights                # model weights (≈ 140 GB)
export PP_VLLM=/path/to/env-vllm-index           # the new environment for the model servers (step 2.3)
export PP_OUT=/path/to/send-back                 # what goes back to the owner is collected here (sections 4, 6, 8.4)
export PP_GPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
export PP_EXPECTED=85000                         # the number of papers you believe were parsed
llm_eps() { scripts/serve-model.sh llm-qwen3.8-27b status | python3 -c 'import json,sys; print(" ".join("--endpoint " + r["url"] for r in json.load(sys.stdin) if r["up"]))'; }
cd $PP_REPO && mkdir -p $PP_OUT && env | grep '^PP_' | sort
```
**Takes:** seconds. Put the `export` lines and the `llm_eps` line in a file (the *variables file*) and `source` it in
every new shell; in visit 2 the variables file also gets the lines named in 5.3.
**Writes:** nothing but `$PP_OUT`.
**Check:** the last command prints the nine `PP_` lines with your paths; `PP_GPUS` lists 32 GPUs.
**If it fails:** a path is wrong: fix the `export` line and run the block again.

`llm_eps` prints the URLs of the running LLM servers as `--endpoint` options; the judging steps use it.

## 2. Setup (visit 1)

### 2.1 Code at the tag the owner named

```bash
cd $PP_REPO && git fetch --tags && git checkout index-85k-r1 && git log -1 --format='%h %d'
```
**Takes:** under a minute.
**Writes:** the working tree at tag `index-85k-r1`.
**Check:** the last line shows `tag: index-85k-r1`.
**If it fails:** "pathspec did not match": the tag is not pushed yet; stop and tell the owner. Local changes block the
checkout: stop and send `git status --short`.

### 2.2 Python packages and the tests

```bash
.venv/bin/pip install -e '.[dev,index,bench]'
.venv/bin/python -m pytest tests_ext -q -x -p no:cacheprovider -m "not slow"
```
**Takes:** 2–5 min for the install, 10–20 min for the tests (CPU only; they make no request).
**Writes:** packages in `.venv`.
**Check:** the last test line says `N passed` (some `skipped` are fine) and no `failed` or `error`.
**If it fails:** stop; send the last 60 lines of the test output.

### 2.3 The pinned vLLM in its own environment

```bash
python3.12 -m venv $PP_VLLM && $PP_VLLM/bin/pip install "vllm==$(python3 -c 'import json;print(json.load(open("serve/vllm.lock"))["vllm"])')"
$PP_VLLM/bin/vllm --version | tail -n 1
python3 -c 'import json;print(json.load(open("serve/vllm.lock"))["vllm"])'
```
**Takes:** 5–10 min (≈ 8 GB of packages).
**Writes:** the new environment `$PP_VLLM`.
**Check:** the last two lines print the same version.
**If it fails:** two different versions: run the first line's `pip install` again; still different: stop and send both
lines and the last 30 lines of the pip output.

### 2.4 Model weights (pinned revisions)

```bash
$PP_VLLM/bin/hf download Qwen/Qwen3-Embedding-0.6B --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 --local-dir $PP_MODELS/Qwen3-Embedding-0.6B
$PP_VLLM/bin/hf download Qwen/Qwen3-Embedding-4B --revision 5cf2132abc99cad020ac570b19d031efec650f2b --local-dir $PP_MODELS/Qwen3-Embedding-4B
$PP_VLLM/bin/hf download Qwen/Qwen3-Embedding-8B --revision 1d8ad4ca9b3dd8059ad90a75d4983776a23d44af --local-dir $PP_MODELS/Qwen3-Embedding-8B
$PP_VLLM/bin/hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir $PP_MODELS/Qwen3.8-27B
$PP_VLLM/bin/hf download Qwen/Qwen3-Reranker-4B --revision 22e683669bc0f0bd69640a1354a6d0aebcfeede5 --local-dir $PP_MODELS/Qwen3-Reranker-4B
$PP_VLLM/bin/hf download Qwen/Qwen3-Reranker-8B --revision 77d193c791ed757ca307ee72715aa132723da912 --local-dir $PP_MODELS/Qwen3-Reranker-8B
$PP_VLLM/bin/hf download nvidia/Nemotron-3.5-Rerank-8B-BF16 --revision a9fe147be7a1114faf3df1f5e700e798420d06aa --local-dir $PP_MODELS/Nemotron-3.5-Rerank-8B
du -sh $PP_MODELS/*
```
**Takes:** 10–30 min (1.2 + 8 + 16 + 55 + 8 + 16 + 16 GB ≈ 120 GB).
**Writes:** one directory per model under `$PP_MODELS`.
**Check:** seven directories, roughly the sizes above; each holds `config.json`.
**If it fails:** run the failing line again (downloads resume). The Nemotron line fails with a 401 / 403 (a gated
model): continue without it and note it; its later lines are marked *(Nemotron)*. Any other line failing twice:
stop and send its output.

### 2.5 The GPUs are free

```bash
nvidia-smi -L | wc -l
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
```
**Takes:** seconds.
**Writes:** nothing.
**Check:** the first line prints `32`; the second command prints nothing (no process holds a GPU).
**If it fails:** a process is listed: it is not part of this job; stop it if it is yours (the parse servers of the
bulk-parse runbook), else stop and ask the owner.

### 2.6 Reference scores for the larger models (once, on GPU 0, before any server starts)

```bash
PYTHONPATH=src HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 $PP_VLLM/bin/python -m paperparse_ext.index refvec make --backend transformers --model qwen3-embedding-4b --weights $PP_MODELS/Qwen3-Embedding-4B --device cuda
PYTHONPATH=src HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 $PP_VLLM/bin/python -m paperparse_ext.index refvec make --backend transformers --model qwen3-embedding-8b --weights $PP_MODELS/Qwen3-Embedding-8B --device cuda
PYTHONPATH=src HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 $PP_VLLM/bin/python -m paperparse_ext.index rerank-smoke --profile rerank-qwen3-4b --make-reference --weights $PP_MODELS/Qwen3-Reranker-4B --device cuda
PYTHONPATH=src HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 $PP_VLLM/bin/python -m paperparse_ext.index rerank-smoke --profile rerank-qwen3-8b --make-reference --weights $PP_MODELS/Qwen3-Reranker-8B --device cuda
cp serve/refvec/qwen3-embedding-4b.json serve/refvec/qwen3-embedding-8b.json serve/rerank-smoke.json $PP_OUT/
```
**Takes:** 2–5 min each (model load dominates).
**Writes:** `serve/refvec/qwen3-embedding-{4b,8b}.json` and new entries in `serve/rerank-smoke.json` (the model
cards' own code, independent of vLLM); copies in `$PP_OUT`.
**Check:** each command exits 0 and prints `wrote …`; no `WARNING the weights are at revision` line.
**If it fails:** CUDA out of memory: step 2.5 was not clean; free GPU 0 and run the line again. Anything else: stop and
send the command's output. (Nemotron has no reference implementation; its smoke is order-only and says so.)

## 3. Visit 1 — the pilot (5 000 papers; this build becomes the sample release S1)

### 3.1 Create the build

```bash
scripts/paperparse-index init --index $PP_INDEX --config configs/index-85k-pilot.json --parsed $PP_PARSED --expected $PP_EXPECTED --workers 64
scripts/paperparse-index preflight --index $PP_INDEX
scripts/paperparse-index plan --index $PP_INDEX
```
**Takes:** seconds.
**Writes:** `$PP_INDEX/index.json` (sample 5 000, all three local embedders, rich records, every dense kind),
`reports/preflight.json`.
**Check:** `init` prints `ok: wrote …`; `preflight` prints `ok` on every line and exits 0 (its `vllm` line names the
same version as 2.3); `plan` lists the stages of this section in this order, each with hours and gigabytes, and exits 0.
Every model-server command you type is a line of this runbook: each `start` carries its `PP_GPUS=…` prefix (the GPU
layout of the configuration); `plan` and the `next:` line of `run sweeps` print the same prefixes.
**If it fails:** `init` exit 2 `config_differs`: `$PP_INDEX` is not new; use a new directory. `preflight` exit 2:
the `FAIL` lines name the problem (disk, inodes, Python, SQLite, vLLM); fix it or stop and send
`reports/preflight.json`.

### 3.2 Inventory, bundles, arXiv metadata, identity, references

```bash
scripts/paperparse-index run inventory --index $PP_INDEX
scripts/paperparse-index run bundle --index $PP_INDEX
curl -s -o /dev/null -w '%{http_code}\n' 'https://export.arxiv.org/api/query?id_list=1706.03762&max_results=1'
scripts/paperparse-index run meta --index $PP_INDEX
scripts/paperparse-index run identity --index $PP_INDEX
scripts/paperparse-index run refs --index $PP_INDEX
scripts/paperparse-corpus --corpus $PP_INDEX graph stats
```
**Takes:** inventory 5–15 min (walks every parsed directory); bundle 1–5 min; meta ≈ 3 min (50 requests, 3 s
apart); identity < 1 min; refs 1–3 min.
**Writes:** `inventory.jsonl`, `ids.txt`, `papers/` (5 000), `meta/arxiv-meta.jsonl`, `catalog.sqlite`,
`refs/`, `reports/{inventory,bundle,meta,identity,refs}.{json,md}`, `reports/sample-papers.tsv`.
**Check:** every `run` ends with `gate: pass` and exit 0; `curl` prints `200`; `reports/inventory.md` shows
`valid_share ≥ 0.99: ok`; `graph stats` prints nodes and edges (the in-corpus share is small on 5 000 papers).
**If it fails:** exit 4: another run is active (`cat $PP_INDEX/.lock`), wait. Exit 2 "inputs changed": rerun the same
command with `--redo`. `meta` exit 5: the arXiv API did not answer; wait 10 min and rerun (finished ids are kept).
`identity` or `refs` exit 1 (a quality check): continue, and include the archive of 8.4 with the visit's send-back.
`inventory` exit 1: stop and send `reports/inventory.md`.

### 3.3 Chunks and the lexical store

```bash
scripts/paperparse-index run chunk --index $PP_INDEX
df -h $PP_INDEX
scripts/paperparse-index run lex --index $PP_INDEX
scripts/paperparse-corpus --corpus $PP_INDEX search "attention is all you need" --mode bm25 -k 3
```
**Takes:** chunk 2–4 min; lex 2–5 min.
**Writes:** `chunks/` (records, section / table-row / citation-context records), `corpus.sqlite` (2–5 GB),
`reports/{chunk,lex}.{json,md}`.
**Check:** both `run` lines end with `gate: pass`; `df` shows at least 4 × the "projected SQLite size" of
`reports/chunk.md` free; the search prints three hits and a `planner` field.
**If it fails:** `run chunk` exit 2 naming `refs`: run 3.2's `refs` line first. `run lex` exit 1 with only the latency
check failing: continue and note it; with the count check failing: stop and send the archive (8.4). A crash: rerun the
same command (a leftover `corpus.sqlite.tmp` is removed by the stage).

### 3.4 Start every model server (one per GPU, all at once)

```bash
PP_GPUS=0,1,2,3 scripts/serve-model.sh embed-qwen3-0.6b start
PP_GPUS=4,5,6,7 scripts/serve-model.sh embed-qwen3-4b start
PP_GPUS=8,9,10,11 scripts/serve-model.sh embed-qwen3-8b start
PP_GPUS=12,13,14,15,16,17,18,19 scripts/serve-model.sh llm-qwen3.8-27b start
PP_GPUS=20,21,22,23 scripts/serve-model.sh rerank-qwen3-4b start
PP_GPUS=24,25,26,27 scripts/serve-model.sh rerank-nemotron-8b start
PP_GPUS=28,29,30,31 scripts/serve-model.sh rerank-qwen3-8b start
scripts/serve-model.sh embed-qwen3-0.6b status
scripts/serve-model.sh embed-qwen3-4b status
scripts/serve-model.sh embed-qwen3-8b status
scripts/serve-model.sh llm-qwen3.8-27b status
scripts/serve-model.sh rerank-qwen3-4b status
scripts/serve-model.sh rerank-nemotron-8b status
scripts/serve-model.sh rerank-qwen3-8b status
```
**Takes:** up to 15 min per profile (the LLM up to 20 min); about 1–1.5 h in total.
**Writes:** pid files in `$PP_INDEX/run/`, server logs in `$PP_INDEX/logs/<profile>-gpu<N>.log`.
**Check:** each `start` prints a JSON list of URLs and exits 0. The seven `status` lines list 4, 4, 4, 8, 4, 4 and 4
entries (32 servers), each with `"up": true` and a numeric `"pid"` (not `null`).
**If it fails:** `start` says "vLLM version mismatch": redo 2.3. A server "exited" or "did not answer", or a `null` pid:
run `tail -50 $PP_INDEX/logs/<profile>-gpu<N>.log`, then decide by the profile:
an **embed** profile (`embed-qwen3-*`) → stop here, before 3.5, and send the tail and the archive (8.4);
`llm-qwen3.8-27b` → stop the visit and send the tails of its eight logs and the archive (8.4);
a **rerank** profile (`rerank-*`) → `scripts/serve-model.sh <profile> stop`, note it, continue: that arm is *skipped*
(see 3.4b, 3.14, 3.17 and 3.19b).

### 3.4b Smoke every server before any stage uses it

```bash
scripts/paperparse-index rerank-smoke --index $PP_INDEX --profile rerank-qwen3-4b
scripts/paperparse-index rerank-smoke --index $PP_INDEX --profile rerank-nemotron-8b
scripts/paperparse-index rerank-smoke --index $PP_INDEX --profile rerank-qwen3-8b
scripts/paperparse-index run enrich --index $PP_INDEX --smoke
```
**Takes:** seconds per rerank smoke; the enrich smoke 1–2 min (5 papers).
**Writes:** nothing (no manifest).
**Check:** each rerank smoke prints `6/6 ok` (Nemotron: `ORDER-ONLY`, no reference implementation) and exits 0; the
enrich smoke ends `smoke enrich: ok`, exit 0. (The embed servers are checked against their reference vectors by
`run embed` itself before it writes anything, 3.6.)
**If it fails:** a rerank smoke exits 5 (wrong scores) or 2 `no_endpoint` (the server is down): stop that profile
(`scripts/serve-model.sh <profile> stop`); the arm is skipped as in 3.4. The enrich smoke fails: stop the visit and send
its output, the tails of the eight `llm-qwen3.8-27b` logs and the archive (8.4).

### 3.5 Context sentences (pilot only)

```bash
scripts/paperparse-index run ctx --index $PP_INDEX
```
**Takes:** ≈ 2 h (≈ 14 GPU-hours on the 8 LLM GPUs).
**Writes:** `chunks/ctx-shard-*.jsonl.gz`, `reports/ctx.{json,md}`.
**Check:** `gate: pass`, exit 0.
**If it fails:** exit 5: the LLM servers stopped answering: `scripts/serve-model.sh llm-qwen3.8-27b status`, start
them again with `PP_GPUS=12,13,14,15,16,17,18,19 scripts/serve-model.sh llm-qwen3.8-27b start`, rerun (finished
shards are kept). Exit 1: continue and note it.

### 3.6 Embeddings, one run per arm

```bash
scripts/paperparse-index run embed --index $PP_INDEX --model qwen3-embedding-0.6b
scripts/paperparse-index run embed --index $PP_INDEX --model qwen3-embedding-4b
scripts/paperparse-index run embed --index $PP_INDEX --model qwen3-embedding-8b
```
**Takes:** ≈ 5 / 15 / 30 min on four GPUs each (≈ 0.5 M records).
**Writes:** `vectors/<model>/shard-*.f16.npy` at each model's native width (1 024 / 2 560 / 4 096; ≈ 1–4 GB each),
`reports/embed.<model>.{json,md}`.
**Check:** each ends with `gate: pass`; `reports/embed.<model>.md` shows `coverage_id_mismatch = 0: ok`,
`smoke_min_cosine ≥ 0.99: ok`, `shards_vllm_version_not_lock = 0: ok`.
**If it fails:** exit 5 before any shard (version, smoke or server down): `scripts/serve-model.sh <profile> status` and
the log tail of 3.4; send both. Exit 5 later: the servers died: run that profile's `start` line of 3.4 again (with its
`PP_GPUS=` prefix) and rerun the same line.
Exit 2 `no_refvec`: step 2.6 was skipped. Exit 1 with `input_rejected`: send the archive (8.4); a rerun will not help.

### 3.7 First-stage indexes, one run per arm

```bash
scripts/paperparse-index run ann --index $PP_INDEX --model qwen3-embedding-0.6b --types hnsw,binary,ivfpq
scripts/paperparse-index run ann --index $PP_INDEX --model qwen3-embedding-4b --types hnsw,binary,ivfpq
scripts/paperparse-index run ann --index $PP_INDEX --model qwen3-embedding-8b --types hnsw,binary,ivfpq
```
**Takes:** 3–10 min each (CPU).
**Writes:** `ann/<model>/{hnsw,binary,ivfpq}/`, `reports/ann.<model>.{json,md}`.
**Check:** each `reports/ann.<model>.md` has one row per type and a line `default: <type> (recall@100 = …)`.
**If it fails:** exit 1 (no type passes the recall gate): continue and note it. Out of memory during the HNSW build: rerun
the line with `--types binary,ivfpq` instead and note it.

### 3.8 Keywords, facets and summaries (the LLM pass)

```bash
scripts/paperparse-index run enrich --index $PP_INDEX --smoke
scripts/paperparse-index run enrich --index $PP_INDEX
```
**Takes:** smoke 1–2 min; the pass 20–45 min.
**Writes:** `enrich/<paper>/…json`, `enrich.sqlite`, `reports/enrich.{json,md}`, `reports/enrich-sample.tsv`.
**Check:** the smoke ends `smoke enrich: ok`; the pass ends `gate: pass`; `reports/enrich.md` shows
`failed ≤ 1 %: ok`.
**If it fails:** exit 5: LLM servers down: `PP_GPUS=12,13,14,15,16,17,18,19 scripts/serve-model.sh llm-qwen3.8-27b start`,
rerun (finished papers are skipped). Exit 1: continue and note it (cards then use title + abstract).

### 3.9 Result tuples (smoke, then the pilot pass)

```bash
scripts/paperparse-index run results --index $PP_INDEX --smoke
scripts/paperparse-index run results --index $PP_INDEX
scripts/paperparse-corpus --corpus $PP_INDEX find-results --task "machine translation" -k 5
```
**Takes:** smoke 1–2 min; the pass 1–2 h (≈ 30–40 k tables).
**Writes:** facts in `enrich.sqlite`, `reports/results.{json,md}`, `reports/results-sample.tsv`.
**Check:** the smoke prints `grounded share`; the pass ends `gate: pass`; `reports/results.md` shows
`schema-valid ≥ 99 %: ok`, `grounded share ≥ 90 %: ok` and a line "tables per minute"; `find-results` prints JSON
with `path` `tuples` or `rows`.
**If it fails:** exit 5: as 3.8. Exit 1: continue and note it (the release then uses table rows).

### 3.10 Query sets and the core gold

```bash
curl -sI https://huggingface.co | head -n 1
scripts/paperparse-findbench sets fetch --index $PP_INDEX
scripts/paperparse-index run benchsets --index $PP_INDEX
scripts/paperparse-findbench sets status --index $PP_INDEX
```
**Takes:** fetch 2–10 min (1–3 GB); benchsets 20–40 min.
**Writes:** `bench/sets/cache/`, `bench/sets/*.jsonl`, `bench/gold/core.jsonl`, `bench/gold/audit-queries.tsv`,
`reports/benchsets.{json,md}`.
**Check:** `curl` prints an `HTTP/… 200` line; `sets fetch` exits 0 and its JSON shows `"failed": {}` and a file count
for every published set; `reports/benchsets.md` ends its table with `G150 complete: ok`; `sets status` lists the
published sets (LitSearch, QASPER, SPIQA, …) with `n` above 0 — `counts: false` on some of them (small overlap with
5 000 papers) is expected.
**If it fails:** `sets fetch` exit 1 naming one dataset under `failed`: rerun the fetch line once; still failing: continue
(that set stays empty in `sets status`) and note it. Exit 5: LLM servers down, as 3.8. Exit 1 only when G150 could not be
completed: continue and note it.

### 3.11 Paper cards, one run per arm

```bash
scripts/paperparse-index run cards --index $PP_INDEX --model qwen3-embedding-0.6b
scripts/paperparse-index run cards --index $PP_INDEX --model qwen3-embedding-4b
scripts/paperparse-index run cards --index $PP_INDEX --model qwen3-embedding-8b
scripts/paperparse-corpus --corpus $PP_INDEX search "grammatical error correction" --mode bm25 --target paper --lists card-bm25,chunk-bm25,facet -k 5
```
**Takes:** under 2 min each.
**Writes:** `cards/`, rows in `corpus.sqlite`, `reports/cards.{json,md}`.
**Check:** `cards = papers: ok`; the search prints five paper hits, each with `card`.
**If it fails:** exit 5: that arm's embed server is down: run its `start` line of 3.4 again and rerun.

### 3.12 Bench: query vectors per arm

```bash
scripts/paperparse-index run bench --index $PP_INDEX --steps qvecs --model qwen3-embedding-0.6b
scripts/paperparse-index run bench --index $PP_INDEX --steps qvecs --model qwen3-embedding-4b
scripts/paperparse-index run bench --index $PP_INDEX --steps qvecs --model qwen3-embedding-8b
```
**Takes:** seconds to a few minutes each.
**Writes:** `bench/sets/qvecs/`.
**Check:** exit 0 each.
**If it fails:** exit 5: that arm's embed server is down: run its `start` line of 3.4 again and rerun.

### 3.13 Bench: the ladder, then judging (before any rerank step)

```bash
scripts/paperparse-index run bench --index $PP_INDEX --steps 1-9
scripts/paperparse-index run bench --index $PP_INDEX --steps judge,report $(llm_eps)
```
**Takes:** steps 1–9 20–60 min (CPU); judge + report 20–60 min.
**Writes:** `bench/runs/`, `bench/judgments.jsonl`, `bench/ladder.json`, `reports/bench.{json,md}`.
**Check:** exit 0 each; `reports/bench.md` starts with the gate table (G0, G1, G2, G4, G-ANN2, …; each pass / fail /
not decided).
**If it fails:** the second line exits 5 ("judge server(s) not answering"; with every LLM server down `$(llm_eps)` is
empty and the judge tries a local default that does not answer): start the LLM servers with their 3.4 line and rerun
(judged pairs are kept). A variant marked failed in the report: continue (the others are scored).

### 3.14 Bench: one rerank step per profile, then judging again

```bash
scripts/paperparse-index rerank-smoke --index $PP_INDEX --profile rerank-qwen3-4b
scripts/paperparse-index run bench --index $PP_INDEX --steps 10 --rerank-profile rerank-qwen3-4b
scripts/paperparse-index rerank-smoke --index $PP_INDEX --profile rerank-nemotron-8b
scripts/paperparse-index run bench --index $PP_INDEX --steps 10 --rerank-profile rerank-nemotron-8b
scripts/paperparse-index rerank-smoke --index $PP_INDEX --profile rerank-qwen3-8b
scripts/paperparse-index run bench --index $PP_INDEX --steps 10 --rerank-profile rerank-qwen3-8b
scripts/paperparse-index run bench --index $PP_INDEX --steps judge,report $(llm_eps)
scripts/paperparse-index run bench --index $PP_INDEX --steps 11
```
**Takes:** each smoke seconds; each step 10 ≈ 15–30 min on four GPUs; judge + report 20–40 min; step 11 minutes.
**Writes:** `bench/runs/rerank-*`, new judgments, `reports/bench.md` with G-RR and G-RES2.
**Check:** each smoke prints `6/6 ok` (Nemotron: `ORDER-ONLY`) and exits 0; every bench line exits 0.
**If it fails:** a smoke exits 5 (wrong scores) or 2 `no_endpoint` (the server is down): that arm is skipped as in 3.4:
skip its step 10 line, send `tail -50` of that profile's first log (`$PP_INDEX/logs/<profile>-gpu<first GPU>.log`) with
the visit's send-back, continue. An arm skipped in 3.4 / 3.4b: skip its two lines.

### 3.15 Sweeps: plan and preflight

```bash
scripts/paperparse-findbench sweep plan --index $PP_INDEX --where S
```
**Takes:** seconds.
**Writes:** nothing.
**Check:** exit 0; stderr lists every sweep with its needs and estimates, then `total [est.]` and
`preflight errors: 0`. A warning that the hosted comparison arms are not run (with their estimate in $) is expected: that
estimate is for the full pilot's dense-search records at the batch price; the subset made in 3.16 cuts it to about
40 %, and 3.16's `prepare` lines print the subset's own estimate.
**If it fails:** exit 2 lists preflight errors: reference vectors / rerank references missing → step 2.6; `$PP_VLLM`
version differs from the lock → step 2.3; disk → stop and send the plan output. Exit 3: wrong `$PP_INDEX`.

### 3.16 Optional: the hosted comparison arms (through this machine's harness skill)

The comparison arms embed a gold-anchored subset of the pilot with three hosted models: about 2 000 papers (every gold
paper of the bake-off's and S-E's query sets, then distractors in the pilot's own order; `bench/hosted-subset.json`),
only the record kinds the dense search reads, through the providers' batch APIs at half price. The provider calls are
made by this machine's harness skill: `embed-batch prepare` writes the request files, the skill submits them and writes
the results back, `embed-batch ingest` checks and stores them. Paid, at most $24 here (the ceiling is $56). They are
optional: without them the sweeps finish as usual, and the owner may run them on the sample copy (Appendix L.3).
First check whether the OpenRouter key is in this machine's environment (only for an advisory parity sample during
ingest); the line prints only whether it is there, never the key.

```bash
test -n "${OPENROUTER_API_KEY:-}" && echo "hosted key: present" || echo "hosted key: absent (ingest skips the parity sample)"
```
**Takes:** instant.
**Writes:** nothing.
**Check:** it prints `present` or `absent`; either way run the next block (absent: ingest notes the parity as not run).
**If it fails:** nothing can fail here. Never type, export or print a key to make it pass.

Only if 3.15 printed a hosted estimate of at most $56. The subset, then one tiny Gemini test batch (20 texts) that
shows the harness accepts the Gemini request fields before the full files are submitted:

```bash
scripts/paperparse-findbench hosted-subset --index $PP_INDEX
scripts/paperparse-index embed-batch prepare --index $PP_INDEX --model google/gemini-embedding-001@1536 --papers $PP_INDEX/bench/hosted-subset.json --out $PP_INDEX/batch/gemini-test --limit 20 --max-usd 0.01
```
**Takes:** seconds.
**Writes:** `bench/hosted-subset.json`; `batch/gemini-test/` (one request file of 20 lines, `manifest.json`,
`README.md`, `results/`); one pending bulk ledger line (a fraction of a cent).
**Check:** `hosted-subset` exits 0 and prints `counts` with `total` ≈ 2000 and `gold` > 0; `prepare` exits 0 with
`counts.lines` 20.
**If it fails:** `hosted-subset` exit 2 `no_gold`, or a message about record gold without `corpus.sqlite`: 3.10 or 3.3
did not finish; stop and send.

Give `$PP_INDEX/batch/gemini-test/` to the harness skill (it submits the file as its README says and writes the
result into its `results/`); when it reports the job finished:

```bash
scripts/paperparse-index embed-batch ingest --index $PP_INDEX --model google/gemini-embedding-001@1536 --results $PP_INDEX/batch/gemini-test
```
**Takes:** seconds.
**Writes:** 20 vectors in the embedding cache, `batch/gemini-test/ingest.json`, the settled ledger line.
**Check:** exit 0 with `missing` 0 and `stage.note` naming a test batch.
**If it fails:** the harness reports the Gemini job or its lines rejected (a field name), or ingest exits 1: do not run
the gemini lines below; note the harness's message for the owner and continue with the OpenAI lines.

Then one batch directory per arm:

```bash
scripts/paperparse-index embed-batch prepare --index $PP_INDEX --model openai/text-embedding-3-small@1024 --papers $PP_INDEX/bench/hosted-subset.json --out $PP_INDEX/batch/openai--text-embedding-3-small@1024 --max-usd 2
scripts/paperparse-index embed-batch prepare --index $PP_INDEX --model openai/text-embedding-3-large@1024 --papers $PP_INDEX/bench/hosted-subset.json --out $PP_INDEX/batch/openai--text-embedding-3-large@1024 --max-usd 10
scripts/paperparse-index embed-batch prepare --index $PP_INDEX --model google/gemini-embedding-001@1536 --papers $PP_INDEX/bench/hosted-subset.json --out $PP_INDEX/batch/google--gemini-embedding-001@1536 --max-usd 11
```
**Takes:** seconds to a minute per line.
**Writes:** per arm `batch/<arm>/` with `requests-*.jsonl`, `queries-*.jsonl`, `manifest.json`, `README.md` and an
empty `results/`; one pending bulk ledger line per arm (its worst case).
**Check:** each `prepare` exits 0 and prints its `estimate_usd` (under its `--max-usd`) and the files.
**If it fails:** `prepare` exit 2 `estimate` or `cap`: nothing was booked; skip that arm and note it.

Now give each `$PP_INDEX/batch/<arm>/` directory to the harness skill: it submits every request file as the README
there says (one file after another, within the provider's enqueued-token limit) and writes the provider's result files
into that directory's `results/`. Wait until it reports every job finished (usually under an hour; the providers allow 24 h for OpenAI and 48 h for Gemini). Then:

```bash
scripts/paperparse-index embed-batch ingest --index $PP_INDEX --model openai/text-embedding-3-small@1024 --results $PP_INDEX/batch/openai--text-embedding-3-small@1024
scripts/paperparse-index embed-batch ingest --index $PP_INDEX --model openai/text-embedding-3-large@1024 --results $PP_INDEX/batch/openai--text-embedding-3-large@1024
scripts/paperparse-index embed-batch ingest --index $PP_INDEX --model google/gemini-embedding-001@1536 --results $PP_INDEX/batch/google--gemini-embedding-001@1536
scripts/paperparse-findbench bakeoff --index $PP_INDEX --max-usd 1
scripts/paperparse-findbench sweep plan --index $PP_INDEX --where S --allow-hosted --max-usd 56
```
**Takes:** a minute per ingest (it also runs the embed stage from the stored vectors); the bake-off and the plan
minutes.
**Writes:** `vectors/<hosted arm>/` (the subset's records only: ≈ 0.4 GB, 0.4 GB and 0.6 GB), `batch/<arm>/ingest.json`,
`reports/embed-batch.<arm>.json`, `reports/embed.<arm>.{json,md}`, the hosted arms' query vectors, the settled ledger
lines, the bake-off table with its calibration (local arms on the full pilot and on the subset).
**Check:** each ingest exits 0 with `missing` 0, `stage.gate` `pass` and its `cost_usd`; `parity` is advisory (`ok`
true, or `not run`: note it); `bakeoff` exits 0 and its table names the calibration verdict (`comparable` or `not
comparable at subset size`); the last line exits 0 with `preflight errors: 0`. Then run 3.17's second block (the one
with `--allow-hosted`).
**If it fails:** ingest exit 1 `partial`: some results are missing or refused; give the `batch/<arm>/retry/round-NN/`
directory it names to the harness skill the same way (its results go into the same `results/`), then run that ingest
line again (it is idempotent; refused inputs go again with half their characters). Exit 1 `input_rejected`: an input
got no vector in three submissions; skip that arm and send the message (it names the chunk ids).
Exit 1 `wrong_ids`: the results directory holds files of another batch: nothing was stored; send the message. Exit 3:
the directory was not prepared. An arm that cannot be finished: skip it and note it; the last line then exits 2
naming an arm without vectors: run 3.17's first block.

### 3.17 Sweeps: run until nothing is pending

Without 3.16 (no key, or 3.16 stopped), the plain block:

```bash
scripts/paperparse-index run sweeps --index $PP_INDEX --where S --judge require
scripts/paperparse-findbench sweep status --index $PP_INDEX
```
**Takes:** 2–7 h in total (≈ 35–45 GPU-hours and ≈ 1 h CPU); resumable.
**Writes:** `bench/sweeps/` (state, runs), `reports/sweeps.{json,md}`, `reports/sweeps-detail.json`, the tunables
table at the top of `reports/bench.md`, lexical / chunk variants and their vectors.
**Check:** `run sweeps` exits 0; `sweep status` shows every sweep `adopted`, `not confirmed`, `default kept`, `blocked`
or `checked` — none `pending` or `failed`.
**If it fails:** as the block below.

After 3.16 ran to the end (its last line printed `preflight errors: 0`), this block instead — the same, with the
hosted comparison arms read from the vectors 3.16 made (the sweeps never embed hosted themselves):

```bash
scripts/paperparse-index run sweeps --index $PP_INDEX --where S --judge require --allow-hosted --max-usd 56
scripts/paperparse-findbench sweep status --index $PP_INDEX
```
**Takes:** as the plain block.
**Writes:** `bench/sweeps/` (state, runs), `reports/sweeps.{json,md}`, `reports/sweeps-detail.json`, the tunables
table at the top of `reports/bench.md`, lexical / chunk variants and their vectors.
**Check:** `run sweeps` exits 0; `sweep status` shows every sweep `adopted`, `not confirmed`, `default kept`, `blocked`
or `checked` — none `pending` or `failed`.
**If it fails:** exit 5: a sweep waits for a server; the stderr line `next:` names the command (a
`PP_GPUS=… scripts/serve-model.sh <profile> start`, the same line as in 3.4); run it, then run the first line again.
Exit 1: an arm or build failed: read the end of `reports/sweeps.md` and `tail -50 $PP_INDEX/logs/sweeps.log`, rerun
once; a second exit 1: stop and send both. Exit 2: preflight (3.15); with `--allow-hosted`, exit 2 naming an arm without
vectors: use the plain block. A rerank arm skipped in 3.4 / 3.4b: once every other sweep is final, `run sweeps` keeps
exiting 5 with `next:` naming that profile (S-R waits for it): do not start it; mark it unsupported with the next block,
then run the block you used (plain or with `--allow-hosted`) again.

A rerank server that does not come up after two `start` attempts (3.4 / 3.4b), or an embed server that fails that way
during this step (3.17) only, while `run sweeps` keeps naming it under `next:`: mark it unsupported, with its reason in
one line, then run the sweeps again (an embed profile that fails in 3.4 still stops the visit there, as 3.4 says). Its arms are
dropped ("not applicable (profile … unsupported: …)") and the sweeps finish on the others. The first line waits for
you to type the profile name `next:` printed (e.g. `rerank-nemotron-8b`) and Enter.

```bash
read -r PP_DEAD_PROFILE
scripts/paperparse-index mark-profile --index $PP_INDEX --profile $PP_DEAD_PROFILE --unsupported --reason "did not come up after two starts on this server (see logs/serve-$PP_DEAD_PROFILE*.log)"
```
**Takes:** seconds; then run the sweeps block you used above (plain, or with `--allow-hosted` after 3.16) again.
**Writes:** `index.json: unsupported_profiles` (the profile and its reason); `bench/sweeps/state.json` lists the dropped
arms under `dropped`; `reports/sweeps.md` gets an "Unsupported profiles" section; the release lists them.
**Check:** `mark-profile` prints `{"profile": …, "unsupported": true, …}` and exits 0; the sweeps block run again no
longer names the profile under `next:` and exits 0; `sweep status` shows every sweep final.
**If it fails:** `mark-profile` exit 2 with `error.code` `default_arm`: the profile serves a sweep's default arm or the
adopted model — it cannot be dropped: stop and send the message with the server's log tail (8.4). `role_refused`: an
LLM or the composite query profile (the judge and the LLM passes have no alternative): restart it as in 3.4, else stop
and send. `unknown_profile`: the name was mistyped; run the block again. Exit 4: another run holds the lock; wait.
Note the reason for the owner (it is in the reports of section 4). After a server comes up later after all:
`scripts/paperparse-index mark-profile --index $PP_INDEX --profile $PP_DEAD_PROFILE --supported`, then the sweeps
block again (the dropped arms are evaluated).

### 3.18 Stop every model server

```bash
scripts/serve-model.sh embed-qwen3-0.6b stop
scripts/serve-model.sh embed-qwen3-4b stop
scripts/serve-model.sh embed-qwen3-8b stop
scripts/serve-model.sh llm-qwen3.8-27b stop
scripts/serve-model.sh rerank-qwen3-4b stop
scripts/serve-model.sh rerank-nemotron-8b stop
scripts/serve-model.sh rerank-qwen3-8b stop
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
```
**Takes:** under a minute each.
**Writes:** removes the pid files.
**Check:** each prints `{"profile": …, "stopped_gpus": [...]}`; the last line prints nothing.
**If it fails:** a process remains in the last line: run that profile's `stop` again; still there: send the line.

### 3.19 Release the pilot, the pilot gate, the archives

```bash
scripts/paperparse-index run release --index $PP_INDEX
scripts/paperparse-index verify-release --index $PP_INDEX
scripts/paperparse-index gate pilot --index $PP_INDEX
scripts/paperparse-findbench sweep bundle --index $PP_INDEX --out $PP_OUT/sweeps-bundle-pilot.tar.gz
scripts/paperparse-index report --tar --index $PP_INDEX
cp $PP_INDEX/reports-pilot-5000.tar.gz $PP_OUT/
ls -l $PP_OUT
```
**Takes:** release 2–5 min; the rest seconds.
**Writes:** `release.json`, `release-files-sample.txt`, `text/`, `enrich/*.tar`; in `$PP_OUT`: the report archive
(< 5 MB), the sweeps bundle, the reference files of 2.6 (`bench/` itself goes into the transfer directory, section 4).
**Check:** `run release` ends `gate: pass`; `verify-release` prints `ok` and exits 0; `gate pilot` prints `GO` (or
`WARN` lines followed by `GO`).
**If it fails:** `run release` exit 2 `sweeps_not_final`: 3.17 is not finished (with a skipped rerank arm: mark it
unsupported, 3.17's second block; only when `mark-profile` refuses it with `default_arm`: 3.19b).
`verify-release` exit 1: run
`scripts/paperparse-index run release --index $PP_INDEX --redo`, then `verify-release` again; still 1: send both
outputs. `gate pilot` prints `NO-GO`: send its output with the archives (do not rerun anything).

### 3.19b Only when a skipped rerank arm cannot be marked unsupported (3.17: `mark-profile` exit 2 `default_arm`): the release without that arm's sweep

```bash
scripts/paperparse-index run release --index $PP_INDEX --allow-incomplete-sweeps
scripts/paperparse-index verify-release --index $PP_INDEX
```
**Takes:** 2–5 min.
**Writes:** the release as in 3.19, so that the sample S1 exists; its `release.json` records
`defaults.source.sweeps_status` "not final" (S-R did not finish without the skipped arm).
**Check:** `run release` ends `gate: pass`; `verify-release` prints `ok`. Then run 3.19's remaining lines (from
`gate pilot` on) and say in the send-back which arm was skipped and why.
**If it fails:** as 3.19.

## 4. Send back after visit 1

Everything goes back in one directory: the sample release S1 (tiers T1–T4 and `bench/`, tier B), with the report
archive, the sweeps bundle and the reference files of 2.6 carried along under `extra/`.

```bash
df -h $PP_OUT
scripts/paperparse-index export --index $PP_INDEX --out $PP_OUT/transfer-s1 --tier T1 --tier T2 --tier T3 --tier T4 --tier B --add $PP_OUT/reports-pilot-5000.tar.gz --add $PP_OUT/sweeps-bundle-pilot.tar.gz --add $PP_OUT/qwen3-embedding-4b.json --add $PP_OUT/qwen3-embedding-8b.json --add $PP_OUT/rerank-smoke.json
du -sh $PP_OUT/transfer-s1
cat $PP_OUT/transfer-s1/README.txt
```
**Takes:** 5–20 min (it re-hashes the sample, then writes it once).
**Writes:** `$PP_OUT/transfer-s1/`: `release.json`, `bundle.tar.0000`, `bundle.tar.0001`, … (parts of at most 4 GB),
`extra/` (the five files above), `bundle.json`, `MANIFEST.sha256`, `README.txt`. Nothing in `$PP_INDEX` changes.
**Check:** `df` shows more free space than the "sample release" figure (below) plus 1 GB; `export` exits 0 and its last
stderr line ends `give this directory to the owner`; `du` prints about that figure; `README.txt` lists the parts and
the five extra files.
**If it fails:** exit 1 `not_verified`: the release changed after 3.19: run 3.19's `run release … --redo` and
`verify-release` lines, then this block again. Exit 2 `no_space`: free space in `$PP_OUT` (or point `--out` at another
disk) and run it again. Exit 2 `usage` naming an `--add` file: a file of 2.6 / 3.19 is missing; run that step's line
again. An interrupted export: run the same command again (intact parts are kept, checked by hash).

Give the directory `$PP_OUT/transfer-s1` to the owner, complete (every file; any medium). Its size is the "sample
release" figure that `plan` prints at the end (stderr line `total [est.]`): the SQLite store (the "projected SQLite
size" of `reports/chunk.md`, 3–6 GB) + the dense records of `reports/chunk.md` × 15.4 KB (the three arms' vectors:
1 024 + 2 560 + 4 096 dimensions × 2 bytes) + 0.4 MB per paper of text — about 0.5 M records → 7.7 GB of vectors,
≈ 12–16 GB in total, plus 0.2–0.5 GB of `bench/`. That figure covers the base vector sets only: the vector sets the
sweeps built (text forms, chunk variants, derived widths) and the hosted arms of 3.16 (≈ 1.4 GB: the subset only) are in T3 too and add
to it. Leave `$PP_INDEX` exactly as it is.

**Stop here. The full run needs the configuration from the owner's review (tag `index-85k-r2`, through GitHub).**

## 5. Visit 2 — the full build

### 5.1 Code at the second tag

```bash
cd $PP_REPO && git fetch --tags && git checkout -f index-85k-r2 && git log -1 --format='%h %d'
.venv/bin/pip install -e '.[dev,index,bench]'
.venv/bin/python -m pytest tests_ext -q -x -p no:cacheprovider -m "not slow"
```
**Takes:** 15–25 min (mostly the tests).
**Writes:** the working tree at `index-85k-r2` (`-f` replaces the reference files of 2.6 by the committed ones).
**Check:** `tag: index-85k-r2`; the tests end `N passed`, no `failed`.
**If it fails:** as 2.1 / 2.2.

### 5.2 The pinned vLLM and the reference files

```bash
$PP_VLLM/bin/vllm --version | tail -n 1
python3 -c 'import json;print(json.load(open("serve/vllm.lock"))["vllm"])'
$PP_VLLM/bin/pip install "vllm==$(python3 -c 'import json;print(json.load(open("serve/vllm.lock"))["vllm"])')"
ls -l serve/refvec/qwen3-embedding-4b.json serve/refvec/qwen3-embedding-8b.json
python3 -c 'import json;print(sorted(json.load(open("serve/rerank-smoke.json"))["reference"]))'
```
**Takes:** seconds when the versions match; 5–10 min otherwise.
**Writes:** nothing, or the new pinned version in `$PP_VLLM`.
**Check:** the first two lines print the same version (the third line then reports "Requirement already
satisfied"; if they differed, run the first line again after the third: it prints the lock's version); `ls` lists both
reference files; the last line lists `qwen3-reranker-4b` and `qwen3-reranker-8b`.
**If it fails:** a version: as 2.3. A reference file is missing (the committed tag lacks the files of visit 1): run 2.6
again (all four lines; the `cp` line too).

### 5.3 A new build directory from the committed configuration

```bash
export PP_INDEX=/path/to/index-full
scripts/paperparse-index init --index $PP_INDEX --config configs/index-85k-full.json --parsed $PP_PARSED --expected $PP_EXPECTED --workers 64
scripts/paperparse-index preflight --index $PP_INDEX
scripts/paperparse-index plan --index $PP_INDEX
eval "$(scripts/paperparse-index plan --index $PP_INDEX --vars)"
env | grep '^PP_' | sort
```
**Takes:** seconds.
**Writes:** the new `$PP_INDEX/index.json` (no sample; the adopted settings; the reduced re-sweep grids).
**Check:** `init` prints `ok: wrote …`; `preflight` all `ok`, exit 0; `plan` lists the stages, prints no `WARN` and
exits 0, and names the adopted settings: its `lex` / `chunk` rows note the adopted tokenizer / chunking when they differ
from the defaults, and it lists `derive <set>` (the adopted vector set, e.g. `qwen3-embedding-4b@1024.i8`) or
`skip derive` ("the adopted vector form is the native float16 set"); the last command shows `PP_EMBEDDER`, `PP_EMBED_PROFILE`, `PP_TEXT_FORM`, `PP_LLM_PROFILE`,
`PP_RERANK_PROFILE` (the models of the committed configuration; `PP_RERANK_PROFILE=none` means no reranker was
adopted). Add two lines to the variables file: the new `export PP_INDEX=…` line and the `eval …` line above.
**If it fails:** `init` exit 2 naming an unfilled placeholder, a key, more than one embedder, or an adopted value it
refuses: the tag carries a configuration that is not ready; stop and send the message. `plan` exits 2 with `WARN`
lines (e.g. the adopted embedder's or reranker's profile is marked unsupported): stop and send the plan output.

### 5.4 CPU stages

```bash
scripts/paperparse-index run inventory --index $PP_INDEX
scripts/paperparse-index run bundle --index $PP_INDEX
scripts/paperparse-index run meta --index $PP_INDEX
scripts/paperparse-index run identity --index $PP_INDEX
scripts/paperparse-index run refs --index $PP_INDEX
scripts/paperparse-index run chunk --index $PP_INDEX
scripts/paperparse-index run lex --index $PP_INDEX
```
**Takes:** inventory 5–15 min; bundle 1–5 min; meta ≈ 45 min (≈ 850 requests); identity 5–15 min; refs 10–30 min;
chunk 15–30 min; lex 1–2 h.
**Writes:** as 3.2 / 3.3 for every paper; `corpus.sqlite` 30–85 GB.
**Check:** each ends `gate: pass`, exit 0; `reports/inventory.md` `count_vs_expected: ok`.
**If it fails:** as 3.2 / 3.3.

### 5.5 Census check before the GPU stages

```bash
scripts/paperparse-index plan --index $PP_INDEX
df -h $PP_INDEX
```
**Takes:** seconds.
**Writes:** nothing.
**Check:** the plan now says `census (reports/chunk.json)` and exits 0; its `total [est.]` gigabytes are below the free
space `df` prints; its hours are what the rest of this visit takes (section 9 shows the expected range).
**If it fails:** the free space is smaller than the plan's total: stop and send the plan output and the `df` line.

### 5.6 Start the model servers of the committed configuration

```bash
PP_GPUS=0,1,2,3,4,5,6,7 scripts/serve-model.sh $PP_EMBED_PROFILE start
PP_GPUS=8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27 scripts/serve-model.sh $PP_LLM_PROFILE start
PP_GPUS=28,29,30,31 scripts/serve-model.sh $PP_RERANK_PROFILE start
scripts/serve-model.sh $PP_EMBED_PROFILE status
scripts/serve-model.sh $PP_LLM_PROFILE status
scripts/serve-model.sh $PP_RERANK_PROFILE status
scripts/paperparse-index rerank-smoke --index $PP_INDEX --profile $PP_RERANK_PROFILE
scripts/paperparse-index run enrich --index $PP_INDEX --smoke
```
**Takes:** up to 20 min per start; the smokes 1–2 min.
**Writes:** pid files and logs as in 3.4.
**Check:** the `status` lines list 8, 20 and 4 entries, all `up` with numeric pids; the rerank smoke prints `6/6 ok`;
the enrich smoke `smoke enrich: ok`. With `PP_RERANK_PROFILE=none` the rerank `start`, `status` and smoke lines exit 2
("unknown profile none" / not a rerank profile): expected, skip them.
**If it fails:** the embed or the LLM profile: stop the visit and send the log tails and the archive (8.4). The adopted
reranker fails its start or smoke: stop the visit and send the same (it is the release's default; unlike the pilot,
there is no arm to drop).

### 5.7 Context sentences, embeddings (base form first), first stage, LLM passes, query sets, cards

```bash
scripts/paperparse-index run ctx --index $PP_INDEX --allow-full
scripts/paperparse-index run embed --index $PP_INDEX --model $PP_EMBEDDER --text-form hdr
scripts/paperparse-index run embed --index $PP_INDEX --model $PP_EMBEDDER --text-form $PP_TEXT_FORM
scripts/paperparse-index run derive --index $PP_INDEX --adopted
scripts/paperparse-index run ann --index $PP_INDEX --adopted
scripts/paperparse-index run enrich --index $PP_INDEX
scripts/paperparse-index run results --index $PP_INDEX --smoke
scripts/paperparse-index run results --index $PP_INDEX
scripts/paperparse-findbench sets fetch --index $PP_INDEX
scripts/paperparse-index run benchsets --index $PP_INDEX
scripts/paperparse-findbench sets status --index $PP_INDEX
scripts/paperparse-index run cards --index $PP_INDEX --model $PP_EMBEDDER
```
**Takes:** ctx (only when the plan lists it) up to ≈ 12 h; each embed 0.3–2.5 h (≈ 2 / 9 / 17 GPU-hours for the
0.6B / 4B / 8B model on 8 GPUs; the second line is a no-op when `PP_TEXT_FORM=hdr`); derive (CPU) 5–30 min; ann
0.5–1.5 h on the adopted vector set; enrich ≈ 2.5 h
(≈ 50 GPU-hours on 20 GPUs); results ≈ 3 h when the plan lists it; fetch 2–10 min; benchsets 30–60 min; cards
3–10 min.
**Writes:** as in visit 1, for every paper; vectors 10–31 GB per 1 024 dimensions and text form; `derive`: the adopted
vector set `vectors/<set>@<width>[.i8]/` (its own manifest `derive.<set>`); `ann`: `ann/<adopted set>/`.
**Check:** each line exits 0 (`run` lines end `gate: pass`) — except three expected refusals: `run ctx` exits 2 with
"does not list hdr_llm (nothing to do)" when the plan listed `skip ctx`, `run derive` exits 2 with `error.code`
`nothing_to_do` ("nothing to derive: the adopted vector form is the native float16 set") when the plan listed `skip
derive`, and `run results` (not `--smoke`) exits 2 with "needs the committed decision … tuples" when the plan listed
`skip results`. `sets fetch` shows `"failed": {}`; `sets
status` lists the published sets with `n` above 0.
**If it fails:** as the matching steps 3.5–3.11; a server to restart is started with its 5.6 line.

### 5.8 Bench: query vectors, the ladder, judging

```bash
scripts/paperparse-index run bench --index $PP_INDEX --steps qvecs --model $PP_EMBEDDER
scripts/paperparse-index run bench --index $PP_INDEX --steps 1-9
scripts/paperparse-index run bench --index $PP_INDEX --steps judge,report $(llm_eps)
```
**Takes:** qvecs minutes; steps 1–9 1–2 h; judge + report 0.5–1.5 h.
**Writes:** `bench/` of the full build, `reports/bench.{json,md}`.
**Check:** every line exits 0.
**If it fails:** as 3.12 / 3.13.

### 5.9 Bench: the adopted reranker (only when `PP_RERANK_PROFILE` is not `none`)

```bash
scripts/paperparse-index rerank-smoke --index $PP_INDEX --profile $PP_RERANK_PROFILE
scripts/paperparse-index run bench --index $PP_INDEX --steps 10 --rerank-profile $PP_RERANK_PROFILE
scripts/paperparse-index run bench --index $PP_INDEX --steps judge,report $(llm_eps)
```
**Takes:** smoke seconds; step 10 0.5–1 h; judge + report 20–40 min.
**Writes:** the rerank runs and their judgments; G-RR in `reports/bench.md`.
**Check:** the smoke prints `6/6 ok`; every line exits 0.
**If it fails:** as 3.14.

### 5.10 Bench: result tuples (only when the plan of 5.3 lists `bench 11`)

```bash
scripts/paperparse-index run bench --index $PP_INDEX --steps 11
```
**Takes:** minutes.
**Writes:** `bench/runs/results/`.
**Check:** exit 0.
**If it fails:** as 3.14.

### 5.11 The re-sweeps and the ladder's final pass

```bash
scripts/paperparse-index run sweeps --index $PP_INDEX --where S --judge require --only S-N --only S-B4 --only S-P
scripts/paperparse-findbench sweep status --index $PP_INDEX
scripts/paperparse-index run bench --index $PP_INDEX --steps 1-9
scripts/paperparse-index run bench --index $PP_INDEX --steps judge,report $(llm_eps)
```
**Takes:** the re-sweeps 3–6 h (CPU, around the adopted values only); the final pass 1–3 h.
**Writes:** `bench/sweeps/` of the full build, updated `reports/bench.md`.
**Check:** `run sweeps` exits 0 and `sweep status` shows S-N, S-B4 and S-P final (as 3.17; on a derived adopted
vector set S-N builds `derive` then `ann` for it by itself); the bench lines exit 0.
**If it fails:** as 3.17 / 3.13; a server that does not come up after two starts while `run sweeps` names it under
`next:`: mark it unsupported exactly as in 3.17's second block (`$PP_DEAD_PROFILE`), then run the first line again.

### 5.11b The final pass of the reranker (only when `PP_RERANK_PROFILE` is not `none`)

```bash
scripts/paperparse-index run bench --index $PP_INDEX --steps 10 --rerank-profile $PP_RERANK_PROFILE
scripts/paperparse-index run bench --index $PP_INDEX --steps judge,report $(llm_eps)
```
**Takes:** 0.5–1.5 h.
**Writes:** the rerank runs on the final configuration and their judgments.
**Check:** both lines exit 0.
**If it fails:** as 3.14.

### 5.12 Query servers, the regression baseline, the full release and its gates

```bash
scripts/serve-model.sh $PP_EMBED_PROFILE stop
scripts/serve-model.sh $PP_LLM_PROFILE stop
scripts/serve-model.sh $PP_RERANK_PROFILE stop
PP_GPUS=0 scripts/serve-model.sh query start
scripts/serve-model.sh query status
scripts/paperparse-findbench regress --index $PP_INDEX --update
scripts/paperparse-index run release --index $PP_INDEX
scripts/paperparse-index verify-release --index $PP_INDEX
scripts/paperparse-findbench regress --index $PP_INDEX
scripts/paperparse-index report --tar --index $PP_INDEX
cp $PP_INDEX/reports-full.tar.gz $PP_OUT/
tar -C $PP_INDEX -czf $PP_OUT/bench-full.tar.gz --exclude=bench/sets/cache bench
```
**Takes:** regress minutes; release 15–40 min (G-PAR and G-REL included); the rest minutes.
**Writes:** `bench/regress/baseline.json` (the full build's regression baseline), `release.json` of the full build; the
archives in `$PP_OUT`.
**Check:** with `PP_RERANK_PROFILE=none` the third line exits 2 "unknown profile none" (expected). `query status`
lists two servers (embedder and reranker; one with no reranker adopted) on GPU 0, `up`; `regress --update` exits 0;
`reports/release.md` shows `G-PAR: ok (median cosine 0.999…)` and `G-REL: ok (p50 … s, p95 … s)`; `verify-release`
`ok`; `regress` exits 0 with no `REGRESSION` line.
**If it fails:** `verify-release` exit 1: `run release --redo`, then again; still 1: another stage is writing
(`cat $PP_INDEX/.lock`), send both. G-PAR fail: the query profile serves another model than the corpus was embedded
with: send `scripts/serve-model.sh query status` and `reports/release.md`. G-REL fail: send the report; continue.
`regress` exit 1: send its output; continue.

### 5.13 The sample S2 under the same configuration

```bash
scripts/serve-model.sh query stop
export PP_FULL=$PP_INDEX
export PP_INDEX=$PP_SAMPLE
scripts/paperparse-index init --index $PP_INDEX --config configs/index-85k-full.json --sample 5000 --sample-of $PP_FULL --parsed $PP_PARSED
scripts/paperparse-index plan --index $PP_INDEX
```
**Takes:** seconds.
**Writes:** `$PP_SAMPLE/index.json` (the full build's settings, 5 000 papers, build id `sample-5000-of-full`,
`sample_of` = the full release).
**Check:** `init` prints `ok: wrote …`; `plan` exits 0 and lists the same stages as 5.3's plan (the same `derive` /
`skip derive` row and adopted settings), without `sweeps`.
From here on `PP_INDEX` is the sample. If the shell is restarted, `source` the variables file and type the two
`export` lines above again.
**If it fails:** `--sample-of`: "is itself a sample build": `PP_FULL` points at the wrong directory; fix it.

Now run **5.4, 5.6, 5.7, 5.8, 5.9 and 5.10 again, exactly as written** (`$PP_INDEX` is the sample; 5.7's `run derive
--adopted` and `run ann --adopted` build the same adopted vector set on the sample, and `run ann --adopted` also builds
the first stage the full release tuned (its `ann_key`; an IVF list count too large for 5 000 papers is clamped and
reported as an advisory "clamped for sample size"); leave out 5.7's two `run results`
lines when the plan above lists `skip results`; 1–2 h in total), then:

```bash
scripts/serve-model.sh $PP_EMBED_PROFILE stop
scripts/serve-model.sh $PP_LLM_PROFILE stop
scripts/serve-model.sh $PP_RERANK_PROFILE stop
scripts/paperparse-index run release --index $PP_INDEX
scripts/paperparse-index verify-release --index $PP_INDEX
scripts/paperparse-index report --tar --index $PP_INDEX
cp $PP_INDEX/reports-sample-5000-of-full.tar.gz $PP_OUT/
export PP_INDEX=$PP_FULL
```
**Takes:** release 2–5 min.
**Writes:** `$PP_SAMPLE/release.json`, `release-files-sample.txt`; the S2 report archive in `$PP_OUT`; `PP_INDEX` is the
full build again.
**Check:** `run release` ends `gate: pass` (its `defaults_not_applied` check is 0: the sample's default output is the
adopted one; a `WARN defaults_not_applied_advisory` for a clamped IVF build is expected and does not block); `verify-release` `ok`; `release-files-sample.txt` lists `vectors/<adopted set>/` and `ann/<adopted set>/`.
(A sample's G-PAR / G-REL are measured on the laptop.)
**If it fails:** as 5.12.

## 6. Send back after visit 2

One directory again: the sample S2 (T1–T4 and its `bench/`), with the full build's report archive and `bench/` archive
and S2's report archive under `extra/`. The full release stays in `$PP_INDEX` and is not copied.

```bash
df -h $PP_OUT
scripts/paperparse-index export --index $PP_SAMPLE --out $PP_OUT/transfer-s2 --tier T1 --tier T2 --tier T3 --tier T4 --tier B --add $PP_OUT/reports-full.tar.gz --add $PP_OUT/bench-full.tar.gz --add $PP_OUT/reports-sample-5000-of-full.tar.gz
du -sh $PP_OUT/transfer-s2
cat $PP_OUT/transfer-s2/README.txt
```
**Takes:** 5–15 min.
**Writes:** `$PP_OUT/transfer-s2/` (as section 4: `release.json`, the parts, `extra/` with the three archives,
`bundle.json`, `MANIFEST.sha256`, `README.txt`). Nothing in `$PP_SAMPLE` or `$PP_INDEX` changes.
**Check:** `export` exits 0 and ends `give this directory to the owner`; `du` prints ≈ 6–10 GB (one arm's vectors) plus
the archives; `README.txt` lists the parts and the three extra files.
**If it fails:** as section 4 (`not_verified`: 5.13's `run release` and `verify-release` lines with `$PP_INDEX` set to
`$PP_SAMPLE` as 5.13 does, then this block again).

Give the directory `$PP_OUT/transfer-s2` to the owner, complete (every file; any medium). Searching the full index from
the owner's laptop would need SSH, which this setup does not have: the query servers are not left running (5.13
stopped them), and the owner searches the sample S2.

## 7. The owner's queries (whenever a query file arrives, at these points only)

When it may run: in visit 1 only after 3.19 (every server of 3.4 stopped in 3.18); in visit 2 only after section 6
(the full release exists). Never while a stage of sections 3 or 5 is running.

The file arrives through GitHub: the owner pushes it as `configs/user-queries.tsv` on the branch `index-85k-queries`.
The first line copies it into `$PP_OUT` without changing the checkout. The lines below use GPUs 1–5 only and stop only
those.

```bash
git fetch origin index-85k-queries && git show FETCH_HEAD:configs/user-queries.tsv > $PP_OUT/user-queries.tsv
eval "$(scripts/paperparse-index plan --index $PP_INDEX --vars)"
scripts/serve-model.sh $PP_EMBED_PROFILE start --gpus 1
scripts/serve-model.sh $PP_LLM_PROFILE start --gpus 2,3,4,5
scripts/paperparse-findbench add-set --index $PP_INDEX --file $PP_OUT/user-queries.tsv --name QS-U $(llm_eps | sed 's/--endpoint/--judge-endpoint/g')
scripts/serve-model.sh $PP_EMBED_PROFILE stop --gpus 1
scripts/serve-model.sh $PP_LLM_PROFILE stop --gpus 2,3,4,5
scripts/paperparse-index run release --index $PP_INDEX --redo
scripts/paperparse-index verify-release --index $PP_INDEX
```
**Takes:** 10–30 min for the set; the release again 2–40 min.
**Writes:** `bench/sets/qs-u.jsonl`, its runs and judgments, a new section in `reports/bench.md`, a new
`release.json` that includes them.
**Check:** `add-set` exits 0 and prints the set's size; `run release` ends `gate: pass`; `verify-release` `ok`.
**If it fails:** `git show` says the path does not exist: the owner has not pushed it yet; wait. Exit 2 naming a line of
the file: send the message (the file is malformed). Exit 5: a server is down: run its `start` line above again. To give
the owner the new release, export it as in section 4 / 6 into a new directory (e.g. `$PP_OUT/transfer-s1-qs-u`).

## 8. Failures

### 8.1 Exit codes

| Exit | Meaning | What you do |
|---|---|---|
| 0 | the stage passed (a `WARN` line is advisory) | continue |
| 1 | `error.code` `stage_failed` or `error`: a crash | rerun the same command once; again 1: send the archive (8.4) |
| 1 | otherwise a check failed (`gate: fail`) | do what the step's "If it fails" says; else stop and send the archive |
| 2 | usage, preflight, a missing or out-of-date earlier stage, changed inputs | read the message: "inputs changed" → rerun with `--redo`; a missing stage → run it first; `nothing_to_do` from `run derive` → expected when the plan lists `skip derive`; `mark-profile` refusals → 3.17; anything else → send it |
| 3 | not found (wrong `--index`) | fix the path |
| 4 | another run holds the lock | wait for it; `cat $PP_INDEX/.lock` shows which |
| 5 | a service does not answer (arXiv API, a model server) | start that server again with its own `PP_GPUS=… … start` line of 3.4 / 5.6, rerun; `run sweeps`: run the `next:` line it prints (it carries the prefix); a rerank or embed server that does not come up after two starts: mark it unsupported (3.17, second block) and send the reason with the reports |

### 8.2 Resuming

Every stage resumes when you run the same command again: finished shards, papers, pairs and runs are kept. After a
reboot: `source` the variables file (it holds the `export` lines and `llm_eps` of section 1 and, in visit 2, the
`export PP_INDEX=…` and `eval "$(scripts/paperparse-index plan --index $PP_INDEX --vars)"` lines of 5.3; during 5.13
also type its two `export` lines), start the servers the interrupted step needs with their `start` lines (3.4 / 5.6, each
with its `PP_GPUS=` prefix), rerun the step.
`scripts/paperparse-index status --index $PP_INDEX` shows every stage; a stage shown `interrupted` is resumed
by its own command.

### 8.3 Freeing the GPUs and a vLLM version mismatch

```bash
scripts/paperparse-index status --index $PP_INDEX
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
$PP_VLLM/bin/vllm --version | tail -n 1
```
**Takes:** seconds.
**Writes:** nothing.
**Check:** `status` shows no stage `running`; to free the GPUs run the `stop` lines of 3.18 (5.12 in visit 2), then the
second line prints nothing; the third line prints the version of `serve/vllm.lock`.
**If it fails:** a server process remains after its `stop`: send the `nvidia-smi` line. The version differs: run the
`pip install` line of 2.3 (it installs the locked version into `$PP_VLLM`).

### 8.4 What to send when something fails

```bash
scripts/paperparse-index report --tar --index $PP_INDEX
cp $PP_INDEX/reports-*.tar.gz $PP_OUT/
tail -n 50 $PP_INDEX/logs/cli.log > $PP_OUT/cli-tail.txt
```
**Takes:** seconds.
**Writes:** the report archive (every stage report, the last 200 lines of every log, `index.json`) and the CLI crash log
tail in `$PP_OUT`.
**Check:** the archive is a few MB.
**If it fails:** send the failing command's own output instead.

Give the owner the two files (they are in `$PP_OUT`; by hand, any medium), the command you ran, and its exit code.

## 9. Time and disk

| Step | Visit 1 (pilot, 5 000 papers) | Visit 2 (full, ≈ 85 000 papers) | Disk |
|---|---|---|---|
| setup, tests, vLLM, weights (2) | 0.5–1 h | 15–25 min | weights ≈ 120 GB |
| inventory … refs (3.2 / 5.4) | 10–25 min | 1.5–2 h | papers/ links < 1 GB |
| chunk, lex (3.3 / 5.4) | 5–10 min | 1.5–2.5 h | corpus.sqlite pilot 2–5 GB, full 30–85 GB |
| servers up (3.4 / 5.6) | 1–1.5 h | 30–60 min | — |
| ctx (3.5) | ≈ 2 h | only if adopted | < 1 GB |
| embed (3.6 / 5.7) | ≈ 1 h for three arms | 0.3–2.5 h | 1–4 GB per arm / 10–62 GB |
| ann (3.7 / 5.7) | 10–30 min | 0.5–1.5 h | ≈ 0.6 × the vectors |
| enrich, results, benchsets, cards (3.8–3.11) | 2–3.5 h | 3.5–7 h | < 5 GB |
| bench (3.12–3.14 / 5.8–5.10) | 2–4 h | 2–5 h | 0.2–0.5 GB |
| sweeps (3.17) / re-sweeps (5.11) | 2–7 h | 3–6 h | variants: 2–10 GB |
| release, archives (3.19 / 5.12) | 10 min | 15–40 min | text tars ≈ 2 GB / 35 GB |
| sample release S1 (exported, section 4) | — | — | SQLite + 15.4 KB × dense records + 0.4 MB × papers ≈ 12–16 GB in `$PP_OUT/transfer-s1` |
| sample S2 (5.13) | — | 1–2 h | 6–10 GB |
| **Total** | **≈ 12–20 h** | **≈ 18–30 h** | pilot ≈ 30 GB, full ≈ 250 GB |

These are design estimates scaled to this machine; `plan` (3.1, 5.5) prints the figures for the actual build, from
the census once `chunk` has run. Measured on 28 works on the laptop (the rehearsal of `scripts/index-rehearsal.sh`):
2026-11-28, `--fast` mode (10 papers, Qwen3.5-4B stand-in LLM co-resident with the 0.6B embedder and reranker on one 24 GB laptop GPU), commit 418a029: **97 steps, 0 unexpected, 19 min wall** (LLM steps 13 min, GPU embed/ann/cards 2.7 min, server start 1.5 min, CPU stages 15 s). Expected non-zero exits only: `results` / S2 `results` (G-RES1 at 2 tables per paper with a 4B model). Slowest steps: S2 results 285 s, results 139 s, results smoke 73 s, ann ×2 ≈ 60 s each. Export → `pull --from-dir` → verify → regress → parity → latency → search all passed. These are plumbing timings; server times are the estimates above.

## Appendix L — on the owner's laptop (not for the operator)

No SSH either way in this setup: the laptop never connects to the server. Code and configuration go to the server
through GitHub (tags, the `index-85k-queries` branch of section 7); the operator hands back a transfer directory
(`$PP_OUT/transfer-s1` after visit 1, `$PP_OUT/transfer-s2` after visit 2), which you copy onto the laptop.

### L.0 Variables on the laptop

```bash
export PP_BUNDLE=/path/to/transfer-s1            # the operator's transfer directory, copied here (S1; transfer-s2 after visit 2)
export PP_LOCAL=/path/to/corpus-arxiv-sample     # the laptop's copy of a sample (new, empty for a first import)
export PP_RECEIVED=$PP_BUNDLE/extra              # the files carried along: reports, sweeps bundle, reference files
env | grep '^PP_' | sort
```
**Takes:** seconds.
**Writes:** nothing.
**Check:** the three values print; `$PP_BUNDLE` holds `MANIFEST.sha256` and `README.txt`.
**If it fails:** fix the line.

### L.1 Import and verify a sample (S1 after visit 1, S2 after visit 2)

```bash
cat $PP_BUNDLE/README.txt
df -h $PP_LOCAL/..
scripts/paperparse-index pull --from-dir $PP_BUNDLE --to $PP_LOCAL
scripts/paperparse-index verify-release --index $PP_LOCAL
```
**Takes:** 5–20 min for 12–16 GB (S1) / 6–10 GB (S2); no network.
**Writes:** the sample release in `$PP_LOCAL` (the bundle's tiers: T1–T4 and `bench/`, tier B), `pulled.json`. The
bundle is read, never changed; `extra/` stays in it.
**Check:** `df` shows more free space than the bundle's size in `README.txt` × 1.1 plus the text (≈ 0.4 MB per paper)
plus 3 GB for L.3; `pull` exits 0 with `tiers_present` T1–T4 and B and lists the extra files; `verify-release` `ok`.
**If it fails:** not enough space (`no_space`): use L.1b instead. Exit 1 `not_verified` naming parts or extra files:
copy those files (or the whole directory) from the medium again and rerun (nothing was written yet). Exit 2
`bad_release`: the directory is not a complete, unedited bundle of one release (`release.json` stale or edited, a
foreign name in `MANIFEST.sha256`): ask the operator for a new export. `other_build`: `$PP_LOCAL` holds another
release; use a new directory. An interrupted import: rerun (it resumes; no tier counts as present until it finishes).

### L.1b The same import with one arm's vectors (when the disk is short)

```bash
scripts/paperparse-index pull --from-dir $PP_BUNDLE --to $PP_LOCAL --tier T1 --tier T2 --tier T3 --tier T4 --tier B --model qwen3-embedding-0.6b
scripts/paperparse-index verify-release --index $PP_LOCAL
```
**Takes:** 5–15 min (S1 without the 4B and 8B vectors: ≈ 6–9 GB written).
**Writes:** as L.1, with T3 holding only `vectors/qwen3-embedding-0.6b/`.
**Check:** `tiers_present` lists `T3:qwen3-embedding-0.6b`; `verify-release` `ok` (the other sets are skipped, not
failed).
**If it fails:** as L.1.

### L.2 Regression baseline, parity, latency, a first search

```bash
scripts/paperparse-findbench regress --index $PP_LOCAL --update
scripts/paperparse-findbench regress --index $PP_LOCAL
scripts/paperparse-index parity --index $PP_LOCAL --serving
scripts/paperparse-index latency --index $PP_LOCAL
scripts/paperparse-corpus --corpus $PP_LOCAL search "grammatical error correction Italian" --target paper -k 5
```
**Takes:** minutes.
**Writes:** `bench/regress/baseline.json`, `gates.G-PAR` / `gates.G-REL` in the copy's `release.json`.
**Check:** `regress` exits 0; `parity` and `latency` print `ok`; the search prints five papers.
**If it fails:** `parity --serving` needs the laptop's local query embedder up (`serve-model.sh query start` with
`PAPERPARSE_SERVE_DIR` set); a `REGRESSION` line: compare with the server's numbers before anything else.

### L.3 Hosted comparison arms on S1 (only when the server skipped 3.16), the hosted fallback parity, the audit sheets

The paid lines below are the laptop fallback of the server's step 3.16: run them only when the operator noted
"3.16 skipped" (S1 then has no `vectors/` of the hosted arms); never both. As on the server: the subset, `embed-batch
prepare` per arm, then the batch calls by whatever makes them on the laptop (the same README in each
`batch/<arm>/` directory: results into its `results/`), then `embed-batch ingest` per arm.

```bash
df -h $PP_LOCAL
scripts/paperparse-findbench hosted-subset --index $PP_LOCAL
scripts/paperparse-index embed-batch prepare --index $PP_LOCAL --model openai/text-embedding-3-small@1024 --papers $PP_LOCAL/bench/hosted-subset.json --out $PP_LOCAL/batch/openai--text-embedding-3-small@1024 --max-usd 2
scripts/paperparse-index embed-batch prepare --index $PP_LOCAL --model openai/text-embedding-3-large@1024 --papers $PP_LOCAL/bench/hosted-subset.json --out $PP_LOCAL/batch/openai--text-embedding-3-large@1024 --max-usd 10
scripts/paperparse-index embed-batch prepare --index $PP_LOCAL --model google/gemini-embedding-001@1536 --papers $PP_LOCAL/bench/hosted-subset.json --out $PP_LOCAL/batch/google--gemini-embedding-001@1536 --max-usd 11
```
**Takes:** seconds to a minute per line.
**Writes:** `bench/hosted-subset.json`, `batch/<arm>/` per arm, a pending bulk ledger line per arm.
**Check:** `df` shows at least 3 GB free; every line exits 0; each `prepare` prints its estimate under its cap.
**If it fails:** an estimate above a line's cap stops that line with exit 2 before anything is booked: skip that arm.

After the batch results are in each `batch/<arm>/results/`:

```bash
scripts/paperparse-index embed-batch ingest --index $PP_LOCAL --model openai/text-embedding-3-small@1024 --results $PP_LOCAL/batch/openai--text-embedding-3-small@1024
scripts/paperparse-index embed-batch ingest --index $PP_LOCAL --model openai/text-embedding-3-large@1024 --results $PP_LOCAL/batch/openai--text-embedding-3-large@1024
scripts/paperparse-index embed-batch ingest --index $PP_LOCAL --model google/gemini-embedding-001@1536 --results $PP_LOCAL/batch/google--gemini-embedding-001@1536
scripts/paperparse-findbench bakeoff --index $PP_LOCAL --max-usd 1
scripts/paperparse-index parity --index $PP_LOCAL --hosted-fallback
scripts/paperparse-findbench audit-apply --index $PP_LOCAL --pools $PP_LOCAL/bench/gold/audit-pools.tsv --agreement $PP_LOCAL/bench/gold/agreement.tsv
scripts/paperparse-findbench gold apply --index $PP_LOCAL --sheet $PP_LOCAL/bench/gold/audit-queries.tsv
```
**Takes:** a minute per ingest; minutes for the bake-off; < $0.01 for the parity; seconds for the sheets. At most $24
for the three arms and the bake-off (the $56 ceiling).
**Writes:** `vectors/<hosted arm>/` (the subset only: ≈ 1.4 GB together), `reports/embed-batch.<arm>.json`, the settled
ledger lines, the bake-off table with its calibration, `gates.G-PAR-fallback`, the user's audit applied to judgments
and the core gold.
**Check:** each ingest exits 0 with `missing` 0 and `stage.gate` `pass`; every other line exits 0.
**If it fails:** ingest exit 1 `partial`: submit the `batch/<arm>/retry/round-NN/` it names the same way, then ingest
again; `input_rejected`: skip that arm. The hosted parity
refuses without consent (deny by default): enable the fallback with `defaults set` only if the owner approves. The
sheets: exit 2 names the malformed row.

### L.4 The full configuration (after the review of visit 1)

```bash
scripts/paperparse-findbench sweep emit-config --index $PP_LOCAL --template configs/index-85k-full.template.json --out configs/index-85k-full.json
cp $PP_RECEIVED/qwen3-embedding-4b.json $PP_RECEIVED/qwen3-embedding-8b.json serve/refvec/
cp $PP_RECEIVED/rerank-smoke.json serve/rerank-smoke.json
scripts/paperparse-index init --index $PP_LOCAL-config-check --config configs/index-85k-full.json --parsed $PP_LOCAL/papers
scripts/paperparse-index plan --index $PP_LOCAL-config-check
git add configs/index-85k-full.json serve/refvec/qwen3-embedding-4b.json serve/refvec/qwen3-embedding-8b.json serve/rerank-smoke.json
```
**Takes:** seconds.
**Writes:** `configs/index-85k-full.json` (every sweep placeholder filled; `sweeps_sha256`, `sweeps_adopted`,
`resweep`); the server's reference files in `serve/`; a throw-away check directory.
**Check:** `emit-config` exits 0. The review then replaces the three review placeholders (rich, dense kinds, results)
in the file by hand; `init` then exits 0 (it names any placeholder left, a second embedder, or an adopted setting the
full build cannot apply yet), and `plan` exits 0 with no `WARN` line. Only then: delete the check directory, commit,
tag `index-85k-r2`.
**If it fails:** `sweeps not final`: the pilot's sweeps did not finish; read `reports/sweeps.md` of the bundle. When a
rerank arm was skipped on the server (3.19b: S-R stays pending), the review decides; if it accepts the pilot without
that arm, run the `emit-config` line with `--allow-incomplete` added (S-R then keeps its default) and note it in the
commit. `init`
or `plan` refuses an adopted tokenizer, chunk setting, width or precision: the full build cannot apply it yet; do not
tag (the fix is a separate package).

### L.5 Remote search on the full index — not available in this setup

`scripts/paperparse-corpus-remote` and `session search|expand --remote` reach the full index over SSH. This setup has
no SSH between the laptop and the server, so they are not used: search the imported sample S2 (`$PP_LOCAL`), and say
so when a question needs the full corpus. (The code stays; it works wherever key-based SSH to the server exists.)

### L.6 Laptop checklist: manual checks still open

- [ ] **PKG-187 session fetch with Chandra.** `session fetch` of one open-access paper end to end (OA PDF → Chandra →
  side corpus → bm25 hit). It needs the GPU for Chandra, so the local Qwen server is stopped first and restarted
  afterwards (`curl -s 127.0.0.1:9931/health` ok again).
- [ ] **Live S2 check.** When Semantic Scholar stops answering 429 to keyless calls: one `session lookup` and one
  `session newer` against S2 (the keyed-429 fallback path included); until then the S2 path is unverified live.
- [ ] **Hosted fallback parity on the laptop (optional).** L.3's `parity --hosted-fallback` line on S1 (< $0.01), after
  the owner's consent through `defaults set`.
- [ ] **G-RES2 tuple sheet.** Fill `bench/gold/results-tuples.tsv` (≥ 20 papers, complete coverage), then rerun bench
  step 11 on the sample (`run bench --steps 11`); G-RES2 is not decided before.
- [ ] **G-KW3.** A Claude Code session judges the keyword / facet sample of S1 (`reports/enrich-sample.tsv` in the
  report archive); the verdict goes into the release notes. Nothing waits for it.
- [ ] **G150 audit sheets.** Fill `bench/gold/audit-queries.tsv` (G-a … G-d), `audit-pools.tsv` and `agreement.tsv`, then
  L.3's `gold apply` and `audit-apply`; nothing waits for them.
