# Runbook: build the search index of the parsed arXiv papers on the H100 machine (paperparse)

You are building the search index over the papers you parsed with the bulk-parse runbook. Two visits:
**visit 1** builds a pilot on 5 000 of the papers, measures every option and sends back reports and a
sample; **visit 2** (weeks later, after the owner's review) builds the full index from a committed
configuration and sends back reports and a second sample. The full index stays on this machine.

Every step below is one block of commands followed by four lines:
**Takes** (wall time on this machine), **Writes** (what appears), **Check** (how you know it worked) and
**If it fails** (what to do and what to send). Type the commands exactly as written, in order, from the
repository checkout (`cd $PP_REPO`). The `scripts/paperparse-*` commands print one JSON object on stdout and
readable lines on stderr; the exit code is what the checks name (`echo $?` right after a command prints it).

Section list: 0 rules · 1 variables · 2 setup · 3 visit 1 (pilot) · 4 send back after visit 1 ·
5 visit 2 (full) · 6 send back after visit 2 · 7 the owner's queries · 8 failures · 9 time and disk ·
Appendix L (owner's laptop, not for you).

## 0. Hard rules

- No key is stored on this machine. One optional step (3.16) uses the owner's key for that step only, typed
  into the shell and removed afterwards; nothing else needs one.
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
export PP_OUT=/path/to/send-back                 # everything you send back is collected here
export PP_GPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
export PP_EXPECTED=85000                         # the number of papers you believe were parsed
llm_eps() { scripts/serve-model.sh llm-qwen3.8-27b status | python3 -c 'import json,sys; print(" ".join("--endpoint " + r["url"] for r in json.load(sys.stdin) if r["up"]))'; }
cd $PP_REPO && mkdir -p $PP_OUT && env | grep '^PP_' | sort
```
**Takes:** seconds. Put the `export` lines and the `llm_eps` line in a file and `source` it in every new shell.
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
.venv/bin/python -m pytest tests_ext -q -x -p no:cacheprovider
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
same version as 2.3); `plan` lists the stages of this section in this order, each with hours and gigabytes.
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
scripts/serve-model.sh embed-qwen3-0.6b status
PP_GPUS=4,5,6,7 scripts/serve-model.sh embed-qwen3-4b start
PP_GPUS=8,9,10,11 scripts/serve-model.sh embed-qwen3-8b start
PP_GPUS=12,13,14,15,16,17,18,19 scripts/serve-model.sh llm-qwen3.8-27b start
PP_GPUS=20,21,22,23 scripts/serve-model.sh rerank-qwen3-4b start
PP_GPUS=24,25,26,27 scripts/serve-model.sh rerank-nemotron-8b start
PP_GPUS=28,29,30,31 scripts/serve-model.sh rerank-qwen3-8b start
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | wc -l
```
**Takes:** up to 15 min per profile (the LLM up to 20 min); about 1–1.5 h in total.
**Writes:** pid files in `$PP_INDEX/run/`, server logs in `$PP_INDEX/logs/<profile>-gpu<N>.log`.
**Check:** each `start` prints a JSON list of URLs and exits 0. The `status` line (the first real start on this
machine) prints one entry per GPU, each with `"up": true` and a numeric `"pid"` (not `null`). The last line prints 32.
**If it fails:** `start` says "vLLM version mismatch": redo 2.3. A server "exited" or "did not answer": run
`tail -50 $PP_INDEX/logs/<profile>-gpu<N>.log`, stop that profile (`scripts/serve-model.sh <profile> stop`) and send
the tail. A `null` pid in `status`: send the status output and stop (stop / status could not find the servers).
*(Nemotron)* `rerank-nemotron-8b` does not start (the log ends with an error about the model's architecture): stop
that profile, note it, continue; skip every later line marked *(Nemotron)*.

### 3.5 Context sentences (pilot only)

```bash
scripts/paperparse-index run ctx --index $PP_INDEX
```
**Takes:** ≈ 2 h (≈ 14 GPU-hours on the 8 LLM GPUs).
**Writes:** `chunks/ctx-shard-*.jsonl.gz`, `reports/ctx.{json,md}`.
**Check:** `gate: pass`, exit 0.
**If it fails:** exit 5: the LLM servers stopped answering: `scripts/serve-model.sh llm-qwen3.8-27b status`, restart
the profile as in 3.4, rerun (finished shards are kept). Exit 1: continue and note it.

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
the log tail of 3.4; send both. Exit 5 later: the servers died: restart the profile (3.4) and rerun the same line.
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
**If it fails:** exit 5: LLM servers down, restart them (3.4) and rerun (finished papers are skipped). Exit 1: continue
and note it (cards then use title + abstract).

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
```
**Takes:** fetch 2–10 min (1–3 GB); benchsets 20–40 min.
**Writes:** `bench/sets/cache/`, `bench/sets/*.jsonl`, `bench/gold/core.jsonl`, `bench/gold/audit-queries.tsv`,
`reports/benchsets.{json,md}`.
**Check:** `curl` prints an `HTTP/… 200` line; `reports/benchsets.md` ends its table with `G150 complete: ok`. Sets
with `counts: false` (small overlap with 5 000 papers) are expected.
**If it fails:** a fetch error for one dataset: rerun the fetch line once, then continue (that set is skipped). Exit 5:
LLM servers down, as 3.8. Exit 1 only when G150 could not be completed: continue and note it.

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
**If it fails:** exit 5: that arm's embed server is down: restart it (3.4) and rerun.

### 3.12 Bench: query vectors per arm

```bash
scripts/paperparse-index run bench --index $PP_INDEX --steps qvecs --model qwen3-embedding-0.6b
scripts/paperparse-index run bench --index $PP_INDEX --steps qvecs --model qwen3-embedding-4b
scripts/paperparse-index run bench --index $PP_INDEX --steps qvecs --model qwen3-embedding-8b
```
**Takes:** seconds to a few minutes each.
**Writes:** `bench/sets/qvecs/`.
**Check:** exit 0 each.
**If it fails:** exit 5: that arm's embed server is down (3.4).

### 3.13 Bench: the ladder, then judging (before any rerank step)

```bash
scripts/paperparse-index run bench --index $PP_INDEX --steps 1-9
scripts/paperparse-index run bench --index $PP_INDEX --steps judge,report $(llm_eps)
```
**Takes:** steps 1–9 20–60 min (CPU); judge + report 20–60 min.
**Writes:** `bench/runs/`, `bench/judgments.jsonl`, `bench/ladder.json`, `reports/bench.{json,md}`.
**Check:** exit 0 each; `reports/bench.md` starts with the gate table (G0, G1, G2, G4, G-ANN2, …; each pass / fail /
not decided).
**If it fails:** the second line exits 2 with "no endpoint" or `$(llm_eps)` printed nothing: the LLM servers are down
(3.4). Exit 5: same. A variant marked failed in the report: continue (the others are scored).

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
**If it fails:** a smoke exits 5: skip that profile's step 10 line, send `tail -50` of that profile's first log
(`$PP_INDEX/logs/<profile>-gpu<first GPU>.log`) with the visit's send-back, continue. *(Nemotron)* skipped in 3.4: skip its two lines.

### 3.15 Sweeps: plan and preflight

```bash
scripts/paperparse-findbench sweep plan --index $PP_INDEX --where S
```
**Takes:** seconds.
**Writes:** nothing.
**Check:** exit 0; stderr lists every sweep with its needs and estimates, then `total [est.]` and
`preflight errors: 0`; a warning line names the hosted comparison arms' cost (`$X [est.]`).
**If it fails:** exit 2 lists preflight errors: reference vectors / rerank references missing → step 2.6; `$PP_VLLM`
version differs from the lock → step 2.3; disk → stop and send the plan output. Exit 3: wrong `$PP_INDEX`.

### 3.16 Optional: hosted comparison arms (only with the owner's key for this visit, and only if the estimate in 3.15 is at most $56)

```bash
read -rs OPENROUTER_API_KEY && export OPENROUTER_API_KEY
scripts/paperparse-index run embed --index $PP_INDEX --model openai/text-embedding-3-small@1024 --max-usd 4
scripts/paperparse-index run embed --index $PP_INDEX --model openai/text-embedding-3-large@1024 --max-usd 22
scripts/paperparse-index run embed --index $PP_INDEX --model google/gemini-embedding-001@1536 --max-usd 26
scripts/paperparse-findbench bakeoff --index $PP_INDEX --max-usd 1
scripts/paperparse-findbench sweep plan --index $PP_INDEX --where S --allow-hosted --max-usd 56
unset OPENROUTER_API_KEY
```
**Takes:** 10–40 min per arm (network-bound); at most $53 in total, each line under its own cap.
**Writes:** `vectors/<hosted arm>/`, `reports/embed.<arm>.{json,md}`, the hosted arms' query vectors.
**Check:** each `run embed` first prints the live price and its estimate, then `gate: pass`; the last `sweep plan`
exits 0 with `preflight errors: 0`. Then use the flags `--allow-hosted --max-usd 56` in 3.17.
**If it fails:** an estimate above the line's cap stops the line with exit 2 before anything is spent: skip the rest of
3.16, run `unset OPENROUTER_API_KEY`, and run 3.17 without the two flags. Skip this whole step if the owner gave you no
key or 3.15's estimate is above $56.

### 3.17 Sweeps: run until nothing is pending

```bash
scripts/paperparse-index run sweeps --index $PP_INDEX --where S --judge require
scripts/paperparse-findbench sweep status --index $PP_INDEX
```
**Takes:** 2–7 h in total (≈ 35–45 GPU-hours and ≈ 1 h CPU); resumable.
**Writes:** `bench/sweeps/` (state, runs), `reports/sweeps.{json,md}`, `reports/sweeps-detail.json`, the tunables
table at the top of `reports/bench.md`, lexical / chunk variants and their vectors.
**Check:** `run sweeps` exits 0; `sweep status` shows every sweep `adopted`, `not confirmed`, `default kept`, `blocked`
or `checked` — none `pending` or `failed`.
**If it fails:** exit 5: a sweep waits for a server; the stderr line `next:` names the command (a
`scripts/serve-model.sh <profile> start`); run it, then run the first line again. Exit 1: an arm or build failed: read
the end of `reports/sweeps.md` and `tail -50 $PP_INDEX/logs/sweeps.log`, rerun once; a second exit 1: stop and send
both. Exit 2: preflight (3.15). *(Nemotron)* skipped: exit 5 naming `rerank-nemotron-8b` after every other sweep is
final: stop the sweeps there and send the archive (8.4); the owner decides. If you ran 3.16, add
`--allow-hosted --max-usd 56` to the first line.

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
tar -C $PP_INDEX -czf $PP_OUT/bench-pilot.tar.gz --exclude=bench/sets/cache bench
ls -l $PP_OUT
```
**Takes:** release 2–5 min; the rest seconds.
**Writes:** `release.json`, `release-files-sample.txt`, `text/`, `enrich/*.tar`; in `$PP_OUT`: the report archive
(< 5 MB), the sweeps bundle, `bench-pilot.tar.gz` (0.2–0.5 GB), the reference files of 2.6.
**Check:** `run release` ends `gate: pass`; `verify-release` prints `ok` and exits 0; `gate pilot` prints `GO` (or
`WARN` lines followed by `GO`).
**If it fails:** `run release` exit 2 `sweeps_not_final`: 3.17 is not finished. `verify-release` exit 1: run
`scripts/paperparse-index run release --index $PP_INDEX --redo`, then `verify-release` again; still 1: send both
outputs. `gate pilot` prints `NO-GO`: send its output with the archives (do not rerun anything).

## 4. Send back after visit 1

Send the files in `$PP_OUT` (≈ 0.5 GB):

```text
reports-pilot-5000.tar.gz       every stage's report, the logs' tails, index.json
sweeps-bundle-pilot.tar.gz      the sweep results (no vectors)
bench-pilot.tar.gz              bench/ without the dataset cache
qwen3-embedding-4b.json, qwen3-embedding-8b.json, rerank-smoke.json   the reference files of 2.6
```

Tell the owner the machine's address and the value of `$PP_INDEX`; the owner pulls the sample release
(≈ 10–15 GB) from the laptop with `paperparse-index pull` over SSH. Leave `$PP_INDEX` exactly as it is.

**Stop here. The full run needs the configuration from the owner's review (tag `index-85k-r2`).**

## 5. Visit 2 — the full build

### 5.1 Code at the second tag

```bash
cd $PP_REPO && git fetch --tags && git checkout -f index-85k-r2 && git log -1 --format='%h %d'
.venv/bin/pip install -e '.[dev,index,bench]'
.venv/bin/python -m pytest tests_ext -q -x -p no:cacheprovider
```
**Takes:** 15–25 min (mostly the tests).
**Writes:** the working tree at `index-85k-r2` (`-f` replaces the reference files of 2.6 by the committed ones).
**Check:** `tag: index-85k-r2`; the tests end `N passed`, no `failed`.
**If it fails:** as 2.1 / 2.2.

### 5.2 The pinned vLLM again

```bash
$PP_VLLM/bin/vllm --version | tail -n 1
python3 -c 'import json;print(json.load(open("serve/vllm.lock"))["vllm"])'
$PP_VLLM/bin/pip install "vllm==$(python3 -c 'import json;print(json.load(open("serve/vllm.lock"))["vllm"])')"
```
**Takes:** seconds when the versions match; 5–10 min otherwise.
**Writes:** nothing, or the new pinned version in `$PP_VLLM`.
**Check:** the first two lines print the same version (the third line then reports "Requirement already
satisfied"); if they differed, run the first line again after the third: it prints the lock's version.
**If it fails:** as 2.3.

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
**Check:** `init` prints `ok: wrote …`; `preflight` all `ok`, exit 0; `plan` lists the stages and prints no `WARN`;
the last command shows `PP_EMBEDDER`, `PP_EMBED_PROFILE`, `PP_TEXT_FORM`, `PP_LLM_PROFILE`, `PP_RERANK_PROFILE`
(the models of the committed configuration; `PP_RERANK_PROFILE=none` means no reranker was adopted). Put the new
`PP_INDEX` line in your variables file.
**If it fails:** `init` exit 2 naming an unfilled placeholder or a key: the tag carries an unfinished configuration;
stop and send the message. `plan` prints `WARN` lines: stop and send the plan output.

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
**Check:** the plan now says `census (reports/chunk.json)`; its `total [est.]` gigabytes are below the free space `df`
prints; its hours are what the rest of this visit takes (the table in section 9 shows the expected range).
**If it fails:** the free space is smaller than the plan's total: stop and send the plan output and the `df` line.

### 5.6 Start the model servers of the committed configuration

```bash
PP_GPUS=0,1,2,3,4,5,6,7 scripts/serve-model.sh $PP_EMBED_PROFILE start
PP_GPUS=8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27 scripts/serve-model.sh $PP_LLM_PROFILE start
PP_GPUS=28,29,30,31 scripts/serve-model.sh $PP_RERANK_PROFILE start
scripts/serve-model.sh $PP_EMBED_PROFILE status
```
**Takes:** up to 20 min each.
**Writes:** pid files and logs as in 3.4.
**Check:** as 3.4. With `PP_RERANK_PROFILE=none` the third line exits 2 "unknown profile none": expected, skip it.
**If it fails:** as 3.4.

### 5.7 Context sentences, embeddings, first stage, LLM passes, cards

```bash
scripts/paperparse-index run ctx --index $PP_INDEX --allow-full
scripts/paperparse-index run embed --index $PP_INDEX --model $PP_EMBEDDER --text-form $PP_TEXT_FORM
scripts/paperparse-index run ann --index $PP_INDEX --model $PP_EMBEDDER
scripts/paperparse-index run enrich --index $PP_INDEX --smoke
scripts/paperparse-index run enrich --index $PP_INDEX
scripts/paperparse-index run results --index $PP_INDEX --smoke
scripts/paperparse-index run results --index $PP_INDEX
scripts/paperparse-index run benchsets --index $PP_INDEX
scripts/paperparse-index run cards --index $PP_INDEX --model $PP_EMBEDDER
```
**Takes:** ctx (only when the plan lists it) up to ≈ 12 h; embed 0.3–2.5 h (≈ 2 / 9 / 17 GPU-hours for the
0.6B / 4B / 8B model on 8 GPUs); ann 0.5–1.5 h; enrich ≈ 2.5 h (≈ 50 GPU-hours on 20 GPUs); results ≈ 3 h when the
plan lists it; benchsets 30–60 min; cards 3–10 min.
**Writes:** as in visit 1, for every paper; vectors 10–31 GB per 1 024 dimensions.
**Check:** each line ends `gate: pass`, exit 0 — except two expected refusals: `run ctx` exits 2 with "does not list
hdr_llm (nothing to do)" when the plan listed `skip ctx`, and `run results` (not `--smoke`) exits 2 with "needs the
committed decision … tuples" when the plan listed `skip results`.
**If it fails:** as the matching steps 3.5–3.11.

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

### 5.11 The re-sweeps, the ladder's final pass, the full regression baseline

```bash
scripts/paperparse-index run sweeps --index $PP_INDEX --where S --judge require --only S-N --only S-B4 --only S-P
scripts/paperparse-findbench sweep status --index $PP_INDEX
scripts/paperparse-index run bench --index $PP_INDEX --steps 1-9
scripts/paperparse-index run bench --index $PP_INDEX --steps judge,report $(llm_eps)
scripts/paperparse-findbench regress --index $PP_INDEX --update
```
**Takes:** the re-sweeps 3–6 h (CPU, around the adopted values only); the final pass 1–3 h; regress minutes.
**Writes:** `bench/sweeps/` of the full build, updated `reports/bench.md`, `bench/regress/baseline.json` (the full
build's regression baseline).
**Check:** `run sweeps` exits 0 and `sweep status` shows S-N, S-B4 and S-P final (as 3.17); the bench lines exit 0;
`regress --update` exits 0.
**If it fails:** as 3.17 / 3.13.

### 5.12 Query servers, the full release and its gates

```bash
scripts/serve-model.sh $PP_EMBED_PROFILE stop
scripts/serve-model.sh $PP_LLM_PROFILE stop
scripts/serve-model.sh $PP_RERANK_PROFILE stop
PP_GPUS=0 scripts/serve-model.sh query start
scripts/serve-model.sh query status
scripts/paperparse-index run release --index $PP_INDEX
scripts/paperparse-index verify-release --index $PP_INDEX
scripts/paperparse-findbench regress --index $PP_INDEX
scripts/paperparse-index report --tar --index $PP_INDEX
cp $PP_INDEX/reports-full.tar.gz $PP_OUT/
tar -C $PP_INDEX -czf $PP_OUT/bench-full.tar.gz --exclude=bench/sets/cache bench
```
**Takes:** release 15–40 min (G-PAR and G-REL included); the rest minutes.
**Writes:** `release.json` of the full build; the archives in `$PP_OUT`.
**Check:** with `PP_RERANK_PROFILE=none` the third line exits 2 "unknown profile none" (expected). `query status`
lists two servers (embedder and reranker; one with no reranker adopted) on GPU 0, `up`;
`reports/release.md` shows `G-PAR: ok (median cosine 0.999…)` and `G-REL: ok (p50 … s, p95 … s)`; `verify-release`
`ok`; `regress` exits 0 with no `REGRESSION` line.
**If it fails:** `verify-release` exit 1: `run release --redo`, then again; still 1: another stage is writing
(`cat $PP_INDEX/.lock`), send both. G-PAR fail: the query profile serves another model than the corpus was embedded
with: send `scripts/serve-model.sh query status` and `reports/release.md`. G-REL fail: send the report; continue.
`regress` exit 1: send its output; continue.

### 5.13 The sample S2 under the same configuration

```bash
scripts/serve-model.sh query stop
scripts/paperparse-index init --index $PP_SAMPLE --config configs/index-85k-full.json --sample 5000 --sample-of $PP_INDEX --parsed $PP_PARSED
scripts/paperparse-index plan --index $PP_SAMPLE
```
**Takes:** seconds.
**Writes:** `$PP_SAMPLE/index.json` (the full build's settings, 5 000 papers, `sample_of` = the full release).
**Check:** `init` prints `ok: wrote …`; `plan` lists the same stages as 5.3's plan.
**If it fails:** `--sample-of`: "is itself a sample build": `$PP_INDEX` points at the wrong directory; fix it.

Then run steps 5.4 and 5.6–5.10 again with `$PP_SAMPLE` in place of `$PP_INDEX` in every command (1–2 h in total;
5.11 is not run on the sample: its sweep values come from the full build; leave out 5.7's two `run results` lines when
the plan of 5.3 listed `skip results`), stop the servers with the first three lines of 5.12, and finish with:

```bash
scripts/paperparse-index run release --index $PP_SAMPLE
scripts/paperparse-index verify-release --index $PP_SAMPLE
scripts/paperparse-index report --tar --index $PP_SAMPLE
cp $PP_SAMPLE/reports-pilot-5000.tar.gz $PP_OUT/reports-s2.tar.gz
```
**Takes:** release 2–5 min.
**Writes:** `$PP_SAMPLE/release.json`, `release-files-sample.txt`; the S2 report archive in `$PP_OUT`.
**Check:** `run release` ends `gate: pass`; `verify-release` `ok`. (A sample's G-PAR / G-REL are measured on the
laptop.)
**If it fails:** as 5.12.

## 6. Send back after visit 2

```text
reports-full.tar.gz    the full build's reports
bench-full.tar.gz      bench/ of the full build without the dataset cache
reports-s2.tar.gz      the sample S2's reports
```

Tell the owner the value of `$PP_SAMPLE`; the owner pulls S2 (≈ 6–10 GB). The full release stays in `$PP_INDEX`
and is not copied. For searches from the owner's laptop, leave the query servers running on one GPU:

```bash
PP_GPUS=0 scripts/serve-model.sh query start
scripts/serve-model.sh query status
```
**Takes:** up to 15 min.
**Writes:** pid files and logs under `$PP_INDEX/run/` and `$PP_INDEX/logs/`.
**Check:** two entries `up` on GPU 0 (one when no reranker was adopted).
**If it fails:** as 3.4. If the owner does not want remote search, run `scripts/serve-model.sh query stop` instead;
lexical, card, facet, graph and results searches keep working without it.

## 7. The owner's queries (any visit, whenever a query file arrives)

```bash
PP_GPUS=1 scripts/serve-model.sh $PP_EMBED_PROFILE start
PP_GPUS=2,3,4,5 scripts/serve-model.sh $PP_LLM_PROFILE start
scripts/paperparse-findbench add-set --index $PP_INDEX --file $PP_OUT/user-queries.tsv --name QS-U $(llm_eps | sed 's/--endpoint/--judge-endpoint/g')
scripts/serve-model.sh $PP_EMBED_PROFILE stop
scripts/serve-model.sh $PP_LLM_PROFILE stop
```
**Takes:** 10–30 min.
**Writes:** `bench/sets/qs-u.jsonl`, its runs and judgments, a new section in `reports/bench.md`.
**Check:** `add-set` exits 0 and prints the set's size.
**If it fails:** exit 2 naming a line of the file: send the message (the file is malformed). Exit 5: a server is down.

(The owner puts the file into `$PP_OUT` first; in visit 1 use the `PP_EMBED_PROFILE=embed-qwen3-4b` and
`PP_LLM_PROFILE=llm-qwen3.8-27b` values.)

## 8. Failures

### 8.1 Exit codes

| Exit | Meaning | What you do |
|---|---|---|
| 0 | the stage passed (a `WARN` line is advisory) | continue |
| 1 | `error.code` `stage_failed` or `error`: a crash | rerun the same command once; again 1: send the archive (8.4) |
| 1 | otherwise a check failed (`gate: fail`) | do what the step's "If it fails" says; else stop and send the archive |
| 2 | usage, preflight, a missing or out-of-date earlier stage, changed inputs | read the message: "inputs changed" → rerun with `--redo`; a missing stage → run it first; anything else → send it |
| 3 | not found (wrong `--index`) | fix the path |
| 4 | another run holds the lock | wait for it; `cat $PP_INDEX/.lock` shows which |
| 5 | a service does not answer (arXiv API, a model server) | restart that server (3.4 / 5.6), rerun; `run sweeps`: start the server its `next:` names |

### 8.2 Resuming

Every stage resumes when you run the same command again: finished shards, papers, pairs and runs are kept. After a
reboot: `source` the variables file, start the servers the interrupted step needs (3.4 / 5.6), rerun the step.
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

Send the two files, the command you ran, and its exit code.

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
| release, archives (3.19 / 5.12) | 10 min | 15–40 min | text tars ≈ 3 GB / 40 GB |
| sample S2 (5.13) | — | 1–2 h | 6–10 GB |
| **Total** | **≈ 12–20 h** | **≈ 18–30 h** | pilot ≈ 30 GB, full ≈ 250 GB |

These are design estimates scaled to this machine; `plan` (3.1, 5.5) prints the figures for the actual build, from
the census once `chunk` has run. Measured on 28 works on the laptop (the rehearsal of `scripts/index-rehearsal.sh`):
not run yet — the table of that run is added here when it exists.

## Appendix L — on the owner's laptop (not for the operator)

Variables on the laptop: `PP_SERVER` (the SSH name of the H100 machine), `PP_INDEX` / `PP_SAMPLE` (the values
the operator sent), `PP_LOCAL` (the laptop's copy of a sample), `PP_REPO_REMOTE` (the checkout on the server).

### L.1 Pull and verify a sample (S1 after visit 1, S2 after visit 2)

```bash
scripts/paperparse-index pull --from $PP_SERVER:$PP_INDEX --to $PP_LOCAL
scripts/paperparse-index verify-release --index $PP_LOCAL
```
**Takes:** 10–40 min for 10–15 GB.
**Writes:** the sample release in `$PP_LOCAL` (T1–T4), `pulled.json`.
**Check:** `pull` exits 0 with `tiers_present` T1–T4; `verify-release` `ok`.
**If it fails:** exit 5 or rsync 23: rerun (it resumes); `other_build`: `$PP_LOCAL` holds another release.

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

### L.3 Hosted fallback parity and the audit sheets

```bash
scripts/paperparse-index parity --index $PP_LOCAL --hosted-fallback
scripts/paperparse-findbench audit-apply --index $PP_LOCAL --pools $PP_LOCAL/bench/gold/audit-pools.tsv --agreement $PP_LOCAL/bench/gold/agreement.tsv
scripts/paperparse-findbench gold apply --index $PP_LOCAL --sheet $PP_LOCAL/bench/gold/audit-queries.tsv
```
**Takes:** seconds; the hosted parity costs < $0.01.
**Writes:** `gates.G-PAR-fallback`; the user's audit applied to judgments and the core gold.
**Check:** exit 0 each.
**If it fails:** the hosted parity refuses without consent (deny by default): enable the fallback with
`scripts/paperparse-index defaults set hosted_fallback <the release's hosted_fallback_candidate> --index $PP_LOCAL`
only if the owner approves; the sheets: exit 2 names the malformed row.

### L.4 The full configuration (after the review of visit 1)

```bash
scripts/paperparse-findbench sweep emit-config --index $PP_LOCAL --template configs/index-85k-full.template.json --out configs/index-85k-full.json
scripts/paperparse-index init --index $PP_LOCAL-config-check --config configs/index-85k-full.json --parsed $PP_LOCAL/papers
```
**Takes:** seconds.
**Writes:** `configs/index-85k-full.json` (every sweep placeholder filled; `sweeps_sha256`, `sweeps_adopted`,
`resweep`); a throw-away check directory.
**Check:** `emit-config` exits 0; after the review has replaced the three review placeholders (rich, dense kinds,
results) in the file, the `init` line exits 0 (it names any placeholder left). Delete the check directory, commit the
file, tag `index-85k-r2`.
**If it fails:** `sweeps not final`: the pilot's sweeps did not finish; read `reports/sweeps.md` of the bundle.

### L.5 Remote search on the full index (after visit 2)

```bash
export PAPERPARSE_REMOTE=$PP_SERVER PAPERPARSE_REMOTE_REPO=$PP_REPO_REMOTE PAPERPARSE_REMOTE_CORPUS=$PP_INDEX
scripts/paperparse-corpus-remote serve-status
scripts/paperparse-corpus-remote search "grammatical error correction Italian" --target paper -k 5
```
**Takes:** seconds (plus the SSH connection).
**Writes:** nothing.
**Check:** `serve-status` lists the query servers `up`; the search prints five papers.
**If it fails:** exit 5 `remote_unreachable`: SSH does not connect; servers down: ask the operator for section 6's
`query start`.

### L.6 Laptop checklist: manual checks still open

- [ ] **PKG-187 session fetch with Chandra.** `session fetch` of one open-access paper end to end (OA PDF → Chandra →
  side corpus → bm25 hit). It needs the GPU for Chandra, so the local Qwen server is stopped first and restarted
  afterwards (`curl -s 127.0.0.1:9931/health` ok again).
- [ ] **Live S2 check.** When Semantic Scholar stops answering 429 to keyless calls: one `session lookup` and one
  `session newer` against S2 (the keyed-429 fallback path included); until then the S2 path is unverified live.
- [ ] **Hosted fallback parity on the laptop (optional).** L.3's first line on S1 (< $0.01), after the owner's consent
  through `defaults set`.
- [ ] **G-RES2 tuple sheet.** Fill `bench/gold/results-tuples.tsv` (≥ 20 papers, complete coverage), then rerun bench
  step 11 on the sample (`run bench --steps 11`); G-RES2 is not decided before.
- [ ] **G-KW3.** A Claude Code session judges the keyword / facet sample of S1 (`reports/enrich-sample.tsv` in the
  report archive); the verdict goes into the release notes. Nothing waits for it.
- [ ] **G150 audit sheets.** Fill `bench/gold/audit-queries.tsv` (G-a … G-d), `audit-pools.tsv` and `agreement.tsv`, then
  L.3's `gold apply` and `audit-apply`; nothing waits for them.
