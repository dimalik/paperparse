# Brief: bulk-parse papers with Chandra 2 on H100s (paperparse)

You are running the paperparse Chandra pipeline over a large set of academic PDFs on a machine with
several H100s. Goal: maximum pages/min **at the evaluated quality**, resumable, with outputs shipped
back to the owner's laptop. Personal, non-commercial use.

## Hard rules
- Text must stay faithful to the PDF. Do not change parser code to "clean up" output; report problems.
- No paid APIs. Never pass `--escalate` (that calls Opus). No API keys are needed for this job.
- Keep the evaluated recognition settings: 300 dpi (fixed in code; 200 dpi failed the quality gate),
  fp8 weights + fp8 KV cache (the page cache key records `serving="w-fp8,kv-fp8"`), and
  `--max-num-seqs 32` per vLLM server (64 lowered heading F1 by 1.3 % on the eval). Scale out by running
  more servers, not by changing these. If you want to change one, say so and stop; it needs a re-run of
  the quality gate on the laptop.
- Downloading: ACL Anthology at most 1 request/s; arXiv at most 1 request per 3 s, one connection
  (or the arXiv requester-pays S3 bucket only if the owner approves the AWS cost). No shadow libraries,
  nothing behind logins.

## 1. Setup
```bash
git clone git@github.com:dimalik/paperparse.git && cd paperparse      # private repo
python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest tests_ext -q -k "not wrapper and not live"   # should pass

# separate env for the server (versions used on the laptop)
python3.12 -m venv ~/env-chandra && ~/env-chandra/bin/pip install 'vllm==0.17.0'   # brings torch 2.10 / cu128
~/env-chandra/bin/pip install 'huggingface_hub[cli]'
~/env-chandra/bin/huggingface-cli download datalab-to/chandra-ocr-2 --revision af93b47d \
    --local-dir ~/weights/chandra-2/vlm
sha256sum ~/weights/chandra-2/vlm/model.safetensors   # must start with 0804568be9f099d6
```
`scripts/chandra-up.sh` has laptop paths and a single-GPU assumption. Don't use it here; start vLLM
directly with the same flags (below).

## 2. Servers: one vLLM per GPU first, then try two per GPU
```bash
serve() {  # serve <gpu> <port> <mem_fraction>
  CUDA_VISIBLE_DEVICES=$1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=1 \
  setsid nohup ~/env-chandra/bin/vllm serve ~/weights/chandra-2/vlm --host 127.0.0.1 --port $2 \
    --served-model-name chandra --dtype bfloat16 --quantization fp8 --kv-cache-dtype fp8 \
    --max-num-seqs 32 --max-model-len 18000 --max_num_batched_tokens 8192 \
    --gpu-memory-utilization $3 --no-enable-prefix-caching --no-enforce-eager \
    --mm-processor-kwargs '{"min_pixels": 3136, "max_pixels": 6291456}' \
    > ~/logs/chandra-gpu$1-$2.log 2>&1 < /dev/null &
}
mkdir -p ~/logs
for g in $(seq 0 $((NGPU-1))); do serve $g $((30114+g)) 0.85; done
# wait until each answers:  curl -sf http://127.0.0.1:30114/v1/models
```
Then try two servers per GPU (`0.42` memory each, ports 30114+2g and 30115+2g). On the laptop's
24 GB card one server at 32 sequences gave 14–18 pages/min; an H100 will likely be under-used by a
single 32-sequence server, which is why two (or three) per GPU may win. Keep whichever layout gives
more total pages/min in step 4.

## 3. Client: shard PDFs over servers
`paperparse-chandra parse` renders pages (CPU), sends them to the server, assembles and writes
`./<stem>.chandra/<stem>.{md,json}` plus figure crops. Passing many PDFs in one call pipelines pages
across PDFs. The page cache (`--cache-dir`) is keyed by PDF sha256 + page + settings, written
atomically, and safe to share between processes.

- PDF file names must be unique stems (use the Anthology / arXiv id: `2020.bea-1.1.pdf`, `2401.01234v2.pdf`).
- Per server: run 2 client processes, each with batches of ~20 PDFs and `-j 32`, so ~64 pages are in
  flight per 32-sequence server. Rendering at 300 dpi is CPU-heavy: watch CPU, and lower the number of
  client processes if CPU is at 100 % while GPUs are not.
- Resumable: skip a PDF whose `<stem>.chandra/<stem>.json` exists. Rerunning after a crash is cheap because
  finished pages come from the cache.
- Append one line per PDF to `manifest.jsonl`: `{id, source_url, pdf_sha256, pages, status, seconds, server}`.
  On failure, record the error and retry once at the end. Do not loop.

Example driver shape (write your own, ~50 lines):
```bash
cd ~/out/shard-$PORT
~/paperparse/scripts/paperparse-chandra parse --base-url http://127.0.0.1:$PORT/v1 \
    --cache-dir ~/chandra-cache -j 32 --quiet  ~/pdfs/batch-0001/*.pdf
```

## 4. Measure before the full run
Parse 200 PDFs and report:
- pages/min per GPU and in total, for each server layout;
- GPU utilisation and CPU utilisation;
- failures.

Extrapolate the time for the full set, then run it.

## 5. What to ship back (the laptop builds the index; you don't)
1. `out/` with every `<stem>.chandra/` dir (md, json, figures).
2. `chandra-cache/`, the raw per-page Chandra outputs. This is the most valuable part: it lets the
   laptop re-run assembly with future parser fixes without any GPU.
3. `manifest.jsonl` and the server logs' summary (pages/min, errors).

Pack it as tar.zst shards of about 10 GB with a sha256 list, and tell the owner the totals:
papers, pages, failures, GB. Don't run `paperparse-corpus add` or any embedding here.

## 6. Where the PDFs come from
If PDFs are already provided, use them. Otherwise, for the ACL Anthology:
- metadata: `https://github.com/acl-org/acl-anthology/tree/master/data/xml` (one XML per collection);
- paper id: new style `<collection>-<volume>.<paper>` (`2020.bea-1.1`); old style `W` collections use
  `W19-{vol:02d}{paper:02d}`, others `P19-{vol}{paper:03d}`; cross-check against the
  `<!-- https://aclanthology.org/ID/ -->` comment;
- PDF: `https://aclanthology.org/{id}.pdf` when the paper has a `<pdf>` element.

Branch `wip/pkg-161-bulk` has an unfinished planner and downloader for this. Use it only if it
works for you, and report what was broken.
