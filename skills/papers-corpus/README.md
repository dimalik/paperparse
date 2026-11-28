# papers-corpus skill — for the human who installs it

`SKILL.md` is generated; do not edit it by hand. The committed text finds the commands through
`$PAPERPARSE_REPO` (set it to this checkout in your shell profile) and names nothing of a machine:

    scripts/paperparse-index skill-text --out skills/papers-corpus/SKILL.md

To install a copy that names this checkout's path instead (no environment variable needed), render it at
install time into the skill directory outside the repository, e.g.:

    scripts/paperparse-index skill-text --repo "$PWD" --out ~/.claude/skills/papers-corpus/SKILL.md
    cp -r skills/papers-corpus/references ~/.claude/skills/papers-corpus/

The generator checks every command it names with `--help` and refuses a committed text with a home
directory, a user or host name, a `user@host` or a credential path in it (exit 1, the problems listed).

## Two corpora

- **The local sample** (5 000 papers, a sample release pulled from the server):

      scripts/paperparse-index pull --from USER@HOST:<sample index dir> --to <sample corpus dir>
      scripts/paperparse-index verify-release --index <sample corpus dir>

  `pull` takes the default tiers (T1 paper data, T2 `corpus.sqlite`, T3 vectors + first stages, T4 text),
  checks free space first, verifies every file and unpacks the text. A copy with only some tiers works
  for what it has: T1 alone gives card and facet search (`degraded` says so); reads without T4 return
  `tier_missing` (exit 3).
- **The full corpus** (85k papers) stays on the server and is searched through
  `scripts/paperparse-corpus-remote`, the same CLI over SSH. Set, e.g. in your shell profile:

      export PAPERPARSE_REMOTE=USER@HOST              # or an ssh alias
      export PAPERPARSE_REMOTE_REPO=<checkout on the server>
      export PAPERPARSE_REMOTE_CORPUS=<full index directory on the server>
      # optional: export PAPERPARSE_REMOTE_SSH_OPTS="-p 2222"

  Key-based SSH must work non-interactively (`ssh -o BatchMode=yes $PAPERPARSE_REMOTE true`). Without it
  the wrapper answers `remote_unreachable` (exit 5) and the agent falls back to the sample. Arguments
  reach the server as one argument each (POSIX single-quoting); maintenance and session commands and any
  `--corpus` / `--db` are refused before connecting. `scripts/paperparse-corpus-remote serve-status`
  shows whether the query servers (dense search, rerank) are up; starting them stays a human action on
  the server (`PP_GPUS=0 scripts/serve-model.sh query start`).

## Release defaults and paid calls (deny by default)

A release corpus searches with its own defaults (`release.json: defaults`: embedder, vector set, first
stage, lists per target, card profile, rerank model and pool, the sweeps' adopted params, `results` for
`find-results`); any option given on the command line wins, and the output names what was taken
(`release_defaults.applied`). Precedence when the release is made: the full release's defaults (a sample
built with `init --sample-of`) < bench choices < the regression pack's adopted variant < the sweeps.

Query models are local first (`scripts/serve-model.sh query start`, or `PAPERPARSE_EMBED_ENDPOINT`). A
hosted call is never made by default: a release writes `hosted_fallback` and `rerank_hosted_fallback` as
`null` and records the registry's fallbacks under `*_candidate`. A hosted model is used only

- per call: `--query-embedder allow-hosted`, `--rerank-fallback allow-hosted`, or an explicit hosted
  `--rerank <provider/model>`; or
- when a human enables it on that copy, after `parity --hosted-fallback` / `--rerank-fallback` passed:
  `scripts/paperparse-index defaults set hosted_fallback <candidate> --index DIR`.

A failed parity check sets the field back to `null`. `--no-rerank` turns a default reranker off. The
remote wrapper refuses every hosted opt-in.

## Laptop checks on the sample

    scripts/paperparse-findbench regress --index <sample> --update   # first time; afterwards without --update
    scripts/paperparse-index parity  --index <sample> --serving       # needs the local query embedder
    scripts/paperparse-index parity  --index <sample> --hosted-fallback   # < $0.01, needs the key
    scripts/paperparse-index parity  --index <sample> --rerank-fallback   # ≤ 20 hosted rerank calls; needs bench/runs
    scripts/paperparse-index latency --index <sample>
