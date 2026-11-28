# papers-corpus skill — for the human who installs it

`SKILL.md` is generated; do not edit it by hand:

    scripts/paperparse-index skill-text --repo /path/to/this/checkout --out skills/papers-corpus/SKILL.md

The generator checks every command it names with `--help` and refuses a text with a credential path,
a host name or a `user@host` in it (exit 1, the problems listed).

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

## Release defaults and query models

A release corpus searches with its own defaults (`release.json: defaults`: embedder, vector set, lists
per target, card profile, rerank model and pool, the sweeps' adopted params, `results`); any option given
on the command line wins, and the output names what was taken (`release_defaults.applied`). Query
models are local first (`scripts/serve-model.sh query start`, or `PAPERPARSE_EMBED_ENDPOINT`); the
registry's hosted fallback is used only when the release's `defaults.hosted_fallback` names one (set to
`null` by a failed `parity --hosted-fallback`) and is always named in `degraded`. An index directory
without a release never uses a hosted query embedder unless `--query-embedder allow-hosted` is given.
Edit a copy's defaults with `scripts/paperparse-index defaults set KEY VALUE --index DIR`.

## Laptop checks on the sample

    scripts/paperparse-findbench regress --index <sample> --update   # first time; afterwards without --update
    scripts/paperparse-index parity  --index <sample> --serving       # needs the local query embedder
    scripts/paperparse-index parity  --index <sample> --hosted-fallback   # < $0.01, needs the key
    scripts/paperparse-index latency --index <sample>
