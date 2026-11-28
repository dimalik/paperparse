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

## The corpus: a sample copy (no SSH in this setup)

- **The local sample** (5 000 papers, a sample release). The server's operator writes a transfer directory
  (`paperparse-index export`, runbook sections 4 / 6) and hands it over on any medium; import it here:

      scripts/paperparse-index pull --from-dir <transfer directory> --to <sample corpus dir>
      scripts/paperparse-index verify-release --index <sample corpus dir>

  The import needs no network. It checks `MANIFEST.sha256`, `release.json` (its `release_sha256`, every path)
  and free space first, verifies every file, unpacks the text and resumes when run again. Default tiers: the
  bundle's (T1 paper data, T2 `corpus.sqlite`, T3 vectors + first stages, T4 text, B `bench/`); `--tier` /
  `--model` take a subset. A copy with only some tiers works for what it has: T1 alone gives card and facet
  search (`degraded` says so); reads without T4 return `tier_missing` (exit 3).
  (`pull --from USER@HOST:DIR`, rsync over SSH, still exists for setups with SSH.)
- **The full corpus** (85k papers) stays on the server. `scripts/paperparse-corpus-remote` (and `session
  search|expand --remote`) would search it over SSH; this setup has no SSH between the laptop and the server,
  so neither is used here. Where key-based SSH exists it works as before: set `PAPERPARSE_REMOTE` (user@host
  or an ssh alias), `PAPERPARSE_REMOTE_REPO`, `PAPERPARSE_REMOTE_CORPUS` (optional `PAPERPARSE_REMOTE_SSH_OPTS`);
  arguments reach the server as one argument each; maintenance and session commands, any `--corpus` / `--db`
  and every hosted opt-in are refused before connecting; without a connection it answers `remote_unreachable`
  (exit 5).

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

A failed parity check sets the field back to `null`. `--no-rerank` turns a default reranker off.

## Laptop checks on the sample

    scripts/paperparse-findbench regress --index <sample> --update   # first time; afterwards without --update
    scripts/paperparse-index parity  --index <sample> --serving       # needs the local query embedder
    scripts/paperparse-index parity  --index <sample> --hosted-fallback   # < $0.01, needs the key
    scripts/paperparse-index parity  --index <sample> --rerank-fallback   # ≤ 20 hosted rerank calls; needs bench/runs
    scripts/paperparse-index latency --index <sample>
