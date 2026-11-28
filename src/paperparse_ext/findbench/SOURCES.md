# Published query sets: fields, licences, cache layout (PKG-20261127-180)

**Status: UNVERIFIED.** This run had no network, so no dataset card was opened and no file was
downloaded. The field names and licences below are from memory of the cards. Every loader in
`sets_sources.py` checks its fields. If a field is missing, it raises `SourceFormatError` naming the
source, the file and the field. The stage then records the error in `bench/sets/manifest.json`, writes
the set with `n: 0, counts: false` and warns (advisory `source_errors`).

**First run on the server:** `paperparse-findbench sets fetch --index $PP_INDEX`, then
`paperparse-findbench sets build`. Read `reports/benchsets.md` → "Source errors". Then correct this
file and the loader where a card differs.

Cache layout: `bench/sets/cache/<source>/…`. It is never committed. `fetch.json` lists every
downloaded file with its sha256. The loaders read `.jsonl`, `.json` and `.parquet` files (parquet
needs `pyarrow`).

## LitSearch (`princeton-nlp/LitSearch`; also `mteb/LitSearchRetrieval`)
- Fields: `query*` rows `{query, corpusids: [int], query_set, specificity, quality}`;
  `corpus_clean*` rows `{corpusid, title, abstract}`.
- Licence: MIT on the code repository as remembered. Not checked: read the card and record it.
- Use: QS-L / QS-L (any) / G-b by title-key mapping. QS-L′ is its own corpus, exported as chunk-shard
  lines under `bench/sets/litsearch-corpus/`.

## QASPER (`allenai/qasper`)
- Fields: release JSON `{arxiv_id: {title, abstract, full_text: [{section_name, paragraphs}], qas:
  [{question, question_id, answers: [{answer: {evidence: [str], unanswerable, …}}]}],
  figures_and_tables}}`. Hugging Face rows `{id, qas: {question: [], question_id: [], answers:
  [{answer: [{evidence}]}]}}` are also read.
- Licence: CC BY 4.0 (as remembered).
- Use: QS-Q / G-c. Evidence paragraphs are mapped by token F1 ≥ 0.8. `FLOAT SELECTED:` evidence maps
  to table / figure captions.

## QASA
- Fields: no download location is known here. Place normalised rows
  `{arxiv_id, question, evidence: [str], question_id?}` under `cache/qasa/` (converted from the
  release).
- Licence: not known. Check the release before use.
- Use: QS-Q, the same as QASPER.

## SPIQA (`google/spiqa`, test-A)
- Fields: `test-A/SPIQA_testA.json` `{paper key with arXiv id: {qa: [{question, answer, explanation,
  reference}], all_figures: {file: {caption, content_type, figure_type}}}}`.
- Licence: CC BY 4.0 (as remembered). The image archives are not needed and not downloaded.
- Use: QS-S. The reference is mapped to our figure / table record by caption ratio ≥ 0.85, with a
  kind check.

## M3SciQA (`yale-nlp/M3SciQA`) and CiteME (`bethgelab/CiteME`), probes only
- Fields: any JSON / JSON lines. The probe reads arXiv ids (by pattern) and `*title*` fields.
- Licences: not known (counts only; nothing is redistributed).
- Use: the counts of papers present in the corpus (`manifest.json: probes`). No query file.
