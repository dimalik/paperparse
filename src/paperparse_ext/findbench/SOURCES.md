# Published query sets: fields, licences, cache layout (PKG-20261127-180)

**Status:** checked by the orchestrator against the public cards and APIs on 2026-11-28
(`handoffs/packages/PKG-20261127-180-sources-verified.md`). Still open:
- SPIQA's `explanation` field;
- CiteME's real header and delimiter (the repository is gated);
- whether QASA's `question_id` is globally unique;
- the LitSearch data licence.

Every loader checks its fields. A missing field raises `SourceFormatError` naming the source, the
file and the field, and the stage reports it as an advisory `source_errors`.

**Workflow:** `paperparse-findbench sets fetch --index $PP_INDEX [--only NAME]`, then
`paperparse-findbench sets build`. The cache is `bench/sets/cache/<source>/`. It is never committed.
`fetch.json` lists each downloaded file with its sha256. Parquet needs `pyarrow`: install the
optional extra with `pip install 'paperparse[bench]'`. Only the needed columns are read.

## LitSearch (`princeton-nlp/LitSearch`)
- Files: `query/full-00000-of-00001.parquet`, 597 rows with fields `query_set, query, specificity,
  quality, corpusids[int]`. Also `corpus_clean/full-0000[0-5]-of-00006.parquet`, 64 183 rows with
  fields `corpusid, title, abstract, citations, full_paper`, about 1.26 GB. Parquet only.
- Smaller corpus: `--only litsearch_mteb` (`mteb/LitSearchRetrieval`, MIT) fetches a 34 MB corpus with
  fields `{_id: "d<corpusid>", title, text}`. The princeton `query` file is still used for the
  categories. Its file path is not verified; the pattern is `corpus*`.
- Licence: the data licence is unstated on the card; the code is MIT (GitHub).

## QASPER (`allenai/qasper`)
- Location: `main` holds no data, only a loading script. The data is on revision
  `refs/convert/parquet` as `qasper/{train,validation,test}/0000.parquet`. Fields: `id` (the arXiv id)
  and `qas` (a dict of lists: `question, question_id, answers[i].answer[].evidence`). Evidence
  beginning `FLOAT SELECTED:` points at a figure or table.
- `dataset_infos.json` and README files are never read. Reading them was the old "'qas' missing" bug.
- Licence: CC BY 4.0.

## QASA (GitHub `lgresearch/QASA`)
- Files: `data/testset_answerable_1554_v1.1.json` and `data/testset_unanswerable_244_v1.1.json`
  (plain URLs). Each file is one object keyed "0", "1", … whose values hold `paper_id, title,
  question_id (per paper), question, question_section, question_trigger_sentence, question_type,
  evidential_info[{context, rationale}], composition, arxiv_id, s2orc_url, arxiv_url`.
- How the loader reads it: evidence = the `context` of each `evidential_info` entry;
  `question_id` = `<paper_id>#<question_id>`. Normalised rows `{arxiv_id, question, evidence}` are
  accepted too.
- Licence: MIT.

## SPIQA (`google/spiqa`, test-A)
- File: `test-A/SPIQA_testA.json`, shaped as `{paper: {qa: [{question, answer, explanation?,
  reference}], all_figures: {file: {caption, figure_type, content_type}}}}`. `explanation` is
  unverified (the card says "rationale"); it is not used.
- The image archives are not downloaded.
- Licence: CC BY 4.0.

## M3SciQA (`yale-nlp/M3SciQA`), probe only
- Files: `data/test-00000-of-00001.parquet` (97 MB) and `data/validation-…` (46 MB). Images are
  embedded in the files, so only `anchor_arxiv_id` and `reference_arxiv_id` are read. It has no
  titles.
- Licence: CC BY 4.0. Counts only.

## CiteME (`bethgelab/CiteME`), probe only
- File: `CiteME.tsv` (62 KB) with columns `id, excerpt, target_paper_title, target_paper_url,
  source_paper_title, source_paper_url, year, split` (the header is unverified).
- Access: the Hugging Face repository is gated, so anonymous requests get 401. Set `HF_TOKEN`; it is
  sent to huggingface.co only and never logged. Without a token, place `CiteME.tsv` by hand under
  `cache/citeme/`.
- Licence: CC BY-SA 4.0 (Hugging Face) / CC BY 4.0 (GitHub). Counts only.

All uses are personal, non-commercial research.
