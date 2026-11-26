from enrich_helpers import PID_A, example_record

from paperparse_ext.enrich.schema import lang_norm, norm_term, profile_id, slug, validate


def test_example_record_is_valid():
    assert validate(example_record()) == []


def test_computed_keys_are_accepted():
    r = example_record()
    r["stats"] = {}
    r["profile_id"] = "x"
    r["facts"][0]["grounded"] = True
    r["facts"][0]["checks"] = {}
    r["keywords"][0]["in_text"] = False
    r["meta"]["tasks"][0]["evidence"][0]["found"] = True
    assert validate(r) == []


def _errs(mut):
    r = example_record()
    mut(r)
    return validate(r)


def test_missing_facts():
    errs = _errs(lambda r: r.pop("facts"))
    assert any(e.startswith("facts:") for e in errs)


def test_fact_without_quote():
    errs = _errs(lambda r: r["facts"][0].pop("quote"))
    assert "facts[0].quote: required string" in errs


def test_locator_row_without_object_id():
    errs = _errs(lambda r: r["facts"][0].__setitem__("locator", {"row": 3, "col": 1}))
    assert "facts[0].locator: needs object_id+row+col or block_id" in errs


def test_locator_both_forms_rejected():
    errs = _errs(lambda r: r["facts"][0]["locator"].__setitem__("block_id", "p001-b013"))
    assert "facts[0].locator: needs object_id+row+col or block_id" in errs


def test_unknown_paper_type():
    errs = _errs(lambda r: r["meta"].__setitem__("paper_type", "position"))
    assert any(e.startswith("meta.paper_type:") for e in errs)


def test_unknown_top_level_key():
    errs = _errs(lambda r: r.__setitem__("insights", []))
    assert "insights: unknown key" in errs


def test_unknown_nested_key_and_bad_evidence_id():
    errs = _errs(lambda r: r["meta"]["tasks"][0].update(confidence=0.9, evidence=[{"id": "p1", "quote": "x"}]))
    assert "meta.tasks[0].confidence: unknown key" in errs
    assert any(e.startswith("meta.tasks[0].evidence[0].id:") for e in errs)


def test_optional_fields_may_be_null_or_absent():
    def mut(r):
        r.pop("summary"); r.pop("usage"); r.pop("created")
        f = r["facts"][0]
        for k in ("unit", "split", "system", "setting", "language", "dataset", "task", "is_own"):
            f[k] = None
        r["facts"].append({"metric": "acc", "value": "1", "quote": "x", "locator": {"block_id": "p001-b013"}})
        r["meta"] = {}
    assert _errs(mut) == []


def test_bad_paper_id():
    assert any(e.startswith("paper_id:") for e in _errs(lambda r: r.__setitem__("paper_id", "XYZ")))
    assert validate(example_record(PID_A)) == []


def test_norm_term():
    assert norm_term("  Grammatical-Error  Correction (GEC)! ") == "grammatical error correction gec"
    assert norm_term("F0.5") == "f0 5"
    assert norm_term("ＢＥＲＴ") == "bert"
    assert norm_term(None) == ""


def test_lang_norm_and_profile_id():
    assert lang_norm("Italian", "it") == "it"
    assert lang_norm("Italian", "IT") == "italian"
    assert lang_norm("it") == "it"
    assert lang_norm("Italian") == "italian"
    assert slug("Hosted:OpenRouter:Qwen/Qwen3.5 27B") == "hosted-openrouter-qwen-qwen3.5-27b"
    assert profile_id({"prompt": "enrich/v1", "model": "hosted:openrouter:x/y"}) == "enrich-v1__hosted-openrouter-x-y"


def test_usage_seconds_optional():
    r = example_record()
    r["usage"]["seconds"] = 12.5
    assert validate(r) == []
    r["usage"]["seconds"] = "slow"
    assert "usage.seconds: must be a number or null" in validate(r)
    r["usage"]["latency"] = 1
    assert "usage.latency: unknown key" in validate(r)
