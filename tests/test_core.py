import json

import pytest

from dialect_msa.arabic import buckwalter_to_arabic, match_key, normalize_arabic
from dialect_msa.corpora import load_madar, load_padic
from dialect_msa.evaluate import score
from dialect_msa.prepare_data import hash_split
from dialect_msa.prepare_data import main as prepare_main
from dialect_msa.prompts import ShotPicker, build_messages, clean_output, encode_for_training


def test_buckwalter_basic():
    assert buckwalter_to_arabic("ktAb") == "كتاب"
    assert buckwalter_to_arabic(">nA $Ayf") == "أنا شايف"
    assert buckwalter_to_arabic("mdrsp") == "مدرسة"


def test_buckwalter_keeps_latin_acronyms_and_folds_presentation_forms():
    assert buckwalter_to_arabic("HAwl USB fyks") == "حاول USB فيكس"
    assert buckwalter_to_arabic("qﺎE") == "قاع"  # PADIC mixes presentation-form alef in


def test_normalize_and_match_key():
    assert normalize_arabic("أَحْمَد إلى مدرسة") == "احمد الي مدرسه"
    assert match_key("مرحبا، كيف الحال؟") == match_key("مرحبا كيف الحال")


def test_score_identity_and_multi_reference():
    hyps = ["ذهب الولد إلى المدرسة", "أنا لا أعرف"]
    s = score(hyps, [[h] for h in hyps])
    assert s["bleu"] == pytest.approx(100.0) and s["chrf++"] == pytest.approx(100.0)
    # a second reference that matches lifts the score; a varying count of refs is allowed
    one = score(["لا أعرف شيئا"], [["لا أعلم أي شيء"]])
    two = score(["لا أعرف شيئا"], [["لا أعلم أي شيء", "لا أعرف شيئا"]])
    assert two["chrf++"] > one["chrf++"]
    mixed = score(hyps, [[hyps[0], "مرجع آخر"], [hyps[1]]])
    assert mixed["chrf++"] == pytest.approx(100.0)


def test_score_normalized_ignores_hamza_spelling():
    s = score(["انا لا اعرف"], [["أنا لا أعرف"]])
    assert s["chrf++_norm"] == pytest.approx(100.0) and s["chrf++"] < 100


def test_clean_output():
    assert clean_output("الترجمة: أنا ذاهب\nNote: ...") == "أنا ذاهب"
    assert clean_output('"أنا ذاهب"') == "أنا ذاهب"
    assert clean_output("«أنا ذاهب»") == "أنا ذاهب"
    assert clean_output("\n\n") == ""
    # an introduction line ending in a colon is skipped
    assert clean_output('The sentence in Modern Standard Arabic is:\n\n"عذراً، لا أستطيع."') == "عذراً، لا أستطيع."
    assert clean_output("الترجمة:\nأنا ذاهب") == "أنا ذاهب"
    assert clean_output("سأترجمها إلى:\nأنا ذاهب") == "أنا ذاهب"
    assert clean_output("أنا ذاهب:") == "أنا ذاهب:"  # nothing follows, so it is the answer
    # a long Arabic line, or one with CJK, that ends in a colon is kept, not the drift after it
    assert clean_output("كان المفترض أن تأخذ الرحلة رقم ثمانية، يمكنني:\n你本应该") == \
        "كان المفترض أن تأخذ الرحلة رقم ثمانية، يمكنني:"


class CharTokenizer:
    """Minimal tokenizer without a chat template: one id per character."""
    chat_template = None
    bos_token = ""
    eos_token = "|"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_training_labels_mask_the_prompt():
    tok = CharTokenizer()
    ex = encode_for_training(tok, "شو بدك", "ماذا تريد", "AMM")
    answer = [i for i, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
    assert "".join(map(chr, answer)) == "ماذا تريد|"
    assert len(ex["input_ids"]) == len(ex["labels"]) == len(ex["attention_mask"])
    assert "Jordanian Arabic (Amman)" in "".join(map(chr, ex["input_ids"]))


def test_shot_picker_uses_train_only_and_is_deterministic():
    train = [{"id": f"t{i}", "corpus": "c", "dialect": "AMM", "region": "LEV",
              "src": f"s{i}", "refs": [f"r{i}"]} for i in range(20)]
    picker = ShotPicker(train, k=3, seed=1)
    rec = {"corpus": "c", "dialect": "AMM", "region": "LEV"}
    shots = picker(rec)
    assert len(shots) == 3 and shots == ShotPicker(train, k=3, seed=1)(rec)
    msgs = build_messages("x", "AMM", shots)
    assert [m["role"] for m in msgs] == ["system"] + ["user", "assistant"] * 3 + ["user"]
    # an unseen dialect falls back to its region
    assert len(picker({"corpus": "nadi", "dialect": "JOR", "region": "LEV"})) == 3


def test_hash_split_is_deterministic_and_roughly_80_10_10():
    splits = [hash_split(f"sentence {i}") for i in range(5000)]
    assert splits == [hash_split(f"sentence {i}") for i in range(5000)]
    assert 0.07 < splits.count("test") / 5000 < 0.13
    assert 0.07 < splits.count("dev") / 5000 < 0.13


def _write_madar(tmp_path):
    # same layout as the v1.1 release
    header = "sentID.BTEC\tsplit\tlang\tsent\n"
    msa = header + ("0\tcorpus-6-train\tMSA\tشكرا لك\n"
                    "1\tcorpus-6-test-corpus-26-train\tMSA\tماذا تريد\n"
                    "2\tcorpus-6-test-corpus-26-test\tMSA\tأين المحطة\n")
    cai = header + "0\tcorpus-6-train\tCAI\tمتشكر\n1\tcorpus-6-test-corpus-26-train\tCAI\tعايز ايه\n"
    amm = header + "1\tcorpus-6-test-corpus-26-train\tAMM\tشو بدك\n2\tcorpus-6-test-corpus-26-test\tAMM\tوين المحطة\n"
    index = "sentID.BTEC\tsplit\tlang\n0\tcorpus-6-train\tEN\n"
    folder = tmp_path / "MADAR_Corpus"
    folder.mkdir()
    for name, text in (("MSA", msa), ("Cairo", cai), ("Amman", amm), ("English.index", index)):
        (folder / f"MADAR.corpus.{name}.tsv").write_text(text, encoding="utf-8")


def test_madar_loader_pairs_on_sentence_id_and_split(tmp_path):
    _write_madar(tmp_path)
    recs = {(r["corpus"], r["dialect"], r["split"]): r for r in load_madar(tmp_path)}
    assert set(recs) == {("madar6", "CAI", "train"), ("madar26", "CAI", "train"),
                         ("madar26", "AMM", "train"), ("madar26", "AMM", "test")}
    assert recs["madar26", "AMM", "train"]["src"] == "شو بدك"
    assert recs["madar26", "AMM", "train"]["refs"] == ["ماذا تريد"]
    assert recs["madar6", "CAI", "train"]["refs"] == ["شكرا لك"]
    assert recs["madar26", "AMM", "test"]["region"] == "LEV"


def test_madar_text_unescapes_quotes_and_attaches_punctuation():
    from dialect_msa.corpora import _madar_text
    assert _madar_text('"نحن في محطة "" جونز ستريت "" ."') == 'نحن في محطة "جونز ستريت".'
    assert _madar_text("دجاج ، من فضلك .") == "دجاج، من فضلك."
    assert _madar_text("هل لديكم مقاعد ؟ !") == "هل لديكم مقاعد؟!"
    assert _madar_text("وين المحطة؟") == "وين المحطة؟"


def test_madar_loader_reports_unexpected_layout(tmp_path):
    (tmp_path / "x.tsv").write_text("a\tb\n1\t2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected columns"):
        list(load_madar(tmp_path))


def test_padic_realigns_shifted_rows_and_skips_copies(tmp_path):
    # the SYRIAN column is shifted down one row, with a copied cell, as in parts of PADIC
    xml = """<PADIC>
      <Sentence><MODERN-STANDARD-ARABIC>Albyt kbyr</MODERN-STANDARD-ARABIC><SYRIAN>Albyt kbyr ktyr</SYRIAN></Sentence>
      <Sentence><MODERN-STANDARD-ARABIC>AlsyArp jmylp</MODERN-STANDARD-ARABIC><SYRIAN>Albyt kbyr ktyr</SYRIAN></Sentence>
      <Sentence><MODERN-STANDARD-ARABIC>AlTqs bArd Alywm</MODERN-STANDARD-ARABIC><SYRIAN>AlsyArp jmylp ktyr</SYRIAN></Sentence>
    </PADIC>"""
    path = tmp_path / "PADIC.xml"
    path.write_text(xml, encoding="utf-8")
    stats = {}
    pairs = {(r["src"], r["refs"][0]) for r in load_padic(path, stats=stats)}
    assert pairs == {("البيت كبير كتير", "البيت كبير"), ("السيارة جميلة كتير", "السيارة جميلة")}
    assert stats["SYR"] == {"kept_same_row": 1, "realigned": 2, "dropped": 0}


def test_prepare_data_leakage_guard(tmp_path):
    rows = "dialect\tsource\treference\n"
    train = rows + "JOR\tشو بدك\tماذا تريد\nJOR\tوين رايح\tإلى أين تذهب\n"
    test = rows + "JOR\tشو بدك يا زلمة\tماذا تريد\n"  # same MSA as a train pair
    (tmp_path / "train.tsv").write_text(train, encoding="utf-8")
    (tmp_path / "test.tsv").write_text(test, encoding="utf-8")
    out = tmp_path / "out"
    prepare_main(["--generic", f"toy:train:{tmp_path / 'train.tsv'}",
                  "--generic", f"toy:test:{tmp_path / 'test.tsv'}", "--out", str(out)])
    kept = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["src"] for r in kept] == ["وين رايح"]
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert stats["train_pairs_removed_by_leakage_guard"] == {"toy": 1}


def test_clean_output_keeps_cjk_drift_lines():
    assert clean_output("كان你应该翻译为：\n你应该预订") == "كان你应该翻译为："
