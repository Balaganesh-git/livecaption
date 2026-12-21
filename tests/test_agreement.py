from livecaption.asr.base import Word
from livecaption.asr.streaming import LocalAgreement


def words(*items):
    return [Word(s, e, t) for s, e, t in items]


def texts(ws):
    return [w.text for w in ws]


def test_commits_only_what_two_hypotheses_agree_on():
    la = LocalAgreement()
    assert la.insert(words((0, 0.4, " The"), (0.4, 0.8, " quack"))) == []
    committed = la.insert(words((0, 0.4, " The"), (0.4, 0.8, " quick"), (0.8, 1.2, " brown")))
    assert texts(committed) == [" The"]
    assert texts(la.pending) == [" quick", " brown"]
    committed = la.insert(words((0, 0.4, " The"), (0.4, 0.8, " quick"), (0.8, 1.2, " brown"), (1.2, 1.5, " fox")))
    assert texts(committed) == [" quick", " brown"]
    assert texts(la.pending) == [" fox"]


def test_case_and_punctuation_do_not_block_agreement():
    la = LocalAgreement()
    la.insert(words((0, 0.4, " lazy"), (0.4, 0.8, " dog")))
    committed = la.insert(words((0, 0.4, " Lazy"), (0.4, 0.8, " dog.")))
    assert texts(committed) == [" Lazy", " dog."]  # newest spelling wins


def test_already_committed_words_are_not_committed_again():
    la = LocalAgreement()
    la.insert(words((0, 0.4, " one"), (0.4, 0.8, " two")))
    assert texts(la.insert(words((0, 0.4, " one"), (0.4, 0.8, " two")))) == [" one", " two"]
    # Same words re-emitted with slightly shifted timestamps, followed by new ones.
    la.insert(words((0.05, 0.42, " one"), (0.45, 0.85, " two"), (0.9, 1.2, " three")))
    committed = la.insert(words((0.0, 0.4, " one"), (0.5, 0.8, " two"), (0.9, 1.2, " three")))
    assert texts(committed) == [" three"]


def test_flush_commits_pending_words():
    la = LocalAgreement()
    la.insert(words((0, 0.4, " hello"), (0.4, 0.8, " world")))
    assert texts(la.flush()) == [" hello", " world"]
    assert la.pending == []
    assert la.last_end == 0.8
    assert la.flush() == []


def test_skips_committed_words_by_text_even_with_wrong_timestamps():
    la = LocalAgreement()
    la.insert(words((0, 0.4, " one"), (0.4, 0.8, " two")))
    assert texts(la.insert(words((0, 0.4, " one"), (0.4, 0.8, " two"), (0.8, 1.0, " three")))) == [" one", " two"]
    # The same window re-recognised with badly misplaced timestamps (as when translating).
    late = words((5.0, 5.1, " one"), (5.1, 5.2, " two"), (5.2, 5.3, " three"), (5.3, 5.4, " four"))
    assert texts(la.insert(late)) == [" three"]
    later = words((6.0, 6.1, " One"), (6.1, 6.2, " two"), (6.2, 6.3, " three"), (6.3, 6.4, " four"), (6.4, 6.5, " five"))
    assert texts(la.insert(later)) == [" four"]
    assert texts(la.pending) == [" five"]


def test_anchors_on_last_committed_words_when_window_start_is_rephrased():
    la = LocalAgreement()
    la.insert(words((0, 1, " the"), (1, 2, " cat"), (2, 3, " sat")))
    la.insert(words((0, 1, " the"), (1, 2, " cat"), (2, 3, " sat"), (3, 4, " on")))
    rephrased = words((9, 9.1, " a"), (9.1, 9.2, " cat"), (9.2, 9.3, " sat"), (9.3, 9.4, " on"), (9.4, 9.5, " the"))
    assert texts(la.insert(rephrased)) == [" on"]
    assert texts(la.pending) == [" the"]
