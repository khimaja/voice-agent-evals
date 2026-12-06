import pytest

from voice_agent_evals.text import align, cer, char_counts, graphemes, normalize, wer


def test_align_counts():
    c = align(list("kitten"), list("sitting"))
    assert (c.substitutions, c.deletions, c.insertions) == (2, 0, 1)
    assert c.errors == 3 and c.ref_len == 6


@pytest.mark.parametrize(
    "ref,hyp,expected",
    [
        ("the cat sat", "the cat sat", 0.0),
        ("a b c d", "a x c", 0.5),  # 1 sub + 1 del
        ("a b", "a b c", 0.5),  # 1 ins
        ("Hello, World!", "hello world", 0.0),
        ("It's 5 PM.", "its 5 pm", 0.0),
    ],
)
def test_wer(ref, hyp, expected):
    assert wer(ref, hyp) == pytest.approx(expected)


def test_empty_reference():
    assert wer("", "") is None
    assert wer("", "hello") == 1.0


def test_cer():
    assert cer("kitten", "sitting") == pytest.approx(0.5)


def test_hindi_punctuation_and_nukta():
    assert wer("मुझे कल डॉक्टर से मिलना है।", "मुझे कल डॉक्टर से मिलना है") == 0.0
    # precomposed QA (U+0958) vs KA + NUKTA must compare equal
    assert normalize("क़") == normalize("क़")


def test_telugu_zwnj_ignored():
    assert wer("నా ఆర్డర్‌ ఇంకా రాలేదు.", "నా ఆర్డర్ ఇంకా రాలేదు") == 0.0


def test_grapheme_clusters_keep_vowel_signs():
    assert graphemes("कि") == ["कि"]
    # missing anusvara: 1 deletion over 6 code points, but 1 substitution over 3 graphemes
    chars = char_counts("ठीक हैं", "ठीक है")
    assert (chars.deletions, chars.ref_len) == (1, 6)
    g = char_counts("ठीक हैं", "ठीक है", unit="grapheme")
    assert (g.substitutions, g.ref_len) == (1, 3)
