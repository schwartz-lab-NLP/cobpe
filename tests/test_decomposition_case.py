from cobpe.decomposition.bundle import _canonical_space_cap_base
from cobpe.decomposition.transforms import case_is_one_to_one, get_variation_transformations, set_first_alpha_case


def test_case_is_one_to_one():
    assert case_is_one_to_one("a") and case_is_one_to_one("A") and case_is_one_to_one("é")
    assert not case_is_one_to_one("ß")  # 'ß'.upper() == 'SS'
    assert not case_is_one_to_one("İ")  # 'İ'.lower() == 'i̇'


def test_set_first_alpha_case_uses_first_letter():
    assert set_first_alpha_case('"i', True) == '"I'
    assert set_first_alpha_case("word", True) == "Word"
    assert set_first_alpha_case("((", True) == "(("


def test_variations_capitalize_first_letter_not_first_character():
    assert '"I' in get_variation_transformations('"i')


def test_variations_skip_letters_without_one_to_one_case():
    for word in ("\u00dfe", "\u0130stanbul"):
        assert {surface.strip(" ") for surface in get_variation_transformations(word)} == {word}


def test_canonical_base_of_single_capital_is_lowercase():
    assert _canonical_space_cap_base(' "I', True) == '"i'
    assert _canonical_space_cap_base(" ABC", True) == "ABC"
    assert _canonical_space_cap_base(" İ", True) == "İ"


def test_no_space_variants_of_a_whitespace_led_word():
    assert all(not surface.startswith(" ") for surface in get_variation_transformations("\tfor"))
    assert _canonical_space_cap_base(" \tFor", True) is None
    assert _canonical_space_cap_base("\tFor", True) == "\tfor"


def test_paren_quote_prefix_value_names_its_own_marks():
    from cobpe.decomposition.affixes import detect_prefix_punctuation
    from cobpe.decomposition.constants import PREFIX_PUNCT_PAREN_SINGLE

    assert PREFIX_PUNCT_PAREN_SINGLE == "punct_prefix_('"
    assert detect_prefix_punctuation("('word") == (PREFIX_PUNCT_PAREN_SINGLE, "word")
