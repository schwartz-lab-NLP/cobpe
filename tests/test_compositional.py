import json

import pytest
import torch

from nanochat.compositional import CompositionalSpec, CompositionalTokenizer
from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.gpt import GPT, GPTConfig


class ToyTokenizer:
    def __init__(self):
        self._bos = 99
        self._enc = {
            "a": [1],
            "b": [2],
            "ab": [1, 2],
            "cab": [3, 1, 2],
            "canted": [40],
            "dog": [20],
            "search": [82],
            "Search": [80, 81],
            "The cat": [70, 71, 72, 51],
            "\n\n": [30],
        }
        self._dec = {
            1: "a",
            2: "b",
            3: "c",
            10: "A",
            11: "B",
            12: "AB",
            13: "ab",
            20: "dog",
            21: "a",
            22: "b",
            31: "cant",
            32: " ed",
            40: "Canted",
            50: "the",
            51: "cat",
            70: "T",
            71: "he",
            72: " ",
            80: "S",
            81: "earch",
            82: "search",
            30: "\n\n",
            99: "<bos>",
        }

    def encode(self, text, prepend=None, append=None, num_threads=8):
        if isinstance(text, list):
            return [self.encode(t, prepend=prepend, append=append, num_threads=num_threads) for t in text]
        ids = list(self._enc[text])
        if prepend is not None:
            ids = [prepend] + ids
        if append is not None:
            ids = ids + [append]
        return ids

    def decode(self, ids):
        return "".join(self._dec[int(token_id)] for token_id in ids)

    def encode_special(self, text):
        if text == "<|bos|>":
            return self._bos
        raise KeyError(text)

    def get_bos_token_id(self):
        return self._bos


class SurfaceTokenizer:
    def __init__(self, enc, dec):
        self._enc = {key: list(value) for key, value in enc.items()}
        self._dec = {int(key): value for key, value in dec.items()}

    def encode(self, text, prepend=None, append=None, num_threads=8):
        if isinstance(text, list):
            return [self.encode(t, prepend=prepend, append=append, num_threads=num_threads) for t in text]
        ids = list(self._enc[text])
        if prepend is not None:
            ids = [prepend] + ids
        if append is not None:
            ids = ids + [append]
        return ids

    def decode(self, ids):
        return "".join(self._dec[int(token_id)] for token_id in ids)


class FragmentedDecodeTokenizer:
    def decode(self, ids):
        key = tuple(int(token_id) for token_id in ids)
        if key == (1,):
            return "�"
        if key == (2,):
            return "�"
        if key == (1, 2):
            return "é"
        return "".join(self.decode([token_id]) for token_id in key)


class ByteFragmentTokenizer:
    def __init__(self):
        self._rank_to_bytes = {token_id: bytes([token_id]) for token_id in range(256)}
        self.enc = type("Enc", (), {})()
        self.enc._mergeable_ranks = {
            token_bytes: token_id for token_id, token_bytes in self._rank_to_bytes.items()
        }

    def encode(self, text, prepend=None, append=None, num_threads=8):
        if isinstance(text, list):
            return [self.encode(t, prepend=prepend, append=append, num_threads=num_threads) for t in text]
        ids = list(text.encode("utf-8"))
        if prepend is not None:
            ids = [prepend] + ids
        if append is not None:
            ids = ids + [append]
        return ids

    def decode(self, ids):
        return b"".join(self._rank_to_bytes[int(token_id)] for token_id in ids).decode("utf-8", errors="replace")


def test_compositional_spec_apply_longest_match_and_fallback():
    spec = CompositionalSpec.from_dict(
        {
            "version": 1,
            "num_modifier_groups": 2,
            "default_modifier": [0, 0],
            "entries": [
                {
                    "token_ids": [1],
                    "base_ids": [10],
                    "modifier": [1, 0],
                    "surface": "A",
                },
                {
                    "token_ids": [1, 2],
                    "base_ids": [12],
                    "modifier": [2, 0],
                    "surface": "AB",
                },
            ],
        }
    )

    token_ids, modifier_rows = spec.apply([3, 1, 2])
    assert token_ids == [3, 12]
    assert modifier_rows == [[0, 0], [2, 0]]


def test_compositional_tokenizer_batch_encode_and_decode():
    tokenizer = CompositionalTokenizer(
        ToyTokenizer(),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 2,
                "default_modifier": [0, 0],
                "entries": [
                    {
                        "token_ids": [1, 2],
                        "base_ids": [12],
                        "modifier": [2, 0],
                        "surface": "AB",
                    }
                ],
                "inverse_entries": [
                    {"base_id": 12, "modifier": [2, 0], "surface": "AB"},
                ],
            }
        ),
    )

    encoded = tokenizer.encode_with_modifiers(["ab"], prepend=tokenizer.get_bos_token_id())
    assert encoded == [([99, 12], [[0, 0], [2, 0]])]

    decoded = tokenizer.decode_with_modifiers([12], [[2, 0]])
    assert decoded == "AB"


def test_multi_token_reverse_decode_does_not_duplicate_surface_modifier():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer({"AB-": [1, 2], "AB": [10, 11]}, {1: "A", 2: "B", 10: "A", 11: "B"}),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "group_names": ["suffix_punctuation"],
                "group_value_names": {"suffix_punctuation": ["no_suffix", "punct_suffix_-"]},
                "default_modifier": [0],
                "entries": [
                    {
                        "token_ids": [1],
                        "base_ids": [10, 11],
                        "modifier_rows": [[1], [0]],
                        "surface": "AB-",
                    },
                ],
            }
        ),
    )

    assert tokenizer.decode_with_modifiers([10, 11], [[1], [0]]) == "AB-"


def test_compositional_python_path_preserves_punctuation_on_nonlexical_bases():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer({"([": [1]}, {1: "([", 10: "["}),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "group_names": ["prefix_punctuation"],
                "group_value_names": {
                    "prefix_punctuation": ["no_prefix", "punct_prefix_("],
                },
                "default_modifier": [0],
                "entries": [
                    {
                        "token_ids": [1],
                        "base_ids": [10],
                        "modifier_rows": [[1]],
                        "surface": "([",
                    },
                ],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("([")
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "(["


def test_compositional_spec_to_rust_config_exports_runtime_contract():
    spec = CompositionalSpec.from_dict(
        {
            "version": 1,
            "num_modifier_groups": 4,
            "group_names": [
                "space_prefix",
                "determiners",
                "prepositions",
                "suffix_punctuation",
            ],
            "group_value_names": {
                "space_prefix": ["no_space_prefix", "with_space_prefix"],
                "determiners": ["no_determiner", "det_the"],
                "prepositions": ["no_preposition", "prep_on"],
                "suffix_punctuation": ["no_suffix", "punct_suffix_!"],
            },
            "default_modifier": [0, 0, 0, 0],
            "entries": [
                {
                    "token_ids": [1, 2],
                    "base_ids": [10],
                    "modifier_rows": [[1, 1, 2, 0]],
                    "surface": "on the dog",
                }
            ],
        }
    )

    config = spec.to_rust_config(tokenizer_json='{"version":"1.0"}')
    assert config["group_names"] == [
        "space_prefix",
        "determiners",
        "prepositions",
        "suffix_punctuation",
    ]
    assert config["token_meta"] == []
    assert config["reverse_entries"] == [
        {
            "token_ids": [1, 2],
            "base_ids": [10],
            "modifier_rows": [[1, 1, 2, 0]],
            "surface": "on the dog",
        }
    ]
    assert config["runtime"]["group_indices"]["space_prefix"] == 0
    assert config["runtime"]["literal_maps"]["determiners"]["the"] == {
        "group_name": "determiners",
        "rel_idx": 1,
    }
    assert config["runtime"]["literal_maps"]["prepositions"]["on"] == {
        "group_name": "prepositions",
        "rel_idx": 1,
    }
    assert config["runtime"]["literal_maps"]["suffix_punctuation"]["!"] == {
        "group_name": "suffix_punctuation",
        "rel_idx": 1,
    }
    assert config["runtime"]["multi_token_first_group_indices"] == [0, 1, 2]
    assert config["runtime"]["attachment_limits"] == {
        "max_prefix_punctuation": 1,
        "max_suffix_punctuation": 1,
    }


def test_compositional_decode_uses_reverse_span_match_for_multi_token_entries():
    tokenizer = CompositionalTokenizer(
        ToyTokenizer(),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 2,
                "group_names": ["space_prefix", "base_capitalization"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "base_capitalization": ["no_capitalization", "add_capitalization"],
                },
                "default_modifier": [0, 0],
                "entries": [
                    {
                        "token_ids": [1, 2],
                        "base_ids": [21, 22],
                        "modifier_rows": [[1, 0], [0, 0]],
                        "surface": "ab",
                    }
                ],
            }
        ),
    )

    decoded = tokenizer.decode_with_modifiers([21, 22], [[1, 0], [0, 0]])
    assert decoded == " ab"


def test_compositional_decode_synthesizes_space_and_case_from_modifier_names():
    tokenizer = CompositionalTokenizer(
        ToyTokenizer(),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 2,
                "group_names": ["space_prefix", "base_capitalization"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "base_capitalization": ["no_capitalization", "add_capitalization"],
                },
                "default_modifier": [0, 0],
                "entries": [
                    {
                        "token_ids": [1, 2],
                        "base_ids": [13],
                        "modifier_rows": [[1, 1]],
                        "surface": "ab",
                    }
                ],
            }
        ),
    )

    decoded = tokenizer.decode_with_modifiers([13], [[1, 1]])
    assert decoded == " Ab"


def test_compositional_decode_uses_base_surface_instead_of_variant_surface():
    tokenizer = CompositionalTokenizer(
        ToyTokenizer(),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "group_names": ["determiners"],
                "group_value_names": {
                    "determiners": ["no_determiner", "det_the"],
                },
                "default_modifier": [0],
                "entries": [
                    {
                        "token_ids": [1, 20],
                        "base_ids": [20],
                        "modifier_rows": [[1]],
                        "surface": "the dog",
                    }
                ],
                "inverse_entries": [
                    {"base_id": 20, "modifier": [1], "surface": "the dog"},
                ],
            }
        ),
    )

    decoded = tokenizer.decode_with_modifiers([20], [[1]])
    assert decoded == "the dog"


def test_compositional_python_path_detaches_raw_function_words_without_duplication():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {
                "The cat sat on the mat.": [1, 2, 3, 2, 4, 2, 5, 2, 6, 2, 7, 8],
            },
            {
                1: "The",
                2: " ",
                3: "cat",
                4: "sat",
                5: "on",
                6: "the",
                7: "mat",
                8: ".",
            },
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 5,
                "group_names": [
                    "space_prefix",
                    "determiners",
                    "article_capitalization",
                    "prepositions",
                    "suffix_punctuation",
                ],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "determiners": ["no_determiner", "det_the"],
                    "article_capitalization": ["no_article_cap", "add_article_cap"],
                    "prepositions": ["no_preposition", "prep_on"],
                    "suffix_punctuation": ["no_suffix", "punct_suffix_."],
                },
                "default_modifier": [0, 0, 0, 0, 0],
                "entries": [],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("The cat sat on the mat.")
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "The cat sat on the mat."


def test_compositional_python_path_keeps_punctuation_only_matches_literal():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"[": [10]},
            {10: "["},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "group_names": ["prefix_punctuation"],
                "group_value_names": {
                    "prefix_punctuation": ["no_prefix", "punct_prefix_["],
                },
                "default_modifier": [0],
                "entries": [
                    {
                        "token_ids": [10],
                        "base_ids": [10],
                        "modifier": [1],
                        "surface": "[",
                    }
                ],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("[")
    assert token_ids == [10]
    assert modifier_rows == [[0]]
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "["


def test_compositional_python_path_flushes_unattached_detached_prefixes():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"for your": [1, 2, 3]},
            {1: "for", 2: " ", 3: "your"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 3,
                "group_names": ["space_prefix", "determiners", "prepositions"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "determiners": ["no_determiner", "det_your"],
                    "prepositions": ["no_preposition", "prep_for"],
                },
                "default_modifier": [0, 0, 0],
                "entries": [],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("for your")
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "for your"


def test_compositional_python_path_flushes_pending_literal_span_with_leading_space():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {'for "your': [1, 2, 3, 4]},
            {1: "for", 2: " ", 3: '"', 4: "your"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 4,
                "group_names": ["space_prefix", "determiners", "prepositions", "prefix_punctuation"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "determiners": ["no_determiner", "det_your"],
                    "prepositions": ["no_preposition", "prep_for"],
                    "prefix_punctuation": ["no_prefix", 'punct_prefix_"'],
                },
                "default_modifier": [0, 0, 0, 0],
                "entries": [],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers('for "your')
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == 'for "your'


def test_compositional_python_path_flushes_pending_preposition_span_with_leading_space():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"found on the": [1, 2, 3, 2, 4]},
            {1: "found", 2: " ", 3: "on", 4: "the"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 3,
                "group_names": ["space_prefix", "determiners", "prepositions"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "determiners": ["no_determiner", "det_the"],
                    "prepositions": ["no_preposition", "prep_on"],
                },
                "default_modifier": [0, 0, 0],
                "entries": [],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("found on the")
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "found on the"


def test_compositional_python_path_clears_invalid_bos_space_prefix():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"books": [10]},
            {10: "books", 20: "books"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "group_names": ["space_prefix"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                },
                "default_modifier": [0],
                "entries": [
                    {
                        "token_ids": [10],
                        "base_ids": [20],
                        "modifier": [1],
                        "surface": "books",
                    }
                ],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("books")
    assert modifier_rows == [[0]]
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "books"


def test_compositional_python_path_clears_contextual_space_after_joiner():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"well-trained": [1, 2, 3]},
            {1: "well", 2: "-", 3: "trained", 11: "well", 13: "trained"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 2,
                "group_names": ["space_prefix", "suffix_punctuation"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "suffix_punctuation": ["no_suffix", "punct_suffix_-"],
                },
                "default_modifier": [0, 0],
                "entries": [
                    {
                        "token_ids": [1],
                        "base_ids": [11],
                        "modifier": [0, 0],
                        "surface": "well",
                    },
                    {
                        "token_ids": [3],
                        "base_ids": [13],
                        "modifier": [1, 0],
                        "surface": "trained",
                    },
                ],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("well-trained")
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "well-trained"


def test_compositional_python_path_clears_contextual_cap_after_apostrophe():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"friend's": [1, 2, 3]},
            {1: "friend", 2: "'", 3: "s", 11: "friend", 13: "s"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 3,
                "group_names": ["space_prefix", "base_capitalization", "suffix_punctuation"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "base_capitalization": ["no_capitalization", "add_capitalization"],
                    "suffix_punctuation": ["no_suffix", "punct_suffix_'"],
                },
                "default_modifier": [0, 0, 0],
                "entries": [
                    {
                        "token_ids": [1],
                        "base_ids": [11],
                        "modifier": [0, 0, 0],
                        "surface": "friend",
                    },
                    {
                        "token_ids": [3],
                        "base_ids": [13],
                        "modifier": [1, 1, 0],
                        "surface": "s",
                    },
                ],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("friend's")
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "friend's"


def test_compositional_python_path_preserves_suffix_case_not_in_metadata():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"shakespeare'S": [1, 2]},
            {1: "shakespeare", 2: "'S"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "group_names": ["suffix_punctuation"],
                "group_value_names": {
                    "suffix_punctuation": ["no_suffix", "punct_suffix_'s"],
                },
                "default_modifier": [0],
                "entries": [],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("shakespeare'S")
    assert token_ids == [1, 2]
    assert modifier_rows == [[0], [0]]
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "shakespeare'S"


def test_compositional_python_path_preserves_literal_space_before_dash():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"a – b": [1, 2, 3, 2, 4]},
            {1: "a", 2: " ", 3: "–", 4: "b"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "group_names": ["space_prefix"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                },
                "default_modifier": [0],
                "entries": [],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("a – b")
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "a – b"


def test_compositional_decode_preserves_native_surface_for_default_rows():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"unused": [1]},
            {1: "found", 2: " on", 3: " the", 4: " website"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "group_names": ["space_prefix"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                },
                "default_modifier": [0],
                "entries": [],
            }
        ),
    )

    text = tokenizer.decode_with_modifiers([1, 2, 3, 4], [[0], [0], [0], [0]])
    assert text == "found on the website"


def test_compositional_decode_coalesces_literal_default_runs():
    tokenizer = CompositionalTokenizer(
        FragmentedDecodeTokenizer(),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "group_names": ["space_prefix"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                },
                "default_modifier": [0],
                "entries": [],
            }
        ),
    )

    text = tokenizer.decode_with_modifiers([1, 2], [[0], [0]])
    assert text == "é"


def test_compositional_decode_synthesizes_byte_fragment_component_space_prefix():
    tokenizer = CompositionalTokenizer(
        ByteFragmentTokenizer(),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "group_names": ["space_prefix"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                },
                "default_modifier": [0],
                "entries": [],
            }
        ),
    )

    text = tokenizer.decode_with_modifiers([195, 169], [[1], [0]])
    assert text == " é"


def test_compositional_decode_synthesizes_byte_fragment_component_suffix():
    tokenizer = CompositionalTokenizer(
        ByteFragmentTokenizer(),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "group_names": ["suffix_punctuation"],
                "group_value_names": {
                    "suffix_punctuation": ["no_suffix", "punct_suffix_."],
                },
                "default_modifier": [0],
                "entries": [],
            }
        ),
    )

    text = tokenizer.decode_with_modifiers([195, 169], [[0], [1]])
    assert text == "é."


def test_compositional_decode_prioritizes_utf8_components_over_reverse_entries():
    tokenizer = CompositionalTokenizer(
        ByteFragmentTokenizer(),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "group_names": ["space_prefix"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                },
                "default_modifier": [0],
                "entries": [
                    {
                        "token_ids": [999],
                        "base_ids": [195],
                        "modifier_rows": [[1]],
                        "surface": " �",
                    },
                ],
            }
        ),
    )

    assert tokenizer.decode_with_modifiers([195, 169], [[1], [0]]) == " é"


def test_compositional_decode_does_not_split_byte_component_after_default_token():
    tokenizer = CompositionalTokenizer(
        ByteFragmentTokenizer(),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "group_names": ["suffix_punctuation"],
                "group_value_names": {
                    "suffix_punctuation": ["no_suffix", "punct_suffix_."],
                },
                "default_modifier": [0],
                "entries": [],
            }
        ),
    )

    text = tokenizer.decode_with_modifiers([97, 195, 169], [[0], [0], [1]])
    assert text == "aé."


def test_compositional_python_path_attaches_modifiers_to_byte_fragment_component():
    tokenizer = CompositionalTokenizer(
        ByteFragmentTokenizer(),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 2,
                "group_names": ["space_prefix", "suffix_punctuation"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "suffix_punctuation": ["no_suffix", "punct_suffix_."],
                },
                "default_modifier": [0, 0],
                "entries": [],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers(" é.")
    assert token_ids == [195, 169]
    assert modifier_rows == [[1, 0], [0, 1]]
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == " é."


def test_compositional_utf8_len_counts_byte_fragments_without_replacement_chars():
    tokenizer = CompositionalTokenizer(
        ByteFragmentTokenizer(),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 2,
                "group_names": ["space_prefix", "suffix_punctuation"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "suffix_punctuation": ["no_suffix", "punct_suffix_."],
                },
                "default_modifier": [0, 0],
                "entries": [],
            }
        ),
    )

    assert tokenizer.utf8_len_with_modifiers_batch(
        [195, 169, 195, 169],
        [[1, 0], [0, 0], [0, 0], [0, 1]],
    ) == [2, 1, 1, 2]


def test_compositional_utf8_len_matches_decoded_space_prefixed_token_modifiers():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer({" dog": [20]}, {20: " dog"}),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 5,
                "group_names": [
                    "space_prefix",
                    "determiners",
                    "prepositions",
                    "prefix_punctuation",
                    "suffix_punctuation",
                ],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "determiners": ["no_determiner", "det_the"],
                    "prepositions": ["no_preposition", "prep_on"],
                    "prefix_punctuation": ["no_prefix", 'punct_prefix_"'],
                    "suffix_punctuation": ["no_suffix", "punct_suffix_."],
                },
                "default_modifier": [0, 0, 0, 0, 0],
                "entries": [],
            }
        ),
    )
    rows = [
        [0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 1],
        [1, 1, 1, 1, 1],
    ]

    fast = tokenizer.utf8_len_with_modifiers_batch([20] * len(rows), rows)
    decoded_lens = [
        len(tokenizer.decode_token_with_modifiers(20, row).encode("utf-8"))
        for row in rows
    ]

    assert fast == decoded_lens
    assert fast == [4, 4, 7, 6, 4, 4, 13]


def test_rust_utf8_len_matches_decoded_space_prefixed_token_modifiers():
    rust_mod = pytest.importorskip("nanochat_compositional_rust")
    processor = rust_mod.CompositionalProcessor(
        json.dumps(
            {
                "version": 1,
                "num_modifier_groups": 5,
                "default_modifier": [0, 0, 0, 0, 0],
                "group_names": [
                    "space_prefix",
                    "determiners",
                    "prepositions",
                    "prefix_punctuation",
                    "suffix_punctuation",
                ],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "determiners": ["no_determiner", "det_the"],
                    "prepositions": ["no_preposition", "prep_on"],
                    "prefix_punctuation": ["no_prefix", 'punct_prefix_"'],
                    "suffix_punctuation": ["no_suffix", "punct_suffix_."],
                },
                "entries": [],
                "reverse_entries": [],
                "token_meta": [
                    {
                        "token_text": " dog",
                        "canonical_surface": "dog",
                        "has_space_prefix": True,
                        "has_word_char": True,
                        "is_whitespace_only": False,
                        "is_single_ascii_space": False,
                        "is_byte_fallback": False,
                        "is_base_cap_representable": True,
                    }
                ],
                "runtime": {
                    "group_indices": {
                        "space_prefix": 0,
                        "determiners": 1,
                        "prepositions": 2,
                        "prefix_punctuation": 3,
                        "suffix_punctuation": 4,
                    },
                    "literal_maps": {},
                    "multi_token_first_group_indices": [0, 1, 2, 3],
                },
                "base_bpe": {
                    "pattern": "(?s:.)",
                    "mergeable_ranks": [{"token": " dog", "rank": 0}],
                    "special_tokens": {},
                },
            }
        )
    )
    rows = [
        [0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 1],
        [1, 1, 1, 1, 1],
    ]

    fast = processor.utf8_len_with_modifiers_batch([0] * len(rows), rows)
    decoded_lens = [
        len(str(processor.decode_with_modifiers([0], [row])).encode("utf-8"))
        for row in rows
    ]

    assert fast == decoded_lens
    assert fast == [4, 4, 7, 6, 4, 4, 13]


def test_compositional_python_path_rejects_case_mismatched_entry():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"friend's": [1, 2, 3]},
            {1: "friend", 2: "'", 3: "s", 11: "friend", 13: "S"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 3,
                "group_names": ["space_prefix", "base_capitalization", "suffix_punctuation"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "base_capitalization": ["no_capitalization", "add_capitalization"],
                    "suffix_punctuation": ["no_suffix", "punct_suffix_'"],
                },
                "default_modifier": [0, 0, 0],
                "entries": [
                    {
                        "token_ids": [1],
                        "base_ids": [11],
                        "modifier": [0, 0, 0],
                        "surface": "friend",
                    },
                    {
                        "token_ids": [3],
                        "base_ids": [13],
                        "modifier": [0, 1, 0],
                        "surface": "s",
                    },
                ],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("friend's")
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "friend's"


def test_compositional_python_path_keeps_all_caps_preposition_literal():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"ON switch": [1, 2, 3]},
            {1: "ON", 2: " ", 3: "switch"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 3,
                "group_names": ["space_prefix", "prepositions", "prep_capitalization"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "prepositions": ["no_preposition", "prep_on"],
                    "prep_capitalization": ["no_prep_cap", "add_prep_cap"],
                },
                "default_modifier": [0, 0, 0],
                "entries": [],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("ON switch")
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "ON switch"


def test_compositional_python_path_attaches_modifier_after_newline_boundary():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"\nFor example": [1, 2, 3, 4], "for": [5]},
            {1: "\n", 2: "For", 3: " ", 4: "example", 5: "for"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 3,
                "group_names": ["prepositions", "prep_capitalization", "base_capitalization"],
                "group_value_names": {
                    "prepositions": ["no_preposition", "prep_for"],
                    "prep_capitalization": ["no_prep_cap", "add_prep_cap"],
                    "base_capitalization": ["no_capitalization", "add_capitalization"],
                },
                "default_modifier": [0, 0, 0],
                "entries": [],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("\nFor example")
    assert token_ids == [1, 4]
    assert modifier_rows == [[0, 0, 0], [1, 1, 0]]
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "\nFor example"


def test_compositional_python_path_keeps_mixed_case_surface_literal():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"polyA": [1]},
            {1: "polyA", 11: "polya"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 2,
                "group_names": ["space_prefix", "base_capitalization"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "base_capitalization": ["no_capitalization", "add_capitalization"],
                },
                "default_modifier": [0, 0],
                "entries": [
                    {
                        "token_ids": [1],
                        "base_ids": [11],
                        "modifier": [0, 1],
                        "surface": "polyA",
                    },
                ],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("polyA")
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "polyA"


def test_compositional_python_path_does_not_carry_space_prefix_across_newline():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"and \n\nDynamic": [1, 2, 3, 4]},
            {1: "and", 2: " ", 3: "\n\n", 4: "Dynamic", 14: "dynamic"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 2,
                "group_names": ["space_prefix", "base_capitalization"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "base_capitalization": ["no_capitalization", "add_capitalization"],
                },
                "default_modifier": [0, 0],
                "entries": [
                    {
                        "token_ids": [4],
                        "base_ids": [14],
                        "modifier": [0, 1],
                        "surface": "Dynamic",
                    },
                ],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("and \n\nDynamic")
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "and \n\nDynamic"


def test_compositional_python_path_does_not_collapse_double_space_before_span():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"method.  On similar": [1, 2, 3, 4]},
            {1: "method.", 2: " ", 3: " On", 4: " similar"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 3,
                "group_names": ["space_prefix", "prepositions", "prep_capitalization"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "prepositions": ["no_preposition", "prep_on"],
                    "prep_capitalization": ["no_prep_cap", "add_prep_cap"],
                },
                "default_modifier": [0, 0, 0],
                "entries": [],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("method.  On similar")
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "method.  On similar"


def test_compositional_python_path_does_not_attach_prefix_punctuation_across_space():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"- Scientists": [1, 2, 3]},
            {1: "-", 2: " ", 3: "Scientists", 13: "scientists"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 3,
                "group_names": ["space_prefix", "base_capitalization", "prefix_punctuation"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "base_capitalization": ["no_capitalization", "add_capitalization"],
                    "prefix_punctuation": ["no_prefix", "punct_prefix_-"],
                },
                "default_modifier": [0, 0, 0],
                "entries": [
                    {
                        "token_ids": [3],
                        "base_ids": [13],
                        "modifier": [0, 1, 0],
                        "surface": "Scientists",
                    },
                ],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("- Scientists")
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "- Scientists"


def test_compositional_python_path_clears_internal_space_prefix_for_multi_token_match():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"com.github": [1]},
            {1: "com.github", 11: "com.", 12: "github"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "group_names": ["space_prefix"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                },
                "default_modifier": [0],
                "entries": [
                    {
                        "token_ids": [1],
                        "base_ids": [11, 12],
                        "modifier_rows": [[0], [1]],
                        "surface": "com.github",
                    },
                ],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("com.github")
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "com.github"


def test_compositional_python_path_keeps_suffix_punctuation_chain():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"name']": [1, 2, 3]},
            {1: "name", 2: "'", 3: "]"},
        ),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 2,
                "group_names": ["space_prefix", "suffix_punctuation"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "suffix_punctuation": ["no_suffix", "punct_suffix_'", "punct_suffix_]"],
                },
                "default_modifier": [0, 0],
                "entries": [],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("name']")
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "name']"


def test_compositional_decode_uses_stored_surface_for_multi_token_reverse_matches():
    tokenizer = CompositionalTokenizer(
        ToyTokenizer(),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 2,
                "group_names": ["space_prefix", "base_capitalization"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "base_capitalization": ["no_capitalization", "add_capitalization"],
                },
                "default_modifier": [0, 0],
                "entries": [
                    {
                        "token_ids": [40],
                        "base_ids": [31, 32],
                        "modifier_rows": [[0, 1], [0, 0]],
                        "surface": "canted",
                    }
                ],
            }
        ),
    )

    decoded = tokenizer.decode_with_modifiers([31, 32], [[0, 1], [0, 0]])
    assert decoded == "Canted"


def test_compositional_decode_preserves_whitespace_only_tokens():
    tokenizer = CompositionalTokenizer(
        ToyTokenizer(),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "default_modifier": [0],
                "entries": [],
            }
        ),
    )

    decoded = tokenizer.decode_with_modifiers([30], [[0]])
    assert decoded == "\n\n"


def test_compositional_encode_detaches_split_prefix_determiner():
    tokenizer = CompositionalTokenizer(
        ToyTokenizer(),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 4,
                "group_names": [
                    "space_prefix",
                    "base_capitalization",
                    "determiners",
                    "article_capitalization",
                ],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "base_capitalization": ["no_capitalization", "add_capitalization"],
                    "determiners": ["no_determiner", "det_the"],
                    "article_capitalization": ["no_capitalization", "add_capitalization"],
                },
                "default_modifier": [0, 0, 0, 0],
                "entries": [
                    {
                        "token_ids": [70, 71],
                        "base_ids": [50],
                        "modifier_rows": [[0, 1, 0, 0]],
                        "surface": "the",
                    }
                ],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("The cat")
    assert token_ids == [51]
    assert modifier_rows == [[0, 0, 1, 1]]


def test_compositional_encode_applies_titlecase_fallback():
    tokenizer = CompositionalTokenizer(
        ToyTokenizer(),
        CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 2,
                "group_names": ["space_prefix", "base_capitalization"],
                "group_value_names": {
                    "space_prefix": ["no_space_prefix", "with_space_prefix"],
                    "base_capitalization": ["no_capitalization", "add_capitalization"],
                },
                "default_modifier": [0, 0],
                "entries": [],
            }
        ),
    )

    token_ids, modifier_rows = tokenizer.encode_with_modifiers("Search")
    assert token_ids == [82]
    assert modifier_rows == [[0, 1]]


def test_compositional_tokenizer_uses_rust_backend_when_available(monkeypatch, tmp_path):
    from nanochat import compositional as compositional_mod

    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    class MockBackend:
        def process_text(self, text):
            assert text == "ab"
            return [12], [[2, 0]]

        def process_text_batch(self, texts):
            assert texts == ["ab", "ab"]
            return [([12], [[2, 0]]), ([12], [[2, 0]])]

    monkeypatch.setattr(compositional_mod, "build_rust_backend", lambda spec, tokenizer_dir=None: MockBackend())

    tokenizer = compositional_mod.CompositionalTokenizer(
        ToyTokenizer(),
        compositional_mod.CompositionalSpec.from_dict(
            {
                "version": 1,
                "num_modifier_groups": 2,
                "default_modifier": [0, 0],
                "entries": [
                    {
                        "token_ids": [1, 2],
                        "base_ids": [12],
                        "modifier": [2, 0],
                        "surface": "AB",
                    }
                ],
            }
        ),
        tokenizer_dir=str(tokenizer_dir),
    )

    single = tokenizer.encode_with_modifiers("ab", prepend=tokenizer.get_bos_token_id())
    batch = tokenizer.encode_with_modifiers(["ab", "ab"], prepend=tokenizer.get_bos_token_id())

    assert single == ([99, 12], [[0, 0], [2, 0]])
    assert batch == [([99, 12], [[0, 0], [2, 0]]), ([99, 12], [[0, 0], [2, 0]])]


def test_get_tokenizer_loads_compositional_metadata(tmp_path, monkeypatch):
    from nanochat import tokenizer as tokenizer_mod
    from nanochat import compositional as compositional_mod

    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tokenizer_dir / "compositional.json").write_text(
        json.dumps(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "default_modifier": [0],
                "entries": [],
            }
        ),
        encoding="utf-8",
    )

    class DummyBaseTokenizer:
        def get_vocab_size(self):
            return 32

    monkeypatch.setattr(tokenizer_mod.RustBPETokenizer, "from_directory", classmethod(lambda cls, path: DummyBaseTokenizer()))

    class DummyCommon:
        @staticmethod
        def get_base_dir():
            return str(tmp_path)

    monkeypatch.setattr("nanochat.common.get_base_dir", DummyCommon.get_base_dir)
    monkeypatch.setattr(compositional_mod, "build_rust_backend", lambda spec, tokenizer_dir=None: object())
    tok = tokenizer_mod.get_tokenizer()
    assert isinstance(tok, CompositionalTokenizer)
    assert tok.get_num_modifier_groups() == 1


def test_get_tokenizer_rejects_unfinalized_buffered_compositional_artifact(tmp_path, monkeypatch):
    from nanochat import tokenizer as tokenizer_mod

    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "compositional.json").write_text(
        json.dumps(
            {
                "version": 1,
                "num_modifier_groups": 1,
                "default_modifier": [0],
                "entries": [],
            }
        ),
        encoding="utf-8",
    )
    (tokenizer_dir / "tokenizer_buffer.json").write_text(
        json.dumps(
            {
                "vocab_size_target": 32,
                "vocab_size_train": 40,
                "finalized_at_tok_train": False,
            }
        ),
        encoding="utf-8",
    )

    class DummyBufferedTokenizer:
        def get_vocab_size(self):
            return 40

    monkeypatch.setenv("NANOCHAT_TOKENIZER_DIR", str(tokenizer_dir))
    monkeypatch.setattr(
        tokenizer_mod.RustBPETokenizer,
        "from_directory",
        classmethod(lambda cls, path: DummyBufferedTokenizer()),
    )

    with pytest.raises(RuntimeError, match="unfinalized buffered CoBPE tokenizer"):
        tokenizer_mod.get_tokenizer()


def test_compositional_tokenizer_requires_rust_backend_when_loading_from_dir(tmp_path):
    with pytest.raises(RuntimeError, match="requires the Rust backend"):
        CompositionalTokenizer(
            ToyTokenizer(),
            CompositionalSpec.from_dict(
                {
                    "version": 1,
                    "num_modifier_groups": 1,
                    "default_modifier": [0],
                    "entries": [],
                }
            ),
            tokenizer_dir=str(tmp_path),
        )


def test_dataloader_with_modifiers_yields_modifier_batches(monkeypatch):
    class MockTokenizer:
        def get_bos_token_id(self):
            return 99

        def get_num_modifier_groups(self):
            return 1

        def encode_with_modifiers(self, texts, prepend=None, append=None, num_threads=8):
            assert prepend == 99
            return [([99, 10, 11], [[0], [1], [2]]) for _ in texts]

    def fake_document_batches(split, resume_state_dict, tokenizer_batch_size):
        while True:
            yield ["doc"], (0, 0, 1)

    monkeypatch.setattr("nanochat.dataloader._document_batches", fake_document_batches)

    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        MockTokenizer(),
        B=1,
        T=2,
        split="train",
        device="cpu",
        buffer_size=1,
        with_modifiers=True,
    )
    (inputs, input_mods), (targets, target_mods), state = next(loader)
    assert inputs.tolist() == [[99, 10]]
    assert targets.tolist() == [[10, 11]]
    assert input_mods.tolist() == [[[0], [1]]]
    assert target_mods.tolist() == [[[1], [2]]]
    assert state == {"pq_idx": 0, "rg_idx": 0, "epoch": 1}


def test_dataloader_with_modifiers_requires_tokenizer_support(monkeypatch):
    def fake_document_batches(split, resume_state_dict, tokenizer_batch_size):
        while True:
            yield ["doc"], (0, 0, 1)

    monkeypatch.setattr("nanochat.dataloader._document_batches", fake_document_batches)

    with pytest.raises(ValueError, match="encode_with_modifiers"):
        loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            object(),
            B=1,
            T=2,
            split="train",
            device="cpu",
            buffer_size=1,
            with_modifiers=True,
        )
        next(loader)


def test_gpt_modifier_forward_and_heads_smoke():
    model = GPT(
        GPTConfig(
            sequence_len=8,
            vocab_size=64,
            n_layer=2,
            n_head=2,
            n_kv_head=2,
            n_embd=32,
            architecture_preset="vanilla",
            modifier_group_sizes=(2, 3),
        )
    )
    model.init_weights()

    x = torch.randint(0, model.config.vocab_size, (2, 8))
    y = torch.randint(0, model.config.vocab_size, (2, 8))
    mods = torch.zeros((2, 8, 2), dtype=torch.long)
    mods[..., 1] = 1

    loss = model(x, y, modifier_ids=mods, target_modifier_ids=mods)
    assert loss.ndim == 0
    assert torch.isfinite(loss)

    logits, hidden = model(x, modifier_ids=mods, return_hidden=True)
    assert logits.shape == (2, 8, model.config.vocab_size)
    assert hidden.shape == (2, 8, model.config.n_embd)
    modifier_logits = model.get_modifier_logits(hidden, x)
    assert [tuple(t.shape) for t in modifier_logits] == [(2, 8, 2), (2, 8, 3)]


def test_core_forward_model_adds_target_modifier_group_nlls():
    from nanochat.core_eval import forward_model

    class UniformJointModel:
        def __init__(self):
            self.modifier_token_ids = []

        def __call__(self, input_ids, modifier_ids=None, return_hidden=False):
            logits = torch.zeros(*input_ids.shape, 3)
            hidden = torch.zeros(*input_ids.shape, 4)
            return (logits, hidden) if return_hidden else logits

        def get_modifier_logits(self, hidden, token_ids):
            self.modifier_token_ids.append(token_ids.clone())
            return [
                torch.zeros(*token_ids.shape, 2),
                torch.zeros(*token_ids.shape, 4),
            ]

    model = UniformJointModel()
    input_ids = torch.tensor([[0, 1, 2]])
    modifier_ids = torch.tensor([[[0, 0], [1, 3], [0, 2]]])
    losses, _predictions, _predicted_modifiers = forward_model(model, input_ids, modifier_ids)

    expected = torch.log(torch.tensor(3.0)) + torch.log(torch.tensor(2.0)) + torch.log(torch.tensor(4.0))
    assert torch.allclose(losses[:, :-1], expected.expand_as(losses[:, :-1]))
    assert torch.isnan(losses[:, -1]).all()
    assert torch.equal(model.modifier_token_ids[-1], torch.roll(input_ids, shifts=-1, dims=1))


# Round-trip regressions: space, capitalization and punctuation context.


def _space_spec(extra_groups=None, entries=None, space_values=("no_space_prefix", "with_space_prefix")):
    groups = {"space_prefix": list(space_values)}
    groups.update(extra_groups or {})
    return CompositionalSpec.from_dict(
        {
            "version": 1,
            "num_modifier_groups": len(groups),
            "group_names": list(groups),
            "group_value_names": groups,
            "default_modifier": [0] * len(groups),
            "entries": list(entries or []),
        }
    )


def _assert_roundtrip(tokenizer, text):
    token_ids, modifier_rows = tokenizer.encode_with_modifiers(text)
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == text


def test_compositional_python_path_keeps_space_prefix_after_whitespace_token():
    # "   " + " def": the space-prefixed token after an indent keeps its own space.
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer({"    def": [1, 2]}, {1: "   ", 2: " def", 12: "def"}),
        _space_spec(entries=[{"token_ids": [2], "base_ids": [12], "modifier": [1], "surface": " def"}]),
    )
    _assert_roundtrip(tokenizer, "    def")


def test_compositional_python_path_keeps_space_prefix_at_text_start():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer({" hello": [1]}, {1: " hello", 11: "hello"}),
        _space_spec(entries=[{"token_ids": [1], "base_ids": [11], "modifier": [1], "surface": " hello"}]),
    )
    _assert_roundtrip(tokenizer, " hello")


def test_compositional_python_path_first_token_decides_detached_expression_space():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer(
            {"in the Software": [1, 2, 3]},
            {1: "in", 2: " the", 3: " Software", 13: " software"},
        ),
        _space_spec(
            extra_groups={
                "base_capitalization": ["no_capitalization", "add_capitalization"],
                "determiners": ["no_determiner", "det_the"],
                "prepositions": ["no_preposition", "prep_in"],
            },
            entries=[{"token_ids": [3], "base_ids": [13], "modifier": [1, 1, 0, 0], "surface": " Software"}],
        ),
    )
    _assert_roundtrip(tokenizer, "in the Software")


def test_compositional_python_path_pending_preposition_space_after_newline():
    # "from" + " django" at a line start: the space belongs to the detached expression, which has none.
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer({"x\nfrom django": [1, 2, 3, 4]}, {1: "x", 2: "\n", 3: "from", 4: " django"}),
        _space_spec(extra_groups={"prepositions": ["no_preposition", "prep_from"]}),
    )
    _assert_roundtrip(tokenizer, "x\nfrom django")


def test_compositional_python_path_space_prefixed_prefix_punctuation_passes_space():
    # " (" + "b": the prefix punctuation's space goes to its host word.
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer({"a (b)": [1, 2, 3, 4]}, {1: "a", 2: " (", 3: "b", 4: ")"}),
        _space_spec(
            extra_groups={
                "prefix_punctuation": ["no_prefix", "punct_prefix_("],
                "suffix_punctuation": ["no_suffix", "punct_suffix_)"],
            }
        ),
    )
    _assert_roundtrip(tokenizer, "a (b)")


class SpacedByteFragmentTokenizer(ByteFragmentTokenizer):
    """Byte tokens plus one byte-level token with its own space, " \\xc2" (id 300)."""

    def __init__(self):
        super().__init__()
        self._rank_to_bytes[300] = b" \xc2"
        self.enc._mergeable_ranks[b" \xc2"] = 300

    def encode(self, text, prepend=None, append=None, num_threads=8):
        ids = super().encode(text, prepend=prepend, append=append, num_threads=num_threads)
        out = []
        for token_id in ids:
            if out and out[-1] == 32 and token_id == 0xC2:
                out[-1] = 300
            else:
                out.append(token_id)
        return out


def test_compositional_python_path_byte_component_keeps_own_space_with_suffix():
    tokenizer = CompositionalTokenizer(
        SpacedByteFragmentTokenizer(),
        _space_spec(extra_groups={"suffix_punctuation": ["no_suffix", "punct_suffix_)"]}),
    )
    token_ids, modifier_rows = tokenizer.encode_with_modifiers("a ¢)")
    assert token_ids[1:3] == [300, 0xA2]
    assert tokenizer.decode_with_modifiers(token_ids, modifier_rows) == "a ¢)"


def test_compositional_capital_without_one_to_one_case_is_literal():
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer({}, {}),
        _space_spec(extra_groups={"base_capitalization": ["no_capitalization", "add_capitalization"]}),
    )
    assert not tokenizer._is_base_cap_representable_surface("İstanbul")  # 'İ'.lower() == 'i̇'
    assert tokenizer._is_base_cap_representable_surface("Istanbul")


def _cap_punct_spec(entries):
    return _space_spec(
        extra_groups={
            "base_capitalization": ["no_capitalization", "add_capitalization"],
            "prefix_punctuation": ["no_prefix_punct", "punct_prefix_.", "punct_prefix_-"],
        },
        entries=entries,
    )


def test_compositional_decode_keeps_capital_on_a_later_base():
    # ".getP" = "get" + ".", "p" + capital: the merged row would capitalise "get".
    entry = {"token_ids": [1], "base_ids": [11, 12], "modifier_rows": [[0, 0, 1], [0, 1, 0]], "surface": ".getP"}
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer({".getP": [1]}, {1: ".getP", 11: "get", 12: "p"}), _cap_punct_spec([entry])
    )
    assert tokenizer.decode_with_modifiers([11, 12], [[0, 0, 1], [0, 1, 0]]) == ".getP"
    _assert_roundtrip(tokenizer, ".getP")


def test_compositional_python_path_all_caps_word_with_space_is_its_base():
    entry = {"token_ids": [1], "base_ids": [11], "modifier": [1, 0, 0], "surface": " NASA"}
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer({"x NASA": [2, 1]}, {1: " NASA", 2: "x", 11: "NASA"}), _cap_punct_spec([entry])
    )
    token_ids, modifier_rows = tokenizer.encode_with_modifiers("x NASA")
    assert token_ids == [2, 11] and modifier_rows[1] == [1, 0, 0]
    _assert_roundtrip(tokenizer, "x NASA")


def test_compositional_python_path_emits_variant_tokens_as_their_base():
    # "-J" = "-j" + capital, and "-j" = "j" + prefix "-": the output carries the base "j".
    entries = [
        {"token_ids": [1], "base_ids": [2], "modifier": [0, 1, 0], "surface": "-J"},
        {"token_ids": [2], "base_ids": [12], "modifier": [0, 0, 2], "surface": "-j"},
    ]
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer({"-J": [1]}, {1: "-J", 2: "-j", 12: "j"}), _cap_punct_spec(entries)
    )
    token_ids, modifier_rows = tokenizer.encode_with_modifiers("-J")
    assert token_ids == [12] and modifier_rows == [[0, 1, 2]]
    _assert_roundtrip(tokenizer, "-J")


def test_compositional_python_path_word_boundary_follows_boundary_characters():
    # "well" + "-kn" + "own": "-kn" starts a new word, so the two-token entry for "-known" applies.
    entry = {"token_ids": [2, 3], "base_ids": [13], "modifier": [0, 0, 2], "surface": "-known"}
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer({"well-known": [1, 2, 3]}, {1: "well", 2: "-kn", 3: "own", 13: "known"}),
        _cap_punct_spec([entry]),
    )
    token_ids, modifier_rows = tokenizer.encode_with_modifiers("well-known")
    assert token_ids == [1, 13] and modifier_rows[1] == [0, 0, 2]
    _assert_roundtrip(tokenizer, "well-known")


def test_compositional_python_path_function_word_on_its_own_is_the_plain_word():
    # " to" is a preposition marker (its own base, read as a group for the next word); with no word after it, it is
    # emitted as the plain word "to" with a space.
    entry = {"token_ids": [2], "base_ids": [2], "modifier": [0, 1], "surface": " to"}
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer({"go to.": [1, 2, 3], "to": [12]}, {1: "go", 2: " to", 3: ".", 12: "to"}),
        _space_spec(extra_groups={"prepositions": ["no_preposition", "prep_to"]}, entries=[entry]),
    )
    token_ids, modifier_rows = tokenizer.encode_with_modifiers("go to.")
    assert token_ids == [1, 12, 3] and modifier_rows[1] == [1, 0]
    _assert_roundtrip(tokenizer, "go to.")


def test_compositional_python_path_space_prefix_means_the_same_for_space_led_bases():
    # "saw" alone is two tokens, so its base is " saw": "saw" is the base with no space modifier, " saw" the base
    # with a space, as for a base without a space.
    entry = {"token_ids": [5, 6], "base_ids": [2], "modifier": [2], "surface": "saw"}
    tokenizer = CompositionalTokenizer(
        SurfaceTokenizer({"saw": [5, 6], " saw": [2]}, {2: " saw", 5: "s", 6: "aw"}),
        _space_spec(entries=[entry], space_values=("no_space_prefix", "with_space_prefix", "remove_space_prefix")),
    )
    assert tokenizer.encode_with_modifiers("saw") == ([2], [[0]])
    assert tokenizer.encode_with_modifiers(" saw") == ([2], [[1]])
    _assert_roundtrip(tokenizer, "saw")
    _assert_roundtrip(tokenizer, " saw")
