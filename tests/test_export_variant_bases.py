import pytest

from nanochat.compositional import CompositionalSpec

pytest.importorskip("rustbpe")  # the exporter imports the tokenizer module
from scripts.export_compositional_metadata import _resolve_variant_bases  # noqa: E402

GROUPS = {
    "space_prefix": ["no_space_prefix", "with_space_prefix"],
    "base_capitalization": ["no_capitalization", "add_capitalization", "remove_capitalization"],
    "prefix_punctuation": ["no_prefix_punct", "punct_prefix_("],
}
TEXT = {1: "(icons", 2: "(Icons", 3: "Icons", 4: "icons", 5: "(x"}


def _decode_with(entries):
    spec = CompositionalSpec.from_dict(
        {
            "group_names": list(GROUPS),
            "group_value_names": GROUPS,
            "num_modifier_groups": len(GROUPS),
            "modifier_group_sizes": [len(v) for v in GROUPS.values()],
            "default_modifier": [0, 0, 0],
            "entries": entries,
        }
    )
    return lambda ids, rows: spec.reconstruct_surface(list(ids), [list(r) for r in rows], lambda t: "".join(TEXT[i] for i in t))


def test_resolve_variant_bases_follows_chains_and_resolves_conflicts():
    # "(icons" = "(Icons" + remove-capital; "(Icons" = "Icons" + "("; "Icons" = "icons" + capital.
    entries = [
        {"token_ids": [1], "base_ids": [2], "modifier_rows": [[0, 2, 0]], "surface": "(icons"},
        {"token_ids": [2], "base_ids": [3], "modifier_rows": [[0, 0, 1]], "surface": "(Icons"},
        {"token_ids": [3], "base_ids": [4], "modifier_rows": [[0, 1, 0]], "surface": "Icons"},
    ]
    stats = _resolve_variant_bases(
        entries, default_modifier=[0, 0, 0], group_sizes=[2, 3, 2], decode=_decode_with([dict(e) for e in entries])
    )
    assert stats["resolved"] == 2 and stats["unresolved"] == 0
    assert entries[0]["base_ids"] == [4] and entries[0]["modifier_rows"] == [[0, 0, 1]]
    assert entries[1]["base_ids"] == [4] and entries[1]["modifier_rows"] == [[0, 1, 1]]


def test_resolve_variant_bases_keeps_entries_without_variant_bases():
    entries = [{"token_ids": [5], "base_ids": [5], "modifier_rows": [[0, 0, 0]], "surface": "(x"}]
    stats = _resolve_variant_bases(entries, default_modifier=[0, 0, 0], group_sizes=[2, 3, 2], decode=_decode_with(entries))
    assert stats["entries_with_variant_base"] == 0 and entries[0]["base_ids"] == [5]
