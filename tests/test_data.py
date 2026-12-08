from structured_extraction.data import TAG_NAMES, detokenize, sample_indices, spans, to_example


def tag(name: str) -> int:
    return TAG_NAMES.index(name)


def test_detokenize_punctuation_quotes_and_html_entities():
    assert detokenize(["He", "said", "``", "hi", "''", "(", "loudly", ")", "."]) == 'He said "hi" (loudly).'
    assert detokenize(["Bakewell", "&", "amp", ";", "Brown", "'s", "work"]) == "Bakewell & Brown's work"
    assert detokenize(["Bakewell", "&", "amp"]) == "Bakewell &"  # span cut before the ";" in the labels


def test_spans_join_consecutive_tokens_with_the_same_tag():
    tokens = ["Marie", "Curie", "visited", "Paris", "and", "New", "York", "."]
    tags = [tag("person"), tag("person"), 0, tag("location"), 0, tag("location"), tag("location"), 0]
    assert spans(tokens, tags) == [("person", "Marie Curie"), ("location", "Paris"), ("location", "New York")]


def test_adjacent_spans_of_different_types_are_split_and_last_token_closes():
    tokens = ["Apple", "iPhone"]
    assert spans(tokens, [tag("organization"), tag("product")]) == [("organization", "Apple"), ("product", "iPhone")]


def test_to_example_groups_entities_by_type_and_keeps_them_verbatim():
    row = {
        "id": "7",
        "tokens": ["The", "``", "Los", "Angeles", "Times", "''", "praised", "El", "Cortez", "Hotel", "."],
        "ner_tags": [0, 0, *[tag("organization")] * 3, 0, 0, *[tag("building")] * 3, 0],
    }
    ex = to_example(row)
    assert ex.text == 'The "Los Angeles Times" praised El Cortez Hotel.'
    assert ex.entities.organization == ["Los Angeles Times"] and ex.entities.building == ["El Cortez Hotel"]
    assert all(s in ex.text for v in ex.entities.by_type().values() for s in v)


def test_sample_indices_is_seeded_sorted_and_bounded():
    a, b = sample_indices(100, 10, seed=1), sample_indices(100, 10, seed=1)
    assert a == b and a == sorted(a) and len(set(a)) == 10
    assert sample_indices(100, 10, seed=2) != a
    assert sample_indices(5, None, seed=0) == [0, 1, 2, 3, 4]
