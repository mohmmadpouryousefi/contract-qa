from itertools import pairwise

from contract_qa.chunks import MAX_CHARS, MIN_CHARS, chunk_text


def check(raw):
    chunks = chunk_text(raw)
    for c in chunks:
        assert c.text == " ".join(raw[c.start:c.end].split())  # offsets round-trip
        assert 0 < c.end - c.start <= MAX_CHARS
    assert [c.ord for c in chunks] == list(range(len(chunks)))
    assert all(a.end <= b.start for a, b in pairwise(chunks))
    assert "".join(raw.split()) == "".join(c.text.replace(" ", "") for c in chunks)  # no text lost
    return chunks


def test_paragraphs_and_headings():
    body = "The Supplier shall deliver the Products within thirty days of each order. " * 4
    raw = f"1. DELIVERY\n\n{body}\n\n   \n2. PAYMENT\n\n{body}\n"
    chunks = check(raw)
    assert len(chunks) == 2
    assert chunks[0].text.startswith("1. DELIVERY The Supplier")  # the heading joins its paragraph
    assert chunks[1].text.startswith("2. PAYMENT")


def test_long_paragraph_is_cut_at_sentence_ends():
    sentence = "Each party shall keep the other party's Confidential Information secret for five years. "
    chunks = check(sentence * 60)  # one paragraph, about 5,300 characters
    assert len(chunks) > 1
    assert all(c.text.endswith("years.") for c in chunks)


def test_text_without_blank_lines_uses_line_breaks():
    raw = "\n".join(f"Section {i}. The licensee may use the software at one site only." for i in range(100))
    chunks = check(raw)
    assert len(chunks) > 1
    assert all(c.end == len(raw) or raw[c.end].isspace() for c in chunks)  # never cut inside a word
    assert all(c.text.endswith(".") for c in chunks)


def test_one_very_long_sentence_is_cut_at_spaces():
    chunks = check("word " * 1000)
    assert len(chunks) > 1 and all(not c.text.startswith("ord") for c in chunks)


def test_short_pieces_merge_but_never_past_the_maximum():
    raw = "\n\n".join(["Short line."] * 300)
    chunks = check(raw)
    assert all(c.end - c.start >= MIN_CHARS for c in chunks)  # raw span length, as the rule measures


def test_empty_text():
    assert chunk_text("  \n\n \n") == []
