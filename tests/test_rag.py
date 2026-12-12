import re

import rag
from conftest import HANDBOOK, FakeOpenAI, make_pdf


def test_chunks_overlap_and_cover_the_text():
    text = "".join(chr(ord("a") + i % 26) for i in range(2500))

    chunks = rag.chunk_text(text, chunk_size=1000, overlap=200)

    assert [len(c) for c in chunks] == [1000, 1000, 900]
    assert chunks[0][-200:] == chunks[1][:200]
    assert chunks[-1].endswith(text[-100:])


def test_chunking_ends_when_overlap_is_not_smaller_than_the_chunk():
    # The sidebar allows overlap 1000 with chunk size 200: this used to loop forever
    chunks = rag.chunk_text("word " * 300, chunk_size=200, overlap=1000)

    assert len(chunks) < 2000
    assert chunks[-1].endswith("word")


def test_no_duplicate_tail_chunk():
    assert rag.chunk_text("x" * 1000, chunk_size=1000, overlap=200) == ["x" * 1000]


def test_pdf_pages_are_read_in_order():
    pages = rag.pdf_to_pages(HANDBOOK)

    assert len(pages) == 3
    assert "Housing clearance" in pages[1]


def test_pages_to_chunks_records_page_numbers():
    texts, metadatas = rag.pages_to_chunks(["first page", "", "third page"])

    assert texts == ["first page", "third page"]
    assert [m["page"] for m in metadatas] == [1, 3]


def test_collection_names_are_valid_for_chroma():
    name = rag.collection_name_for(HANDBOOK, "text-embedding-3-large", 4000, 1000)

    assert re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{1,61}[a-zA-Z0-9]", name)
    assert name == rag.collection_name_for(HANDBOOK, "text-embedding-3-large", 4000, 1000)
    assert name != rag.collection_name_for(HANDBOOK, "text-embedding-3-large", 1000, 1000)


def test_build_and_retrieve(chroma, fake_openai):
    result = rag.build_index(chroma, fake_openai, HANDBOOK)

    assert result["pages_count"] == 3 and result["chunks"] == 3 and not result["reused"]
    docs = rag.retrieve_docs(chroma, fake_openai, result["collection_name"],
                             "How does housing clearance work? keys", n_results=2,
                             embed_model=rag.DEFAULT_EMBED_MODEL)
    assert docs[0]["metadata"]["page"] == 2
    assert 0.3 < rag.confidence(docs) <= 1.0


def test_an_existing_index_is_reused_without_new_embeddings(chroma, fake_openai):
    first = rag.build_index(chroma, fake_openai, HANDBOOK)
    calls = len(FakeOpenAI.embed_calls)

    again = rag.build_index(chroma, fake_openai, HANDBOOK)

    assert again["reused"] and again["collection_name"] == first["collection_name"]
    assert len(FakeOpenAI.embed_calls) == calls


def test_pdf_without_text_reports_an_error(chroma, fake_openai):
    result = rag.build_index(chroma, fake_openai, make_pdf(["", ""]))

    assert "No text extracted" in result["error"]
    assert FakeOpenAI.embed_calls == []


def test_answer_sends_context_history_and_limits(fake_openai):
    docs = [{"document": "Return the keys.", "metadata": {"page": 2}, "distance": 0.1}]
    history = [(f"q{i}", f"a{i}") for i in range(10)]

    answer = rag.answer_with_context(fake_openai, "gpt-4o-mini", "Housing?", docs, history, exam_mode=True)

    assert answer == FakeOpenAI.reply
    call = FakeOpenAI.chat_calls[0]
    assert call["max_completion_tokens"] == 512
    messages = call["messages"]
    assert messages[0]["role"] == "system" and "3–5 bullet points" in messages[0]["content"]
    assert [m["content"] for m in messages[1:3]] == ["q4", "a4"]  # last 6 exchanges only
    assert messages[-1]["content"].startswith("CONTEXT:\n[page 2] Return the keys.")
