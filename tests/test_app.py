from pathlib import Path

import openai
import pytest
from streamlit.testing.v1 import AppTest

import rag
from conftest import HANDBOOK, FakeOpenAI

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    FakeOpenAI.reset()
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    monkeypatch.chdir(tmp_path)  # the app's chroma_db folder goes here
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_without_a_key_the_faq_is_still_available():
    at = AppTest.from_file(APP, default_timeout=60).run()

    assert not at.exception
    assert "OpenAI API key required" in at.error[0].value
    assert len(at.expander) == 4


def test_a_key_from_the_environment_is_not_sent_to_the_page(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")

    at = AppTest.from_file(APP, default_timeout=60).run()

    assert not at.exception
    assert all(t.value != "sk-secret" for t in at.text_input)
    assert "from the app settings" in at.sidebar.caption[0].value


def test_ask_uses_top_k_and_feedback_is_recorded(monkeypatch, tmp_path, chroma):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    built = rag.build_index(chroma, FakeOpenAI(), HANDBOOK)
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["collection_name"] = built["collection_name"]
    at.run()

    at.sidebar.slider[0].set_value(1)
    at.text_input(key="user_question").input("How does housing clearance work?")
    button(at, "Send").click().run()

    assert not at.exception
    assert at.session_state["last_answer"] == FakeOpenAI.reply
    assert len(at.session_state["last_docs"]) == 1  # the top-k slider was ignored before
    assert any("Confidence score" in i.value for i in at.info)

    button(at, "✔ Correct").click().run()  # used to do nothing: it lived inside the Send handler

    assert at.session_state["feedback"][0]["feedback"] == "correct"
    assert any("Feedback recorded" in s.value for s in at.success)


def test_quick_contacts_add_to_the_chat_history(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    at = AppTest.from_file(APP, default_timeout=60).run()

    button(at, "Registrar (Academics)").click().run()

    assert not at.exception
    assert at.session_state["chat_history"][0][0] == "Contact for the Registrar?"


@pytest.mark.parametrize("outside", ["relative", "absolute"])
def test_persist_directory_outside_the_app_folder_is_refused(monkeypatch, tmp_path, outside):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    target = tmp_path.parent / f"elsewhere_{outside}"
    folder = f"../{target.name}" if outside == "relative" else str(target)
    at = AppTest.from_file(APP, default_timeout=60).run()

    field = next(t for t in at.sidebar.text_input if t.label == "Chroma persist directory")
    field.input(folder).run()

    assert not at.exception
    assert any("inside the folder" in e.value for e in at.error)
    assert not target.exists()  # Chroma used to create it anywhere on the server
