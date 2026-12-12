import os
import re
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

os.environ["ANONYMIZED_TELEMETRY"] = "False"

import chromadb  # noqa: E402
from chromadb.config import Settings  # noqa: E402


def make_pdf(page_texts):
    """A minimal PDF with one line of text per page."""
    objects = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    kids = []
    for i, text in enumerate(page_texts):
        page_id, content_id = 4 + 2 * i, 5 + 2 * i
        kids.append(f"{page_id} 0 R")
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 10 Tf 20 700 Td ({escaped}) Tj ET".encode()
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode()
        objects[content_id] = b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream)
    objects[2] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()

    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for num in sorted(objects):
        offsets[num] = len(out)
        out += b"%d 0 obj\n%s\nendobj\n" % (num, objects[num])
    xref = len(out)
    size = max(objects) + 1
    out += b"xref\n0 %d\n0000000000 65535 f \n" % size
    for num in range(1, size):
        out += b"%010d 00000 n \n" % offsets[num]
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (size, xref)
    return bytes(out)


HANDBOOK = make_pdf([
    "Welcome to the university. This handbook describes student life on campus.",
    "Housing clearance: return your room keys and sign the house clearance form before you leave.",
    "Graduation requires academic, financial and character clearance from the Registrar.",
])


def embed(text):
    """Bag-of-words vector: texts that share words point the same way."""
    vec = np.zeros(128)
    for word in re.findall(r"[a-z]+", text.lower()):
        vec[zlib.crc32(word.encode()) % 128] += 1
    norm = np.linalg.norm(vec)
    return (vec / norm if norm else np.full(128, 128 ** -0.5)).tolist()


class FakeOpenAI:
    """Stands in for openai.OpenAI. Records every request at class level."""

    embed_calls = []
    chat_calls = []
    reply = "Return your keys and sign the clearance form [page 2]."

    def __init__(self, api_key=None):
        self.embeddings = SimpleNamespace(create=self._embed)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))

    @classmethod
    def reset(cls):
        cls.embed_calls, cls.chat_calls = [], []

    def _embed(self, input, model):
        FakeOpenAI.embed_calls.append((list(input), model))
        return SimpleNamespace(data=[SimpleNamespace(embedding=embed(t)) for t in input])

    def _chat(self, **kwargs):
        FakeOpenAI.chat_calls.append(kwargs)
        message = SimpleNamespace(content=FakeOpenAI.reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def fake_openai():
    FakeOpenAI.reset()
    return FakeOpenAI()


@pytest.fixture
def chroma(tmp_path):
    return chromadb.PersistentClient(path=str(tmp_path / "chroma_db"), settings=Settings(anonymized_telemetry=False))
