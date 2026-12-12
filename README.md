# 🔐 AIU Handbook RAG Chatbot

A Streamlit chatbot that answers questions about the **AIU Student Handbook (July 2022)** and cites the pages it used.

How it works:

1. Upload the handbook PDF. Text is read with pypdf. Scanned PDFs fall back to OCR when it is installed.
2. **Build index** splits the text into overlapping chunks and embeds them with OpenAI (`text-embedding-3-small`). The chunks are stored in a local [Chroma](https://www.trychroma.com/) database (`chroma_db/`). The sidebar can name another folder, but only one inside the folder the app runs in.
3. Each question is embedded, the closest chunks are retrieved, and `gpt-4o-mini` answers from them in a short exam style, citing `[page X]`.

The app also has:
- preset handbook questions
- quick contact answers
- a confidence score: the cosine similarity of the best match
- the retrieved sources
- correct/incorrect feedback buttons
- a small FAQ that works without a key or an index

The same PDF with the same settings reuses the index already on disk, so it is not paid for twice.

## Run it

```
$ pip install -r requirements.txt
$ streamlit run streamlit_app.py
```

The app needs an [OpenAI API key](https://platform.openai.com/account/api-keys). Put it in `.streamlit/secrets.toml` (copy [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example)), in the **Secrets** settings on Streamlit Community Cloud, or in the `OPENAI_API_KEY` environment variable. Without one, the app asks for it in the sidebar.

For scanned PDFs, also install `pdf2image` and `pytesseract`, plus the Tesseract and Poppler programs.

## Files

| File | Contents |
| --- | --- |
| `streamlit_app.py` | The Streamlit interface |
| `rag.py` | PDF reading, chunking, embeddings, Chroma index, retrieval and answering |
| `tests/` | Tests with a fake OpenAI client (no key or API calls needed) |

The first version of this app is the Colab notebook `chat_botv5.ipynb` on the `py-code` branch.

## Tests

```
$ pip install pytest
$ pytest
```
