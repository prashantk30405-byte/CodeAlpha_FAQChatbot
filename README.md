# 🤖 Chatbot for FAQs

**CodeAlpha Artificial Intelligence Internship — Task 2**

An NLP chatbot that answers frequently asked questions about Artificial
Intelligence, Machine Learning, NLP, Computer Vision, and the CodeAlpha
internship itself. It understands paraphrased questions, not just exact
wording — try *"how does this bot match my question?"* instead of
*"How does this chatbot work?"*.

## Features

- 20 curated FAQs stored in `faqs.json` (easy to extend — just add entries)
- Text preprocessing: lowercasing, tokenisation, punctuation and
  stop-word removal, and simple stemming
- TF-IDF vectorisation with scikit-learn
- Cosine-similarity matching to find the most relevant FAQ
- Confidence score shown with every answer
- Honest fallback ("I don't have a confident answer…") when no FAQ
  matches well enough, instead of guessing
- Streamlit chat UI with suggested questions, plus a terminal version
- Pure-Python TF-IDF fallback if scikit-learn is not installed

## How it works

```text
faqs.json ──► preprocess ──► TF-IDF vectors (one per FAQ)
                                      │
User question ──► preprocess ──► TF-IDF vector
                                      │
                          cosine similarity vs every FAQ
                                      │
                    best match above threshold? ──► its answer
                    otherwise ──► fallback message
```

Each FAQ is indexed by its question **plus keywords**, which is what makes
paraphrases match. For example, the submission FAQ carries the keywords
`submit submission github linkedin video form`, so *"Where do I upload my
code?"* still finds it.

## Tech stack

- Python 3.10+
- scikit-learn — `TfidfVectorizer` and `cosine_similarity`
- Streamlit — chat interface

## Run locally

```bash
git clone https://github.com/prashantk30405-byte/CodeAlpha_FAQChatbot.git
cd CodeAlpha_FAQChatbot
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py   # web chat UI
python cli.py          # or the terminal version
python chatbot.py      # or a quick built-in demo
```

## Run tests

```bash
pip install pytest
pytest -q
```

## Add your own FAQs

Append an object to `faqs.json` — no code changes needed:

```json
{
  "question": "What is prompt engineering?",
  "keywords": "prompt engineering llm instructions",
  "answer": "Prompt engineering is the practice of writing clear instructions..."
}
```

## Project structure

```text
CodeAlpha_FAQChatbot/
├── app.py            # Streamlit chat UI
├── cli.py            # Terminal chatbot
├── chatbot.py        # Preprocessing + TF-IDF + cosine matching engine
├── faqs.json         # FAQ dataset (question, keywords, answer)
├── test_chatbot.py   # Unit tests
├── requirements.txt
└── README.md
```

## Future improvements

- Sentence embeddings (e.g. Sentence-BERT) for deeper semantic matching
- Multi-turn conversation context
- Admin page to add FAQs from the UI
- Voice input and spoken replies

---

Built as part of the CodeAlpha Artificial Intelligence Internship.
