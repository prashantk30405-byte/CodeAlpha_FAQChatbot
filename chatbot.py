"""FAQ chatbot engine for the CodeAlpha Chatbot for FAQs task.

How it works
------------
1. FAQs (question + keywords + answer) are loaded from ``faqs.json``.
2. Text is preprocessed: lowercased, punctuation removed, tokenised,
   stop words dropped, and simple suffix stemming applied.
3. Every FAQ question is converted to a TF-IDF vector with
   scikit-learn's ``TfidfVectorizer``.
4. A user question is vectorised the same way and compared with every
   FAQ using cosine similarity.
5. The best-matching FAQ's answer is returned, unless the similarity
   is below a threshold — then the bot admits it does not know instead
   of guessing.

If scikit-learn is not installed, a small pure-Python TF-IDF +
cosine-similarity implementation is used as a fallback, so the demo
still runs anywhere.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am", "be", "been",
    "what", "which", "who", "whom", "when", "where", "why", "how",
    "do", "does", "did", "can", "could", "should", "would", "will",
    "i", "you", "he", "she", "it", "we", "they", "me", "my", "your",
    "of", "in", "on", "at", "to", "for", "with", "and", "or", "but",
    "if", "then", "than", "so", "as", "by", "from", "about", "into",
    "please", "tell", "explain", "give", "me",
}


def _stem(word: str) -> str:
    """Very small suffix stemmer (enough for FAQ matching)."""
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def preprocess(text: str) -> list[str]:
    """Tokenise and clean text into meaningful stemmed tokens."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(t) for t in tokens if t not in STOP_WORDS]


@dataclass
class ChatResponse:
    answer: str
    matched_question: str | None
    confidence: float  # cosine similarity, 0.0 - 1.0


class FAQChatbot:
    """Answers questions by matching them against a fixed FAQ list."""

    FALLBACK_ANSWER = (
        "Sorry, I don't have a confident answer for that yet. "
        "Try asking about AI, machine learning, NLP, computer vision, "
        "or how this chatbot works."
    )

    def __init__(self, faqs: list[dict], threshold: float = 0.15):
        if not faqs:
            raise ValueError("At least one FAQ is required.")
        self.faqs = faqs
        self.threshold = threshold
        # Index the question plus its keywords so paraphrases still match.
        self._documents = [
            " ".join(preprocess(f"{faq['question']} {faq.get('keywords', '')}"))
            for faq in faqs
        ]
        self._vectorizer = None
        self._faq_vectors = None
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._vectorizer = TfidfVectorizer()
            self._faq_vectors = self._vectorizer.fit_transform(self._documents)
        except ImportError:
            self._build_fallback_index()

    # -- pure-Python TF-IDF fallback (used only without scikit-learn) --
    def _build_fallback_index(self) -> None:
        doc_tokens = [doc.split() for doc in self._documents]
        total = len(doc_tokens)
        doc_freq = Counter()
        for tokens in doc_tokens:
            doc_freq.update(set(tokens))
        self._idf = {
            term: math.log((1 + total) / (1 + count)) + 1
            for term, count in doc_freq.items()
        }
        self._fallback_vectors = [self._tfidf_vector(t) for t in doc_tokens]

    def _tfidf_vector(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        vector = {
            term: (1 + math.log(count)) * self._idf.get(term, 0.0)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {term: value / norm for term, value in vector.items()}

    def _similarities(self, cleaned_query: str) -> list[float]:
        if self._vectorizer is not None:
            from sklearn.metrics.pairwise import cosine_similarity

            query_vector = self._vectorizer.transform([cleaned_query])
            return cosine_similarity(query_vector, self._faq_vectors)[0].tolist()
        query = self._tfidf_vector(cleaned_query.split())
        return [
            sum(weight * doc.get(term, 0.0) for term, weight in query.items())
            for doc in self._fallback_vectors
        ]

    def answer(self, user_question: str) -> ChatResponse:
        cleaned = " ".join(preprocess(user_question))
        if not cleaned:
            return ChatResponse(self.FALLBACK_ANSWER, None, 0.0)
        scores = self._similarities(cleaned)
        best_index = max(range(len(scores)), key=lambda i: scores[i])
        best_score = float(scores[best_index])
        if best_score < self.threshold:
            return ChatResponse(self.FALLBACK_ANSWER, None, best_score)
        faq = self.faqs[best_index]
        return ChatResponse(faq["answer"], faq["question"], best_score)


def load_chatbot(path: str | Path | None = None) -> FAQChatbot:
    faq_path = Path(path) if path else Path(__file__).with_name("faqs.json")
    with faq_path.open(encoding="utf-8") as handle:
        return FAQChatbot(json.load(handle))


if __name__ == "__main__":  # Quick manual check: python chatbot.py
    bot = load_chatbot()
    for question in [
        "What is machine learning?",
        "how does this bot match questions?",
        "How do I submit my project?",
        "What is the capital of France?",
    ]:
        reply = bot.answer(question)
        print(f"Q: {question}\nA: {reply.answer}  (confidence {reply.confidence:.2f})\n")
