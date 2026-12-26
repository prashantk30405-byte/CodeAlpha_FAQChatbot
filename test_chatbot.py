"""Tests for preprocessing and FAQ matching."""

from chatbot import FAQChatbot, load_chatbot, preprocess


def test_preprocess_removes_stop_words_and_punctuation():
    assert preprocess("What is Machine Learning?!") == ["machine", "learn"]


def test_exact_question_matches():
    bot = load_chatbot()
    reply = bot.answer("What is artificial intelligence?")
    assert reply.matched_question == "What is artificial intelligence?"
    assert reply.confidence > 0.5


def test_paraphrased_question_matches():
    bot = load_chatbot()
    reply = bot.answer("how does this bot match my question to an answer?")
    assert reply.matched_question == "How does this chatbot work?"


def test_submission_question_matches():
    bot = load_chatbot()
    reply = bot.answer("Where do I upload my code and submit the project?")
    assert reply.matched_question == "How do I submit my CodeAlpha project?"


def test_unknown_question_gets_fallback():
    bot = load_chatbot()
    reply = bot.answer("What is the capital of France?")
    assert reply.matched_question is None
    assert "don't have a confident answer" in reply.answer


def test_empty_question_gets_fallback():
    bot = FAQChatbot([{"question": "Hi", "answer": "Hello"}])
    assert bot.answer("?!?").matched_question is None
