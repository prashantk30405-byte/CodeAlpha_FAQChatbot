"""Terminal version of the FAQ chatbot. Run with: python cli.py"""

from chatbot import load_chatbot


def main() -> None:
    bot = load_chatbot()
    print("🤖 FAQ Chatbot — ask about AI. Type 'quit' to exit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return
        if question.lower() in {"quit", "exit", "bye"}:
            print("Bot: Goodbye! 👋")
            return
        if not question:
            continue
        reply = bot.answer(question)
        print(f"Bot: {reply.answer}  (confidence {reply.confidence:.0%})\n")


if __name__ == "__main__":
    main()
