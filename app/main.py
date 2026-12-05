"""Terminal chat for the ShopMate Customer Support Assistant.

Run with:  uv run python -m app.main
"""

from app import config
from app.rag_chain import (
    ChatMessage,
    RagError,
    answer_question,
    format_answer_with_sources,
    trim_history,
)

WELCOME = (
    "ShopMate Support Assistant\n"
    "Type your question. Commands: 'clear' = reset chat memory, 'exit' = quit."
)


def run_chat() -> None:
    """Start an interactive chat loop with short conversation memory."""
    history: list[ChatMessage] = []
    print(WELCOME)
    print(f"(Model: {config.GROQ_MODEL})")

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if question.lower() == "clear":
            history.clear()
            print("Chat memory cleared.")
            continue

        try:
            result = answer_question(question, history)
        except (RuntimeError, RagError, ValueError) as error:
            print(f"\nAssistant: Sorry, something went wrong. ({error})")
            continue

        print(f"\nAssistant: {format_answer_with_sources(result)}")

        if result.searched_question and result.searched_question != question:
            print(f"\n   (searched for: {result.searched_question})")

        history.append(ChatMessage(role="user", content=question))
        history.append(ChatMessage(role="assistant", content=result.answer))
        history = trim_history(history)


if __name__ == "__main__":
    run_chat()