"""An offline chatbot in Python with Ollama.

ollama pull qwen3:4b-instruct
pip install ollama
python chatbot.py
"""
import ollama

MODEL = "qwen3:4b-instruct"
PERSONALITY = "You are Pixel, a friendly helper. Answer in one or two short sentences. No emojis."
MAX_MESSAGES = 21   # how much of the chat the bot can see (odd, so it starts with you)


def trim(history):
    """Keep the personality and the newest messages, so the chat never gets too long."""
    return history[:1] + history[1:][-MAX_MESSAGES:]


def reply(history):
    """Send the whole chat to the model and print the answer as it is written."""
    text = ""
    for part in ollama.chat(model=MODEL, messages=trim(history), stream=True,
                            options={"num_ctx": 8192}):
        print(part.message.content, end="", flush=True)
        text += part.message.content
    print()
    return text


def new_chat():
    return [{"role": "system", "content": PERSONALITY}]


def main():
    history = new_chat()
    print("Chat with Pixel. Type /new to start again or /quit to leave.")
    while True:
        message = input("\nYou: ").strip()
        if message == "/quit":
            break
        if message == "/new":
            history = new_chat()
            print("New chat. I've forgotten everything.")
        elif message:
            history.append({"role": "user", "content": message})
            print("Pixel: ", end="")
            history.append({"role": "assistant", "content": reply(history)})


if __name__ == "__main__":
    main()
