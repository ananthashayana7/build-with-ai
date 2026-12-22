"""Check the memory without a model: python test_chatbot.py"""
from chatbot import MAX_MESSAGES, new_chat, trim

history = new_chat() + [{"role": "user", "content": str(i)} for i in range(50)]
short = trim(history)
assert len(short) == MAX_MESSAGES + 1
assert short[0]["role"] == "system"          # the personality is never dropped
assert short[-1]["content"] == "49"          # the newest message is kept
assert short[1]["content"] == str(50 - MAX_MESSAGES)
assert trim(new_chat()) == new_chat()
assert len(history) == 51                    # the full chat isn't changed
print("All memory checks passed.")
