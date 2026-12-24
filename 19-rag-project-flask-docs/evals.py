"""Evals for the Flask docs bot: does search find the right chunk, and does the gate answer or
hand off at the right times? Real questions, real docs, real embeddings, no chat model needed.

python evals.py docs
"""
import sys

import rag

# A question, and a piece of text that the right chunk must contain. None: the docs don't cover it.
EVAL_SET = [
    ("How do I return JSON from a view?", "jsonify"),
    ("How do I serve a favicon?", "favicon.ico"),
    ("How do I limit the size of uploads?", "MAX_CONTENT_LENGTH"),
    ("How do I run Flask with gunicorn?", "gunicorn -w"),
    ("How do I flash a message to the user?", "flash("),
    ("How do I set a cookie?", "set_cookie"),
    ("How do I turn on debug mode?", "--debug"),
    ("How do I test a Flask app?", "test_client"),
    ("How do I get query string arguments?", "request.args"),
    ("How do I redirect to another page?", "redirect("),
    ("How do I build a URL for a view?", "url_for"),
    ("How do I handle a 404 error?", "errorhandler"),
    ("How do I use blueprints?", "register_blueprint"),
    ("How do I store data in the session?", "session["),
    ("How do I connect to SQLite?", "sqlite3.connect"),
    ("How do I stream a large response?", "stream_with_context"),
    ("Does Flask have a built-in admin panel?", None),
    ("How do I add rate limiting?", None),
    ("How do I deploy to Vercel?", None),
    ("How do I train a neural network?", None),
]


def run_evals(chunks, index, bm25, show=True):
    found = answered = handed_off = 0
    covered = [case for case in EVAL_SET if case[1]]
    for question, must_contain in EVAL_SET:
        hits = rag.search(question, index, bm25)
        best = max(sim for _, sim in hits)
        if must_contain is None:                          # the docs don't cover it: hand off
            ok = best < rag.MIN_SIM
            handed_off += ok
            verdict = "handed off (right)" if ok else "ANSWERED (should hand off)"
        else:
            hit = any(must_contain in chunks[i]["text"] for i, _ in hits)
            found += hit
            answered += best >= rag.MIN_SIM
            verdict = ("found" if hit else "MISSED") + ("" if best >= rag.MIN_SIM else ", handed off")
        if show:
            print(f"  {verdict:<27} {best:.2f}  {question}")
    if show:
        print(f"\nSearch found the right chunk: {found}/{len(covered)}   "
              f"Right hand-offs: {handed_off}/{len(EVAL_SET) - len(covered)}")
    return {"found": found, "answered": answered, "handed_off": handed_off}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python evals.py docs")
    chunks, index, bm25, _ = rag.refresh(sys.argv[1])
    run_evals(chunks, index, bm25)
