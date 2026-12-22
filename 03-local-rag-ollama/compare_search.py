"""See why keyword search fails: lesson 1's search next to lesson 2's search."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from local_rag import build_index, load_pdf, make_chunks, retrieve

QUESTIONS = [
    "How many holidays do I get?",
    "Can I take vacation days into January?",
    "What happens if I fall ill?",
    "Will the company pay for my chair?",
    "How much can I spend on meals when travelling?",
]

chunks = make_chunks(load_pdf("lumen_leaf_handbook.pdf"))
words = TfidfVectorizer(stop_words="english")
word_index = words.fit_transform(c["text"] for c in chunks)
meaning_index = build_index(chunks)

print(f"{'Question':<48}{'Keywords':<12}Meaning")
for q in QUESTIONS:
    scores = cosine_similarity(words.transform([q]), word_index)[0]
    keyword = f"page {chunks[scores.argmax()]['page']}" if scores.max() > 0 else "nothing"
    print(f"{q:<48}{keyword:<12}page {retrieve(q, meaning_index, chunks)[0]['page']}")
