from dotenv import load_dotenv

load_dotenv(override=True)

from core.embedder import embed_query
from core.search import search_top_k

q = "What is self-attention?"
vec = embed_query(q)

docs = search_top_k(vec, k=5)
print("retrieved:", len(docs))

for i, d in enumerate(docs, 1):
    print("\n#", i, "page", d.get("page"))
    print(d.get("source_basename"))
    txt = (d.get("content") or "").replace("\n", " ")
    print(txt[:250])
