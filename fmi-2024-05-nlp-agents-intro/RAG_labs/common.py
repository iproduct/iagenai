import numpy as np
import pandas as pd
import re, math
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS = ["A lease may terminate early after material breach and written notice.",
        "Rent is payable monthly by bank transfer.",
        "Termination requires thirty days written notice.",
        "The landlord must repair structural defects.",
        "A tenant may terminate after an uncured material breach.",
        "A security deposit is refundable after inspection.",
        "Solar panels generate electricity from sunlight.",
        "Lease renewal requires mutual written agreement."]
Q = "What are the lease termination conditions?"
REL = {0: 3, 2: 2, 4: 3}


def tokens(s): return re.findall(r"\w+", s.lower())


def bm25(q, docs=DOCS, k1=1.5, b=.75):
    ts = list(map(tokens, docs));
    avg = np.mean(list(map(len, ts)));
    out = []
    for t in ts:
        c = Counter(t);
        score = 0
        for w in set(tokens(q)):
            df = sum(w in d for d in ts);
            idf = math.log(1 + (len(ts) - df + .5) / (df + .5));
            f = c[w];
            score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(t) / avg))
        out.append(score)
    return np.array(out)


def rank(scores): return np.argsort(-np.asarray(scores), kind="stable").tolist()


def show(ids, scores=None):
    return pd.DataFrame(
        [{"id": i, "text": DOCS[i], "score": None if scores is None else float(scores[i])} for i in ids])


def rrf(*lists, k=60):
    s = Counter()
    for l in lists:
        for j, i in enumerate(l, 1): s[i] += 1 / (k + j)
    return sorted(s, key=s.get, reverse=True)


def metrics(ids, rel=REL, k=5):
    assert len(set(ids)) == len(ids)
    hits = [int(rel.get(i, 0) > 0) for i in ids[:k]];
    r = sum(v > 0 for v in rel.values());
    ap = sum(sum(hits[:j + 1]) / (j + 1) * h for j, h in enumerate(hits)) / max(r, 1)
    dcg = sum((2 ** rel.get(i, 0) - 1) / math.log2(j + 2) for j, i in enumerate(ids[:k]));
    ideal = sum((2 ** v - 1) / math.log2(j + 2) for j, v in enumerate(sorted(rel.values(), reverse=True)[:k]))
    return dict(precision=sum(hits) / k, recall=sum(hits) / max(r, 1),
                RR=next((1 / (j + 1) for j, h in enumerate(hits) if h), 0), AP=ap, DCG=dcg,
                NDCG=dcg / ideal if ideal else 0)


def dense(texts):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").encode(texts, normalize_embeddings=True)


def cross(q, docs):
    from sentence_transformers import CrossEncoder
    return np.asarray(CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2").predict([(q, d) for d in docs]))


def llm(prompt):
    import os
    from openai import OpenAI
    client = OpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama",  # required by the SDK, ignored by Ollama
    )
    return client.chat.completions.create(
        model=os.environ.get("OLLAMA_MODEL", "llama3.2"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    ).choices[0].message.content


# def llm(prompt):
#     import os
#     from openai import OpenAI
#     return OpenAI().chat.completions.create(model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
#                                             messages=[{"role": "user", "content": prompt}], temperature=0).choices[
#         0].message.content

