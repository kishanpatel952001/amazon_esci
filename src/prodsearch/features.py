import numpy as np
from prodsearch.text import tokenize

def bm25_pair(df,rows,vector,matrix):
    q = vector.transform(df['query'])
    p = matrix[rows]
    s = p.multiply(q).sum(axis=1)
    return np.asarray(s).ravel()

def semantic_pair(df,rows,model,emb,step=50000):
    queries = df['query'].unique()
    q_emb = model.encode(queries.tolist(),batch_size=256,normalize_embeddings=True)
    q_no = {q:i for i,q in enumerate(queries)}
    q_rows = df['query'].map(q_no).to_numpy()
    result = []
    for i in range(0,len(df),step):    # in parts to save ram
        p = emb[rows[i:i+step]]
        q = q_emb[q_rows[i:i+step]]
        result.append((p*q).sum(axis=1))
    return np.concatenate(result)

def word_match(query,title):
    q = set(tokenize(query))
    t = set(tokenize(title))
    if len(q) == 0:
        return 0
    return len(q & t) / len(q)