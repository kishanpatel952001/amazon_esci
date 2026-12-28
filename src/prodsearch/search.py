import numpy as np


def search_bm25(query,vector,matrix,product_ids,k=100):
    result = {}
    for qid,q in zip(query['query_id'],query['query']):
        q = vector.transform([q])
        s = matrix @ q.T
        s = s.toarray().ravel()
        top = np.argsort(-s)[:k]
        top = top[s[top] > 0]    # no common word means no match
        result[qid] = product_ids[top]
    return result

def search_semantic(query,model,index,product_ids,k=100):
    result = {}
    emb = model.encode(query['query'].tolist(),batch_size=256,normalize_embeddings=True)
    s,rows = index.search(emb,k)
    for qid,r in zip(query['query_id'],rows):
        result[qid] = product_ids[r]
    return result

def rrf(bm25,sem,c=60,k=100):
    result = {}
    for qid in bm25:
        score = {}
        for rank,p in enumerate(bm25[qid],1):
            score[p] = 1/(c+rank)
        for rank,p in enumerate(sem[qid],1):
            score[p] = score.get(p,0) + 1/(c+rank) 
        top = sorted(score,key=score.get,reverse=True)
        result[qid] = top[:k]
    return result
