
import numpy as np
import pandas as pd
esci_map = {'E': 1, 'S': 0.1, 'C': 0.01, 'I': 0}    # gains used in the ESCI repo
gain_map = {'E': 7, 'S': 3, 'C': 1, 'I': 0}   # 2^rel - 1 for rel = 3,2,1,0

def dcg(gains,k):
    total = 0
    rank = 1
    for g in gains[:k]:
        total += g / np.log2(rank+1)
        rank += 1
    return total

def ndcg(df,score_col,gains=gain_map,k=10):
    scores = []
    for q,d in df.groupby('query_id'):
        d = d.sort_values(score_col,ascending=False,kind='stable')
        my_order = [gains[x] for x in d['esci_label']]
        best_order = sorted(my_order,reverse=True)
        best = dcg(best_order,k)
        if best > 0:
            scores.append(dcg(my_order,k) / best)
    return np.mean(scores)


def recall_at_k(results,relevant,k=100):
    scores = []
    for q,rel in relevant.items():
        match = set( results[q][:k]) & rel
        scores.append(len(match) / len(rel))
    return np.mean(scores)
def mrr(results, relevant, k=10):
    scores = []
    for q, rel in relevant.items():
        score = 0
        for rank, pid in enumerate(results[q][:k], start=1):
            if pid in rel:
                score = 1 / rank
                break
        scores.append(score)
    return np.mean(scores)
