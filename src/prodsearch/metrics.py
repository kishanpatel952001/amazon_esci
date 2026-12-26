
import numpy as np
import pandas as pd
esci_map = {'E': 1, 'S': 0.1, 'C': 0.01, 'I': 0}    # gains used in the ESCI repo
gain_map = {'E': 7, 'S': 3, 'C': 1, 'I': 0}   # 2^rel - 1 for rel = 3,2,1,0

def dcg(gains, k):
    gains = gains[:k]
    return np.sum(gains / np.log2(np.arange(2, len(gains) + 2)))

def ndcg(df, score_col, gains=gain_map, k=10):
    temp = df[["query_id", score_col]].copy()
    temp["gain"] = df["esci_label"].map(gains)
    temp = temp.sort_values(score_col, ascending=False, kind="stable")
    scores = []
    for _, g in temp.groupby("query_id")["gain"]:
        g = g.to_numpy()
        ideal = dcg(np.sort(g)[::-1], k)
        if ideal > 0:      # skip queries where everything is irrelevant
            scores.append(dcg(g, k) / ideal)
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