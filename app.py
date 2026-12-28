import os
import pickle
import faiss
import numpy as np
import pandas as pd
import lightgbm as lgb
from fastapi import FastAPI
from scipy.sparse import load_npz
from sentence_transformers import SentenceTransformer
from prodsearch.search import search_bm25, search_semantic, rrf
from prodsearch.features import bm25_pair, semantic_pair, word_match

from huggingface_hub import snapshot_download

data_dir = snapshot_download('Kishanpatel2130/amazon_esci',repo_type='dataset')

# loading once when the server starts
all_products = pd.read_parquet(f'{data_dir}/all_products.parquet',columns=['product_id','product_title'])
all_products['row'] = range(len(all_products))
product_ids = all_products['product_id'].to_numpy()

title_vector = pickle.load(open(f'{data_dir}/bm25/bm25_countvector_title.pkl','rb'))
merged_vector = pickle.load(open(f'{data_dir}/bm25/bm25_countvector.pkl','rb'))
title_mat = load_npz(f'{data_dir}/bm25/bm25_title_mat.npz')
merged_mat = load_npz(f'{data_dir}/bm25/bm25_merged_mat.npz')

title_vctr = pickle.load(open(f'{data_dir}/vectorizer/title_vctr.pkl','rb'))
merged_vctr = pickle.load(open(f'{data_dir}/vectorizer/merged_vctr.pkl','rb'))
title_tfidf = load_npz(f'{data_dir}/bm25/tfidf_title_mat.npz')
merged_tfidf = load_npz(f'{data_dir}/bm25/tfidf_merged_mat.npz')

path = f'{data_dir}/emb_minilm'
embeded_mat = np.concatenate([np.load(os.path.join(path,f)) for f in sorted(os.listdir(path))])
index = faiss.IndexFlatIP(embeded_mat.shape[1])
index.add(embeded_mat)

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
ranker = lgb.Booster(model_file=f'{data_dir}/lightGBM/ranker_v1.txt')


def get_products(text):
    query = pd.DataFrame({'query_id':[0],'query':[text]})
    bm25 = search_bm25(query,merged_vector,merged_mat,product_ids)
    sem = search_semantic(query,model,index,product_ids)
    top = rrf(bm25,sem)[0]
    return all_products[all_products['product_id'].isin(top)].copy()

def add_features(df,text):
    df['query'] = text
    r = df['row'].to_numpy()
    df['title_score'] = bm25_pair(df,r,title_vctr,title_tfidf)
    df['merged_score'] = bm25_pair(df,r,merged_vctr,merged_tfidf)
    df['bm25_title'] = bm25_pair(df,r,title_vector,title_mat)
    df['bm25_merged'] = bm25_pair(df,r,merged_vector,merged_mat)
    df['semantic'] = semantic_pair(df,r,model,embeded_mat)
    df['q_len'] = len(text.split())
    df['title_len'] = df['product_title'].str.split().str.len()
    df['title_match'] = [word_match(text,t) for t in df['product_title']]
    return df


app = FastAPI()

@app.get('/search')
def search(q: str, k: int = 10):
    df = get_products(q)
    df = add_features(df,q)
    df['score'] = ranker.predict(df[ranker.feature_name()])
    df = df.sort_values('score',ascending=False)
    return df[['product_id','product_title','score']].head(k).to_dict('records')
