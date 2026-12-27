# Product search on Amazon ESCI

You type something like "lawn mower tires" and it should find the right products and show the best ones on top. That is what I am trying to build here.

I started with simple keyword search and I am improving it one step at a time. TF-IDF, BM25, semantic search and a hybrid of the last two are done. Next is a ranking model and then an API.

## Data

I am using the US small version of [Amazon ESCI](https://github.com/amazon-science/esci-data).

- 419,653 train and 181,701 test query-product pairs
- 482,105 products
- every pair has a label: Exact (E), Substitute (S), Complement (C) or Irrelevant (I)

I kept 10% of the train queries for validation. I split by query, so one query is never in both parts.

## Results

All numbers here are on test data.

**1. Searching all 482,105 products**

Only Exact products are counted as correct. There are 8,955 queries.

| Method | Recall@100 | MRR@10 |
|---|---|---|
| TF-IDF | 0.4918 | 0.2757 |
| Semantic | 0.5305 | 0.3967 |
| BM25 | 0.5891 | 0.4727 |
| Hybrid | **0.6233** | **0.4929** |

For semantic search I used `all-MiniLM-L6-v2` to convert products and queries into vectors, and FAISS to find the closest ones.

Semantic search alone did not beat BM25. But it finds some products that BM25 misses, so I combined both and got the best result. BM25 and semantic scores are on different scales and can't be added directly, so I used Reciprocal Rank Fusion (c = 60), which only looks at the rank.

**2. Sorting only the labelled products of each query**

| Method | NDCG@10 |
|---|---|
| Random order | 0.6966 |
| TF-IDF | 0.7787 |
| BM25 | **0.7869** |

Here I mixed the title score and the full text score. Title weight is 0.6 for TF-IDF (chosen on train) and 0.4 for BM25 (chosen on validation). Gains are E=7, S=3, C=1, I=0.

**Things to keep in mind**

- Random order also gets about 0.70, because each query has only a few labelled products and many of them are relevant.
- In full search, a product without a label is counted as wrong even if it is a good match. So the real recall may be higher.
- TF-IDF was fitted only on train products but BM25 on all products, so that comparison is not fully fair.
- I have not trained MiniLM on this data. It also reads only the first 256 tokens, so long descriptions get cut.

## How to run

I ran everything on Google Colab, and the data is saved in Google Drive at `MyDrive/esci_data`.

First make two folders in Drive: `esci_data/vectorizer` and `esci_data/bm25`. Then run the notebooks in this order:

1. [data_prep](notebooks/data_prep.ipynb): downloads the data, cleans the text and saves train and test
2. [tfidf_baseline](notebooks/tfidf_baseline.ipynb): TF-IDF scores and NDCG
3. [validation_split](notebooks/validation_split.ipynb): splits train into train and validation
4. [bm25](notebooks/bm25.ipynb): saves the full product list, and you can try your own queries here
5. [evaluation](notebooks/evaluation_bwtween_tfidf_and_BM25.ipynb): TF-IDF vs BM25
6. [semantic_search](notebooks/semantic_search.ipynb): makes the embeddings and searches with FAISS, use a GPU for this one
7. [hybrid_search](notebooks/hybrid_search.ipynb): BM25 + semantic

## Code

The functions I use in more than one notebook are in `src/prodsearch`:

- `text.py`: text cleaning and stemming
- `bm25.py`: BM25 written with sparse matrices, because the normal matrix was too big for RAM
- `search.py`: BM25 search, semantic search and rank fusion
- `metrics.py`: NDCG, Recall@k and MRR

## Next

- [x] semantic search with FAISS
- [x] combine BM25 and semantic search
- [ ] LightGBM ranking model
- [ ] FastAPI search endpoint
