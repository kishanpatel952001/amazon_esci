# Product search on Amazon ESCI

You type something like "lawn mower tires" and it should find the right products and show the best ones on top. That is what I am trying to build here.

I started with simple keyword search and I am improving it one step at a time. TF-IDF, BM25, semantic search, a hybrid of the last two and a LightGBM ranking model are done. Next is an API.

This is how the search works now:

```
query -> BM25 top 100 + semantic top 100 -> rank fusion keeps 100 -> LightGBM sorts them again
```

## Data

I am using the US small version of [Amazon ESCI](https://github.com/amazon-science/esci-data).

- 419,653 train and 181,701 test query-product pairs
- 482,105 products
- every pair has a label: Exact (E), Substitute (S), Complement (C) or Irrelevant (I)

I kept 10% of the train queries for validation. I split by query, so one query is never in both parts.

## Results

All numbers are on test data, except where I have written validation.

**1. Searching all 482,105 products**

Only Exact products are counted as correct. There are 8,955 queries.

| Method | Recall@100 | MRR@10 |
|---|---|---|
| TF-IDF | 0.4918 | 0.2757 |
| Semantic | 0.5305 | 0.3967 |
| BM25 | 0.5891 | 0.4727 |
| Hybrid | **0.6237** | 0.4931 |
| Hybrid + LightGBM | **0.6237** | **0.5310** |

For semantic search I used `all-MiniLM-L6-v2` to convert products and queries into vectors, and FAISS to find the closest ones.

Semantic search alone did not beat BM25. But it finds some products that BM25 misses, so I combined both and got a better result. BM25 and semantic scores are on different scales and can't be added directly, so I used Reciprocal Rank Fusion (c = 60), which only looks at the rank.

RRF does not see the actual scores and it does not learn from the labels. So I trained a LightGBM ranker on the labelled train data and used it to sort the 100 hybrid results again. Recall@100 stays the same because they are the same 100 products, only the order changes.

I was not sure it would work here, because the ranker was trained on labelled products and not on search results. So I checked on validation first and ran it on test only after that.

| | Recall@10 | MRR@10 |
|---|---|---|
| Hybrid (validation) | 0.3062 | 0.4887 |
| Hybrid + LightGBM (validation) | **0.3285** | **0.5282** |
| Hybrid (test) | 0.3112 | 0.4931 |
| Hybrid + LightGBM (test) | **0.3325** | **0.5310** |

**2. Sorting only the labelled products of each query**

| Method | NDCG@10 |
|---|---|
| Random order | 0.6966 |
| TF-IDF | 0.7787 |
| BM25 | 0.7869 |
| Semantic | 0.7924 |
| RRF | 0.7965 |
| LightGBM | **0.8045** |

For TF-IDF and BM25 I mixed the title score and the full text score. Title weight is 0.6 for TF-IDF (chosen on train) and 0.4 for BM25 (chosen on validation). Gains are E=7, S=3, C=1, I=0.

LightGBM uses 8 features: TF-IDF and BM25 scores on title and full text, semantic score, query length, title length, and how many query words are in the title. The last one took validation NDCG from 0.7989 to 0.8009, so I kept it.

**Things to keep in mind**

- Random order also gets about 0.70, because each query has only a few labelled products and many of them are relevant.
- In full search, a product without a label is counted as wrong even if it is a good match. So the real recall may be higher.
- TF-IDF was fitted only on train products but BM25 on all products, so that comparison is not fully fair.
- I have not trained MiniLM on this data. It also reads only the first 256 tokens, so long descriptions get cut.
- The search does not understand words like "not". For "# 2 pencils not sharpened" the first hybrid results are pencil sharpeners.

## How to run

I ran everything on Google Colab, and the data is saved in Google Drive at `MyDrive/esci_data`.

First make three folders in Drive: `esci_data/vectorizer`, `esci_data/bm25` and `esci_data/lightGBM`. Then run the notebooks in this order:

1. [data_prep](notebooks/data_prep.ipynb): downloads the data, cleans the text and saves train and test
2. [tfidf_baseline](notebooks/tfidf_baseline.ipynb): TF-IDF scores and NDCG
3. [validation_split](notebooks/validation_split.ipynb): splits train into train and validation
4. [bm25](notebooks/bm25.ipynb): saves the full product list, and you can try your own queries here
5. [evaluation](notebooks/evaluation_bwtween_tfidf_and_BM25.ipynb): TF-IDF vs BM25
6. [semantic_search](notebooks/semantic_search.ipynb): makes the embeddings and searches with FAISS, use a GPU for this one
7. [hybrid_search](notebooks/hybrid_search.ipynb): BM25 + semantic
8. [ranker_features](notebooks/ranker_features.ipynb): makes the features for LightGBM
9. [lgbm](notebooks/lgbm.ipynb): trains the ranker
10. [rerank](notebooks/rerank.ipynb): hybrid search + LightGBM, on validation and then test

## Code

The functions I use in more than one notebook are in `src/prodsearch`:

- `text.py`: text cleaning and stemming
- `bm25.py`: BM25 written with sparse matrices, because the normal matrix was too big for RAM
- `search.py`: BM25 search, semantic search and rank fusion
- `features.py`: scores for query-product pairs, used by the ranker
- `metrics.py`: NDCG, Recall@k and MRR

## Next

- [x] semantic search with FAISS
- [x] combine BM25 and semantic search
- [x] LightGBM ranking model
- [x] use the ranker on hybrid search results
- [ ] FastAPI search endpoint
