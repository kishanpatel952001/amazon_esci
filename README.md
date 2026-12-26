# Product search on Amazon ESCI

Given a search query like "lawn mower tires", find the matching products and rank the best ones first.

I am building this step by step, starting from simple keyword search. TF-IDF and BM25 are done. Semantic search, a learning to rank model and an API are next.

## Data

[Amazon ESCI](https://github.com/amazon-science/esci-data) (Shopping Queries Dataset), US small version.

- 419,653 train and 181,701 test query-product pairs
- 482,105 products
- each pair is labelled Exact (E), Substitute (S), Complement (C) or Irrelevant (I)

10% of the train queries are kept for validation. The split is by query, so the same query is never in both parts.

## Results

All numbers are on the test set.

**Reranking**: sort only the products that are labelled for each query.

| Method | NDCG@10 |
|---|---|
| Random order | 0.6966 |
| TF-IDF | 0.7787 |
| BM25 | **0.7869** |

Both methods mix a title score and a full text score. The title weight is 0.6 for TF-IDF (chosen on train) and 0.4 for BM25 (chosen on validation). Gains are E=7, S=3, C=1, I=0.

**Full search**: search all 482,105 products using the full product text. Only Exact products count as correct (8,955 queries).

| Method | Recall@100 | MRR@10 |
|---|---|---|
| TF-IDF | 0.4918 | 0.2757 |
| BM25 | **0.5891** | **0.4727** |

Notes:

- Random order already gets about 0.70 NDCG because each query has a short list of labelled products and many of them are relevant.
- Products without a label are counted as wrong in full search, so the real recall may be higher.
- TF-IDF was fitted on train products only and BM25 on all products, so the comparison is not fully equal.

## How to run

The notebooks run on Google Colab and save data to Google Drive in `MyDrive/esci_data`.

1. Create the folder `MyDrive/esci_data/vectorizer` in your Drive.
2. Open the notebooks in Colab and run them in this order:

| Notebook | What it does |
|---|---|
| [data_prep](notebooks/data_prep.ipynb) | downloads ESCI, cleans the text, saves train and test |
| [tfidf_baseline](notebooks/tfidf_baseline.ipynb) | TF-IDF scores and NDCG |
| [validation_split](notebooks/validation_split.ipynb) | makes the train and validation split |
| [evaluation](notebooks/evaluation_bwtween_tfidf_and_BM25.ipynb) | BM25 scores and the comparison above |

[bm25](notebooks/bm25.ipynb) is optional. It builds the BM25 matrix and lets you try your own queries.

## Code

- `src/prodsearch/text.py`: text cleaning and stemming
- `src/prodsearch/bm25.py`: BM25 weights on a sparse matrix
- `src/prodsearch/metrics.py`: NDCG, Recall@k and MRR

## Next

- [ ] semantic search with embeddings and FAISS
- [ ] combine BM25 and semantic results
- [ ] LightGBM ranking model
- [ ] FastAPI search endpoint
