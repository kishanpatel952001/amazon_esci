# Product search on Amazon ESCI

You type something like "laptop bag" and it gives the top 10 products out of 482,105.

```
query -> BM25 top 100 + semantic top 100 -> rank fusion keeps 100 -> LightGBM sorts them again -> top 10
```


## Data

Data is the US small version of Amazon ESCI, with 419,653 train and 181,701 test query-product pairs. Each pair is labelled Exact, Substitute, Complement or Irrelevant. I kept 10% of the train queries for validation, split by query so that no query is in both parts.

## How I got here

**1. TF-IDF.** : started with this as a simple baseline, on stemmed words.

**2. BM25(k1 = 1.2, b = 0.75)** handles repeated words and long text better. I wrote it myself. The first version used a dense matrix and did not fit in RAM, so I changed it to a sparse one.

**3. Semantic search.** BM25 can't match different words with the same meaning, so I used all-MiniLM-L6-v2 embeddings with a FAISS flat index (exact search, cosine similarity).

**4. Hybrid.** semantic alone was worse than BM25 but found some products BM25 missed. Their scores are on different scales, so I combined the ranks with Reciprocal Rank Fusion (c = 60).

**5. LightGBM.** RRF does not use the actual scores or the labels, so I trained a LambdaRank model to sort the 100 hybrid results again. It uses 8 features: TF-IDF and BM25 scores on title and full text, semantic score, query length, title length and word match with the title.

**6. API.**put everything in app.py using FastAPI. Models and matrices load once when the server starts, not on every query.

## Results

All numbers are on test data, except where I have written validation.

**Searching all 482,105 products**

Searching all 482,105 products for 8,955 test queries. Only Exact products are counted as correct.

| Method | Recall@100 | MRR@10 |
|---|---|---|
| TF-IDF | 0.4918 | 0.2757 |
| Semantic | 0.5305 | 0.3967 |
| BM25 | 0.5891 | 0.4727 |
| Hybrid | **0.6237** | 0.4931 |
| Hybrid + LightGBM | **0.6237** | **0.5310** |

LightGBM does not change Recall@100 because they are the same 100 products, only the order changes. Its effect is visible in the top 10:

| | Recall@10 | MRR@10 |
|---|---|---|
| Hybrid (validation) | 0.3062 | 0.4887 |
| Hybrid + LightGBM (validation) | **0.3285** | **0.5282** |
| Hybrid (test) | 0.3112 | 0.4931 |
| Hybrid + LightGBM (test) | **0.3325** | **0.5310** |

**Sorting only the labelled products of each query**

| Method | NDCG@10 |
|---|---|
| TF-IDF | 0.7787 |
| BM25 | 0.7869 |
| Semantic | 0.7924 |
| RRF | 0.7965 |
| LightGBM | **0.8045** |

For TF-IDF and BM25 I mixed the title score and the full text score here. Title weight is 0.6 for TF-IDF (chosen on train) and 0.4 for BM25 (chosen on validation). Gains are E=7, S=3, C=1, I=0.

LightGBM uses 8 features: TF-IDF and BM25 scores on title and full text, semantic score, query length, title length, and how many query words are in the title. The last one took validation NDCG from 0.7989 to 0.8009, so I kept it.

## API

```
GET /search?q=laptop bag&k=10
```


![search for laptop bag in the docs page](images/api_request.png)

This is what comes back for "laptop bag":

![top results for laptop bag](images/api_response.png)

The score is only for sorting the products of one query, it is not a probability.


## How to run

**Only the API**

Open [run_api](notebooks/run_api.ipynb) in Colab and run it.the first start may take some time.

**Everything from the start**

To run everything from the start, change the data paths in the notebooks to your own folder. Make three folders inside it first: vectorizer, bm25 and lightGBM. Then run the notebooks in this order:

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
11. [search_test](notebooks/search_test.ipynb): the full search in one function, to try it before making the API
12. [run_api](notebooks/run_api.ipynb): starts the API and sends a query to it

I changed my GitHub username, so if git clone gives an error in any notebook, use this link:

```
git clone https://github.com/iamkishan-patel/amazon_esci.git
```

## Code

`app.py` is the API. The functions I use in more than one notebook are in `src/prodsearch`:

- `text.py`: text cleaning and stemming
- `bm25.py`: BM25 written with sparse matrices
- `search.py`: BM25 search, semantic search and rank fusion
- `features.py`: features for query-product pairs, used by the ranker
- `metrics.py`: NDCG, Recall@k and MRR

## Things to keep in mind

- I have not trained MiniLM on this data. It also reads only the first 256 tokens, so long descriptions get cut.
- The search does not understand words like "not". For "# 2 pencils not sharpened" the first hybrid results are pencil sharpeners.
- I have run the API only on Colab, it is not deployed anywhere.
