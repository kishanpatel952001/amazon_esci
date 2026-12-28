# Product search on Amazon ESCI

You type something like "laptop bag" and it finds the right products out of 482,105 and shows the best ones on top.

I started with simple keyword search and improved it one step at a time. This is how it works now:

```
query -> BM25 top 100 + semantic top 100 -> rank fusion keeps 100 -> LightGBM sorts them again -> top 10
```

It runs behind a small FastAPI endpoint. On test queries, MRR@10 went from 0.2757 with TF-IDF to 0.5310 with the full pipeline.

## Data

I am using the US small version of [Amazon ESCI](https://github.com/amazon-science/esci-data).

- 419,653 train and 181,701 test query-product pairs
- 482,105 products
- every pair has a label: Exact (E), Substitute (S), Complement (C) or Irrelevant (I)

I kept 10% of the train queries for validation. I split by query, so one query is never in both parts.

## How I got here

**1. TF-IDF.** I wanted a simple baseline first, so that I have something to compare with. It only matches words, and about 10% of the test pairs got a score of 0.

**2. BM25.** It also matches words, but it handles repeated words and long descriptions better. My first version used a normal matrix and it was too big for RAM, so I wrote it again using only the non-zero counts. It was much better than TF-IDF.

**3. Semantic search.** BM25 can't match two different words with the same meaning. So I used `all-MiniLM-L6-v2` to convert products and queries into vectors, and FAISS to find the closest ones. Alone it did not beat BM25 in full search, but it found some products that BM25 missed.

**4. Hybrid.** So I kept both. BM25 and semantic scores are on different scales and can't be added directly, so I used Reciprocal Rank Fusion (c = 60), which only looks at the rank. Recall@100 went from 0.5891 to 0.6237.

**5. LightGBM.** Rank fusion does not see the actual scores and does not learn from the labels. So I trained a LightGBM ranker on the labelled train data and used it to sort the 100 hybrid results again. I was not sure it would work here, because it was trained on labelled products and not on search results. So I checked on validation first and ran it on test only after that.

**6. API.** Till here everything was in notebooks. I put the full search in one file, `app.py`, so it can be used with a URL. It loads all the models and matrices once when the server starts, not on every query. First it was reading the files from my Drive, so only I could run it. The files were too big for GitHub, so I put them on Hugging Face.

## Results

All numbers are on test data, except where I have written validation.

**Searching all 482,105 products**

Only Exact products are counted as correct. There are 8,955 queries.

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
| Random order | 0.6966 |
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

`q` is the query and `k` is how many products you want (10 if you don't give it). It returns the product id, title and score of each product.

FastAPI also gives a page at `/docs` where you can try it without writing any code:

![search for laptop bag in the docs page](images/api_request.png)

This is what comes back for "laptop bag":

![top results for laptop bag](images/api_response.png)

The score is only for sorting the products of one query, it is not a probability.

One search took around 0.6 seconds on Colab. I timed only one query, 5 times, so take it as a rough number.

## How to run

**Only the API**

Open [run_api](notebooks/run_api.ipynb) in Colab and run it. It does not need Google Drive. The files come from [Hugging Face](https://huggingface.co/datasets/Kishanpatel2130/amazon_esci), around 1.65 GB, so the first start takes time.

**Everything from the start**

I ran everything on Google Colab, and the notebooks save the data in Google Drive at `MyDrive/esci_data`.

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
11. [search_test](notebooks/search_test.ipynb): the full search in one function, to try it before making the API
12. [run_api](notebooks/run_api.ipynb): starts the API and sends a query to it

The API uses my files from Hugging Face. To use the files you made, change `data_dir` in `app.py` to your folder.

## Code

`app.py` is the API. The functions I use in more than one notebook are in `src/prodsearch`:

- `text.py`: text cleaning and stemming
- `bm25.py`: BM25 written with sparse matrices
- `search.py`: BM25 search, semantic search and rank fusion
- `features.py`: features for query-product pairs, used by the ranker
- `metrics.py`: NDCG, Recall@k and MRR

## Things to keep in mind

- Random order also gets about 0.70 NDCG, because each query has only a few labelled products and many of them are relevant.
- In full search, a product without a label is counted as wrong even if it is a good match. So the real recall may be higher.
- TF-IDF was fitted only on train products but BM25 on all products, so that comparison is not fully fair.
- I have not trained MiniLM on this data. It also reads only the first 256 tokens, so long descriptions get cut.
- The search does not understand words like "not". For "# 2 pencils not sharpened" the first hybrid results are pencil sharpeners.
- I have run the API only on Colab, it is not deployed anywhere.
