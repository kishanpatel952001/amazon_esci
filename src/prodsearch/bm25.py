import numpy as np
from scipy.sparse import csr_matrix

'''   
def bm25_weights(cntr,k1= 1.2, b=0.75):

    *** Actual formula but it was creating a non sparse matrix and about 386 GB of ram so i had to get help***


    tf = cntr.toarray().astype(np.float64)
    n_documents ,n_vocab = tf.shape
    document_frequency =  (tf > 0).sum(axis =0)
    idf = np.log(1+(n_documents -document_frequency +0.5)/(document_frequency +0.5)) 
    doc_len = tf.sum(axis=1, keepdims=True)
    avg_doc_len = doc_len.mean()

    numerator = tf * (k1 + 1)
    denominator = tf + k1 * (1 - b + b * (doc_len / avg_doc_len))

    weight = idf * (numerator / denominator)
    return weight

    '''

def bm25_weights(cntr, k1=1.2, b=0.75):
    tf = cntr.data      
    n_documents, n_vocab = cntr.shape
    document_frequency = np.bincount(cntr.indices, minlength=n_vocab)
    idf = np.log(1 + (n_documents - document_frequency + 0.5) / (document_frequency + 0.5))
    doc_len = np.asarray(cntr.sum(axis=1)).ravel()
    avg_doc_len = doc_len.mean()

    length_norm = k1 * (1 - b + b * (doc_len / avg_doc_len))
    length_norm = np.repeat(length_norm, np.diff(cntr.indptr))

    numerator = tf * (k1 + 1)
    denominator = tf + length_norm
    bm25 = idf[cntr.indices] * (numerator / denominator)
    return csr_matrix((bm25.astype(np.float32), cntr.indices, cntr.indptr), shape=cntr.shape)



def search(query,vector,matrix,products,k=10):
  # query -str
  #vector - sklearncountverorise object
  #matrix - transforming vector on one of columns
  # product tile unique
  q = vector.transform([query])
  s = matrix @ q.T
  s = s.toarray().ravel()

  return products[np.argsort(-s)[:k]]