import math
from collections import Counter, defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from preprocessor import preprocess_text

class MatrixBM25:
    """реализация BM25 индекса через матрицы"""
    def __init__(self, k=2, b=0.75):
        self.k, self.b = k, b
        self.term2id = {}
        self.tf_matrix = None
        self.idf = None
        self.doc_len = None
        self.avgdl = 0
        self.titles = []
        self.texts = []
        self.N = 0

    def build(self, df):
        self.titles = df['Заголовок'].tolist()
        self.texts = df['Текст новости'].tolist()
        docs = [d.split() for d in df['Текст_обработанный'].tolist()]

        self.N = len(docs)
        self.doc_len = np.array([len(d) for d in docs])
        self.avgdl = np.mean(self.doc_len)

        all_terms = set()
        for doc in docs:
            all_terms.update(doc)
        self.term2id = {term: i for i, term in enumerate(sorted(all_terms))}
        n_terms = len(self.term2id)

        rows, cols, data = [], [], []
        df_counter = np.zeros(n_terms)

        for doc_id, tokens in enumerate(docs):
            term_counts = Counter(tokens)
            for term, freq in term_counts.items():
                term_id = self.term2id[term]
                rows.append(doc_id)
                cols.append(term_id)
                data.append(freq)
                df_counter[term_id] += 1

        self.tf_matrix = csr_matrix((data, (rows, cols)), shape=(self.N, n_terms))

        self.idf = np.zeros(n_terms)
        for term_id in range(n_terms):
            df = df_counter[term_id]
            self.idf[term_id] = math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    def search(self, query, top_n=10):
        preprocessed = preprocess_text(query)
        scores = np.zeros(self.N)

        for term in set(preprocessed.split()):
            if term in self.term2id:
                term_id = self.term2id[term]
                idf = self.idf[term_id]
                tf = self.tf_matrix[:, term_id].toarray().flatten()

                numerator = tf * (self.k + 1)
                denom = tf + self.k * (1 - self.b + self.b * self.doc_len / self.avgdl)
                scores += np.where(denom != 0, idf * numerator / denom, 0)

        top_ids = np.argsort(scores)[::-1][:top_n]
        return [(idx, scores[idx], self.titles[idx], self.texts[idx])
                for idx in top_ids if scores[idx] > 0]