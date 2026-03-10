import math
from collections import defaultdict, Counter
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from preprocessor import preprocess_text

class DictFreq:
    """ручная реализация частотного индекса через словари"""
    def __init__(self):
        self.index = defaultdict(list)  # {терм: (doc_id, частота)}
        self.titles = []
        self.texts = []

    def build(self, df):
        self.titles = df['Заголовок'].tolist()
        self.texts = df['Текст новости'].tolist()
        docs = [d.split() for d in df['Текст_обработанный'].tolist()]

        for doc_id, tokens in enumerate(docs):
            for term, freq in Counter(tokens).items():
                self.index[term].append((doc_id, freq))

    def search(self, query, top_n=10):
        scores = defaultdict(float)

        for term in set(preprocess_text(query).split()):
            for doc_id, freq in self.index.get(term, []):
                scores[doc_id] += freq

        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_n]
        return [(doc_id, score, self.titles[doc_id], self.texts[doc_id])
                for doc_id, score in ranked]

class DictBM25:
    """ручная реализация BM25 индекса через словари"""
    def __init__(self, k=2, b=0.75):
        self.k, self.b = k, b
        self.index = defaultdict(list)
        self.doc_len = []
        self.titles = []
        self.texts = []
        self.idf = {}
        self.N = 0
        self.avgdl = 0

    def build(self, df):
        self.titles = df['Заголовок'].tolist()
        self.texts = df['Текст новости'].tolist()
        docs = [d.split() for d in df['Текст_обработанный'].tolist()]

        self.N = len(docs)  # количество документов в корпусе
        total_len = 0

        for doc_id, tokens in enumerate(docs):
            self.doc_len.append(len(tokens))
            total_len += len(tokens)
            for term, freq in Counter(tokens).items():
                self.index[term].append((doc_id, freq))

        self.avgdl = total_len / self.N

        for term, postings in self.index.items():
            df = len(postings)
            self.idf[term] = math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    def search(self, query, top_n=10):

        scores = defaultdict(float)
        for term in set(preprocess_text(query).split()):
            if term in self.idf:
                idf = self.idf[term]
                for doc_id, tf in self.index[term]:
                    # формула BM25
                    numerator = tf * (self.k + 1)
                    denom = tf + self.k * (1 - self.b + self.b * self.doc_len[doc_id] / self.avgdl)
                    scores[doc_id] += idf * numerator / denom if denom else 0

        ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_n]
        return [(doc_id, score, self.titles[doc_id], self.texts[doc_id])
                for doc_id, score in ranked]

class MatrixFreq:
    """реализация частотного индекса через матрицы"""
    def __init__(self):
        self.term2id = {}  # словарь {терм: номер столбца}
        self.matrix = None
        self.titles = []
        self.texts = []

    def build(self, df):
        self.titles = df['Заголовок'].tolist()
        self.texts = df['Текст новости'].tolist()
        docs = [d.split() for d in df['Текст_обработанный'].tolist()]

        all_terms = set()
        for doc in docs:
            all_terms.update(doc)
        self.term2id = {term: i for i, term in enumerate(sorted(all_terms))}

        rows, cols, data = [], [], []
        for doc_id, tokens in enumerate(docs):
            for term, freq in Counter(tokens).items():
                rows.append(doc_id)
                cols.append(self.term2id[term])
                data.append(freq)

        self.matrix = csr_matrix((data, (rows, cols)),
                                 shape=(len(docs), len(self.term2id)))

    def search(self, query, top_n=10):
        q_vec = np.zeros(self.matrix.shape[1])
        for term in preprocess_text(query).split():
            if term in self.term2id:
                q_vec[self.term2id[term]] += 1

        scores = q_vec @ self.matrix.T
        if hasattr(scores, 'toarray'):
            scores = scores.toarray().flatten()
        else:
            scores = scores.flatten()

        score_tuples = [(i, scores[i]) for i in range(len(scores)) if scores[i] > 0]
        ranked = sorted(score_tuples, key=lambda x: (-x[1], x[0]))[:top_n]

        return [(idx, score, self.titles[idx], self.texts[idx])
                for idx, score in ranked]

class MatrixBM25:
    """реализация BM25 индекса через матрицы"""
    def __init__(self, k=2, b=0.75):
        self.k, self.b = k, b
        self.term2id = {}  # словарь {терм: id}
        self.tf_matrix = None  # матрица частот
        self.idf = None
        self.doc_len = None
        self.avgdl = 0
        self.titles = []
        self.texts = []
        self.N = 0  # количество документов в корпусе

    def build(self, df):
        self.titles = df['Заголовок'].tolist()
        self.texts = df['Текст новости'].tolist()
        docs = [d.split() for d in df['Текст_обработанный'].tolist()]

        self.N = len(docs)
        self.doc_len = np.array([len(d) for d in docs])
        self.avgdl = np.mean(self.doc_len)

        # все уникальные термы
        all_terms = set()
        for doc in docs:
            all_terms.update(doc)
        self.term2id = {term: i for i, term in enumerate(sorted(all_terms))}
        n_terms = len(self.term2id)

        # TF-матрица
        rows, cols, data = [], [], []
        df_counter = np.zeros(n_terms)  # документная частота для каждого терма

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
        scores = np.zeros(self.N)

        # уникальные слова в запросе
        for term in set(preprocess_text(query).split()):
            if term in self.term2id:
                term_id = self.term2id[term]
                idf = self.idf[term_id]  # IDF
                tf = self.tf_matrix[:, term_id].toarray().flatten()  # TF для всех документов

                # BM25 векторизованно
                numerator = tf * (self.k + 1)
                denom = tf + self.k * (1 - self.b + self.b * self.doc_len / self.avgdl)
                scores += np.where(denom != 0, idf * numerator / denom, 0)

        top_ids = np.argsort(scores)[::-1][:top_n]
        return [(idx, scores[idx], self.titles[idx], self.texts[idx])
                for idx in top_ids if scores[idx] > 0]

_engine = None

def get_engine():
    global _engine
    if _engine is None:
        df = pd.read_csv('sports_news_preprocessed.csv')
        _engine = {
            'dict_freq': DictFreq(),
            'dict_bm25': DictBM25(),
            'matrix_freq': MatrixFreq(),
            'matrix_bm25': MatrixBM25()
        }
        for idx in _engine.values():
            idx.build(df)
    return _engine

def final_search(query, index_type='dict_bm25', top_n=10):
    """функция поиска, возвращает список кортежей (doc_id, релевантность, заголовок, сам текст новости)"""
    results = get_engine()[index_type].search(query, top_n)

    print(f'\nЗапрос: {query}')
    print(f'Найдено: {len(results)} документов')

    for i, (_, score, title, text) in enumerate(results, 1):
        print(f'\n{i}. {title} (релевантность: {score:.3f} по индексу {index_type})')
        print(f'{text}')
    return results