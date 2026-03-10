from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from preprocessor import preprocess_text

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
        preprocessed = preprocess_text(query)
        q_vec = np.zeros(self.matrix.shape[1])
        for term in preprocessed.split():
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