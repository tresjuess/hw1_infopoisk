import math
from collections import defaultdict, Counter
from preprocessor import preprocess_text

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

        self.N = len(docs)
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
        preprocessed = preprocess_text(query)
        for term in set(preprocessed.split()):
            if term in self.idf:
                idf = self.idf[term]
                for doc_id, tf in self.index[term]:
                    numerator = tf * (self.k + 1)
                    denom = tf + self.k * (1 - self.b + self.b * self.doc_len[doc_id] / self.avgdl)
                    scores[doc_id] += idf * numerator / denom if denom else 0

        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_n]
        return [(doc_id, score, self.titles[doc_id], self.texts[doc_id])
                for doc_id, score in ranked]