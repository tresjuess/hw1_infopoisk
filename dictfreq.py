from collections import defaultdict, Counter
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
        preprocessed = preprocess_text(query)
        for term in set(preprocessed.split()):
            for doc_id, freq in self.index.get(term, []):
                scores[doc_id] += freq

        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_n]
        return [(doc_id, score, self.titles[doc_id], self.texts[doc_id])
                for doc_id, score in ranked]