import pandas as pd
from dictfreq import DictFreq
from dictbm25 import DictBM25
from matrixfreq import MatrixFreq
from matrixbm25 import MatrixBM25

_engine = None

def get_engine():
    """все индексы"""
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
    """функция поиска, возвращает список кортежей (doc_id, релевантность, заголовок, текст)"""
    results = get_engine()[index_type].search(query, top_n)

    print(f'\nЗапрос: {query}')
    print(f'Найдено: {len(results)} документов')

    for i, (_, score, title, text) in enumerate(results, 1):
        print(f'\n{i}. {title} (релевантность: {score:.3f} по индексу {index_type})')
        print(f'{text}')
    return results