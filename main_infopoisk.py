from search import final_search

"""варианты индексов: 'dict_freq', 'dict_bm25', 'matrix_freq', 'matrix_bm25'"""

# сравнение работы 2 вариантов индекса
final_search('Леклер радио', 'dict_bm25', 10)
final_search('Леклер радио', 'matrix_bm25', 10)