import pandas as pd
from search import final_search

query = 'Леклер радио'
index_types = ['dict_freq', 'matrix_freq', 'dict_bm25', 'matrix_bm25']

results_dict = {}
for idx_type in index_types:
    results = final_search(query, idx_type, 10)
    results_dict[idx_type] = [score for _, score, title, _ in results]

print("Сравнение значений релевантности:")

df = pd.DataFrame(results_dict)
df.index = [f"{i + 1}" for i in range(len(df))]
print(df)