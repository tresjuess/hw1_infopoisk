import pandas as pd
import re
import nltk
import pymorphy3

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

_morph = pymorphy3.MorphAnalyzer()

class TextPreprocessor:
    def __init__(self, language='russian'):
        self.morph = _morph
        self.language = language
        self.stop_words = set(stopwords.words(language))

    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def tokenize(self, text):
        return word_tokenize(text, language=self.language)

    def remove_stopwords(self, tokens):
        return [token for token in tokens if token not in self.stop_words]

    def lemmatize(self, tokens):
        return [self.morph.parse(token)[0].normal_form for token in tokens]

    def preprocess(self, text):
        if not text or not isinstance(text, str):
            return []

        cleaned = self.clean_text(text)
        tokens = self.tokenize(cleaned)
        tokens = self.remove_stopwords(tokens)
        tokens = self.lemmatize(tokens)
        return tokens

    def preprocess_text_joined(self, text):
        tokens = self.preprocess(text)
        return ' '.join(tokens)

_preprocessor = TextPreprocessor()

def preprocess_text(text):
    """функция для препроцессинга текста"""
    return _preprocessor.preprocess_text_joined(text)


def preprocess_csv(input_file='sports_news.csv', output_file='sports_news_preprocessed.csv',
                   text_column='Текст новости', title_column='Заголовок'):
    """функция для сохранения обработанного текста в csv"""
    df = pd.read_csv(input_file)
    df.to_csv(input_file, index=False, encoding='utf-8-sig')

    df['Заголовок_обработанный'] = df[title_column].apply(preprocess_text)
    df['Текст_обработанный'] = df[text_column].apply(preprocess_text)

    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    return df

preprocess_csv()