import re
import string
from collections import Counter

from nltk.stem import PorterStemmer

STEMMER = PorterStemmer()


def normalize_answer(value):
    text = str(value).replace(',', '').lower()
    text = ''.join(char for char in text if char not in string.punctuation)
    text = re.sub(r'\b(a|an|the|and)\b', ' ', text)
    return ' '.join(text.split())


def token_f1(prediction, reference):
    predicted = [STEMMER.stem(token) for token in normalize_answer(prediction).split()]
    expected = [STEMMER.stem(token) for token in normalize_answer(reference).split()]
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if not overlap:
        return 0.0
    return 2 * overlap / (len(predicted) + len(expected))


def locomo_f1(prediction, reference, category):
    category = int(category)
    if category == 5:
        response = str(prediction).lower()
        return float('no information available' in response or 'not mentioned' in response)
    if category == 3:
        reference = str(reference).split(';')[0].strip()
    if category == 1:
        predictions = [part.strip() for part in str(prediction).split(',')]
        references = [part.strip() for part in str(reference).split(',')]
        return sum(max(token_f1(part, gold) for part in predictions)
                   for gold in references) / len(references)
    return token_f1(prediction, reference)
