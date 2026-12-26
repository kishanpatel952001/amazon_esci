import html
import re
import pandas as pd
from nltk.stem import SnowballStemmer

def clean_text(t):
    if t is None or pd.isna(t):
        return ""
    t = html.unescape(t)
    t = re.sub(r"</?[a-zA-Z][^>]*>", " ", t)   # html tags
    return re.sub(r"\s+", " ", t).strip()

    stems = {}
    stemmer = SnowballStemmer("english")
def tokenize(text):
    text = clean_text(text).lower()
    out = []
    for w in re.findall(r"\w+", text):
        if w not in stems:
            stems[w] = stemmer.stem(w)
        out.append(stems[w])
    return out
