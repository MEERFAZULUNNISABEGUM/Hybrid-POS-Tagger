import nltk
import streamlit as st
from nltk.corpus import brown
from nltk.tag import brill, brill_trainer
from nltk.tag import UnigramTagger, BigramTagger
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer

# ---------------- RULE BASED TAGGER ----------------
def rule_based_tagger(tokens):
    tagged = []
    for word in tokens:
        if word.lower() in ['a', 'an', 'the']:
            tag = 'DT'
        elif word.endswith('ing'):
            tag = 'VBG'
        elif word.endswith('ly'):
            tag = 'RB'
        elif word[0].isupper():
            tag = 'NNP'
        else:
            tag = 'NN'
        tagged.append((word, tag))
    return tagged


# ---------------- HMM (STOCHASTIC) TAGGER ----------------
def hmm_tagger(tokens):
    return nltk.pos_tag(tokens)


# ---------------- TRANSFORMATION BASED TAGGER (BRILL) ----------------
@st.cache_resource
def train_brill_tagger():
    tagged_sents = brown.tagged_sents(categories='news')

    unigram = UnigramTagger(tagged_sents)
    bigram = BigramTagger(tagged_sents, backoff=unigram)

    templates = brill.brill24()
    trainer = brill_trainer.BrillTaggerTrainer(bigram, templates)

    return trainer.train(tagged_sents[:500], max_rules=10)

brill_model = train_brill_tagger()

def brill_tagger(tokens):
    return brill_model.tag(tokens)


# ---------------- MAXIMUM ENTROPY TAGGER ----------------
def word_features(sent, i):
    word = sent[i]
    return {
        'word': word,
        'suffix3': word[-3:],
        'suffix2': word[-2:],
        'is_upper': word.isupper(),
        'is_title': word.istitle(),
        'is_digit': word.isdigit()
    }

@st.cache_resource
def train_maxent():
    sentences = brown.tagged_sents(categories='news')[:1000]
    X, y = [], []

    for sent in sentences:
        words, tags = zip(*sent)
        for i in range(len(words)):
            X.append(word_features(words, i))
            y.append(tags[i])

    vec = DictVectorizer()
    X = vec.fit_transform(X)

    clf = LogisticRegression(max_iter=200)
    clf.fit(X, y)

    return clf, vec

clf, vec = train_maxent()

def maxent_tagger(tokens):
    features = [word_features(tokens, i) for i in range(len(tokens))]
    X = vec.transform(features)
    tags = clf.predict(X)
    return list(zip(tokens, tags))
@st.cache_resource
def download_nltk_data():
    nltk.download('punkt')
    nltk.download('brown')
    nltk.download('averaged_perceptron_tagger')
    nltk.download('averaged_perceptron_tagger_eng')  # 🔥 REQUIRED FIX

download_nltk_data()

