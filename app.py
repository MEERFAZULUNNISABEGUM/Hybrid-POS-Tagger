import streamlit as st
import nltk
from taggers import (
    rule_based_tagger,
    hmm_tagger,
    brill_tagger,
    maxent_tagger
)

# ---------------- DOWNLOAD NLTK DATA ----------------
@st.cache_resource
def download_nltk_data():
    nltk.download('punkt')
    nltk.download('averaged_perceptron_tagger')
    nltk.download('brown')

download_nltk_data()

# ---------------- STREAMLIT UI ----------------
st.set_page_config(page_title="Hybrid POS Tagger", layout="centered")

st.title("🧠 Hybrid Part-of-Speech Tagger")
st.markdown("""
### Rule-Based | HMM | Transformation-Based | Maximum Entropy  
""")

text = st.text_area("✍️ Enter English text:", height=150)

tagger_type = st.selectbox(
    "Choose PoS Tagging Approach:",
    [
        "Rule-Based Tagger",
        "Stochastic Tagger (HMM)",
        "Transformation-Based Tagger",
        "Maximum Entropy Tagger"
    ]
)

# ---------------- TAGGING LOGIC ----------------
if st.button("🔍 Tag Text"):
    if text.strip() == "":
        st.warning("⚠️ Please enter some text.")
    else:
        tokens = nltk.word_tokenize(text)

        try:
            if tagger_type == "Rule-Based Tagger":
                output = rule_based_tagger(tokens)

            elif tagger_type == "Stochastic Tagger (HMM)":
                output = hmm_tagger(tokens)

            elif tagger_type == "Transformation-Based Tagger":
                output = brill_tagger(tokens)

            else:
                output = maxent_tagger(tokens)

            st.success("✅ PoS Tagging Completed")
            st.table([{"Word": w, "PoS Tag": t} for w, t in output])

        except Exception as e:
            st.error(f"❌ Error occurred: {e}")

st.markdown(
    """
    <style>
    /* Main app text */
    html, body, [class*="css"]  {
        font-size: 14px;
    }

    /* Title */
    h1 {
        font-size: 28px;
    }

    /* Subheadings */
    h2 {
        font-size: 20px;
    }

    h3 {
        font-size: 16px;
    }

    /* Table text */
    .stTable td, .stTable th {
        font-size: 13px;
    }

    /* Selectbox & input text */
    .stTextInput, .stTextArea, .stSelectbox {
        font-size: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ---------------- FOOTER ----------------
st.markdown("---")