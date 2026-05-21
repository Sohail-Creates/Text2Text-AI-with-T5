"""
app.py
------
Text2Text-AI-with-T5 - Streamlit web interface.

Run:
    streamlit run app.py
"""

import streamlit as st
from model import load_model, summarize, translate, word_count

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title = "Text2Text-AI with T5",
    layout     = "centered",
)

st.markdown("""
<style>
    .title    { font-size:2rem; font-weight:700; color:#0f172a; }
    .sub      { font-size:0.95rem; color:#64748b; margin-bottom:1.5rem; }
    .label    { font-size:0.78rem; font-weight:600; color:#475569;
                text-transform:uppercase; letter-spacing:.05em; }
    .out-box  { background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px;
                padding:16px; font-size:0.95rem; line-height:1.7; color:#0f172a; }
    .stat     { background:#eff6ff; border-radius:6px; padding:8px 14px;
                font-size:0.83rem; color:#1d4ed8; margin-top:8px; display:inline-block; }
    .info-bar { background:#f1f5f9; border-left:3px solid #6366f1; border-radius:4px;
                padding:10px 14px; font-size:0.83rem; color:#334155; margin-bottom:16px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown("<div class='title'>Text2Text-AI with T5</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='sub'>One T5-small model. Two tasks: Summarization and Translation. "
    "Powered by Hugging Face Transformers.</div>",
    unsafe_allow_html=True,
)

# T5 vs BERT callout
with st.expander("T5 vs BERT - what is the difference?"):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**BERT** (Encoder only)")
        st.markdown("""
        - Reads text and builds rich representations
        - Best for: classification, QA, named entity recognition
        - Cannot generate new text
        - Input: text -> Output: labels or scores
        """)
    with col2:
        st.markdown("**T5** (Encoder-Decoder)")
        st.markdown("""
        - Reads text and generates new text
        - Best for: summarization, translation, question answering
        - Every task framed as text-to-text
        - Input: prefixed text -> Output: generated text
        """)

st.markdown("---")

# ---------------------------------------------------------------------------
# Load model (cached)
# ---------------------------------------------------------------------------

with st.spinner("Loading T5-small model... (first run only, downloads ~240 MB)"):
    tokenizer, model = load_model()

st.success("Model ready.")

# ---------------------------------------------------------------------------
# Task selector
# ---------------------------------------------------------------------------

st.markdown("<div class='label'>Select Task</div>", unsafe_allow_html=True)
task = st.radio("", ["Summarization", "Translation"], horizontal=True, label_visibility="collapsed")

st.markdown("---")

# ---------------------------------------------------------------------------
# Summarization
# ---------------------------------------------------------------------------

if task == "Summarization":
    st.markdown("<div class='label'>Input Text</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='info-bar'>T5 prefix used: <code>summarize: your text here</code></div>",
        unsafe_allow_html=True,
    )

    default_text = (
        "Artificial intelligence is rapidly transforming every sector of the global economy. "
        "From healthcare, where AI systems now help doctors detect cancer earlier than ever before, "
        "to transportation, where self-driving vehicles are being tested on real roads. "
        "In education, personalized learning platforms adapt lessons to each student's pace. "
        "In finance, AI-powered fraud detection systems protect millions of transactions daily. "
        "Despite the enormous potential, experts warn that without proper governance and regulation, "
        "AI could also amplify existing inequalities and create new risks including job displacement "
        "and privacy violations. Researchers stress the importance of developing AI responsibly, "
        "ensuring transparency, fairness, and accountability in every system that affects human lives."
    )

    user_text = st.text_area(
        "Paste your article, notes, or any paragraph here",
        value   = default_text,
        height  = 180,
        label_visibility = "collapsed",
    )

    max_tokens = st.slider("Max summary length (tokens)", 50, 250, 130, 10)

    if st.button("Generate Summary", type="primary", use_container_width=True):
        if user_text.strip():
            with st.spinner("Summarizing..."):
                result = summarize(user_text, tokenizer, model, max_new_tokens=max_tokens)

            st.markdown("<div class='label'>Summary</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='out-box'>{result}</div>", unsafe_allow_html=True)

            wc_in  = word_count(user_text)
            wc_out = word_count(result)
            reduction = round((1 - wc_out / wc_in) * 100) if wc_in else 0

            st.markdown(
                f"<div class='stat'>Input: {wc_in} words &nbsp;|&nbsp; "
                f"Output: {wc_out} words &nbsp;|&nbsp; "
                f"Reduction: {reduction}%</div>",
                unsafe_allow_html=True,
            )
        else:
            st.warning("Please enter some text to summarize.")

# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------

else:
    st.markdown("<div class='label'>Input Text (English)</div>", unsafe_allow_html=True)

    lang = st.selectbox("Translate to", ["French", "German", "Romanian"])
    st.markdown(
        f"<div class='info-bar'>T5 prefix used: <code>translate English to {lang}: your text here</code></div>",
        unsafe_allow_html=True,
    )

    default_translation = "Artificial intelligence is changing the world in ways we never imagined before."
    user_text = st.text_area(
        "Enter English text to translate",
        value   = default_translation,
        height  = 120,
        label_visibility = "collapsed",
    )

    if st.button("Translate", type="primary", use_container_width=True):
        if user_text.strip():
            with st.spinner(f"Translating to {lang}..."):
                result = translate(user_text, lang, tokenizer, model)

            st.markdown(f"<div class='label'>Translation ({lang})</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='out-box'>{result}</div>", unsafe_allow_html=True)
        else:
            st.warning("Please enter some text to translate.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown("---")
st.markdown(
    "<div style='font-size:0.78rem; color:#94a3b8; text-align:center;'>"
    "Text2Text-AI with T5 &nbsp;|&nbsp; Model: t5-small &nbsp;|&nbsp; "
    "Hugging Face Transformers &nbsp;|&nbsp; NLP Lab Project"
    "</div>",
    unsafe_allow_html=True,
)