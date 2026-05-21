"""
model.py
--------
T5 inference engine for Text2Text-AI.

Handles:
    - Model and tokenizer loading (cached after first load)
    - Text summarization
    - Text translation (English to French, German, Romanian)

T5 works by framing every task as text-to-text:
    Summarization  -> prefix: "summarize: <text>"
    Translation    -> prefix: "translate English to French: <text>"

The same model handles both tasks. Only the prefix changes.
"""

from transformers import T5ForConditionalGeneration, T5Tokenizer
import streamlit as st


MODEL_NAME = "t5-small"

TRANSLATION_PREFIXES = {
    "French"  : "translate English to French: ",
    "German"  : "translate English to German: ",
    "Romanian": "translate English to Romanian: ",
}


@st.cache_resource(show_spinner=False)
def load_model():
    """
    Load and cache the T5-small model and tokenizer.
    Cached so it only loads once per session, not on every button click.
    """
    tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
    model     = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model


def _run_inference(prompt, tokenizer, model,
                   min_length=20, max_new_tokens=200, num_beams=4):
    """
    Tokenize the prompt, run beam search decoding, return decoded string.
    """
    inputs = tokenizer(
        prompt,
        return_tensors   = "pt",
        truncation       = True,
        max_length       = 512,
        padding          = False,
    )

    output_ids = model.generate(
        inputs["input_ids"],
        attention_mask   = inputs["attention_mask"],
        min_length       = min_length,
        max_new_tokens   = max_new_tokens,
        num_beams        = num_beams,
        early_stopping   = True,
        no_repeat_ngram_size = 3,
    )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


def summarize(text, tokenizer, model, max_new_tokens=150):
    """
    Generate a concise summary of the input text.

    T5 task prefix: "summarize: <text>"
    """
    text   = text.strip()
    prompt = "summarize: " + text
    return _run_inference(
        prompt, tokenizer, model,
        min_length=20, max_new_tokens=max_new_tokens, num_beams=4,
    )


def translate(text, target_language, tokenizer, model):
    """
    Translate English input text into the selected target language.

    T5 task prefix: "translate English to <Language>: <text>"
    T5-small natively supports: French, German, Romanian.
    """
    text   = text.strip()
    prefix = TRANSLATION_PREFIXES.get(target_language, "translate English to French: ")
    prompt = prefix + text
    return _run_inference(
        prompt, tokenizer, model,
        min_length=5, max_new_tokens=200, num_beams=4,
    )


def word_count(text):
    """Return the number of words in a string."""
    return len(text.split())