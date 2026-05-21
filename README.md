# Text2Text-AI-with-T5

NLP mini project demonstrating the T5 (Text-to-Text Transfer Transformer) model performing multiple generation tasks through a single unified framework.

## Tasks supported

- **Text Summarization** - paste any article or paragraph, get a concise summary
- **Text Translation** - translate English to French, German, or Romanian

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Run with Docker

```bash
docker build -t text2text-ai .
docker run -p 8501:8501 text2text-ai
```

Then open http://localhost:8501

## How T5 works

T5 frames every NLP task as text-to-text by adding a task prefix:

| Task | Prompt sent to T5 |
|---|---|
| Summarization | `summarize: your text here` |
| Translate to French | `translate English to French: your text here` |
| Translate to German | `translate English to German: your text here` |

The same t5-small model handles all tasks. Only the prefix changes.

## T5 vs BERT

| | BERT | T5 |
|---|---|---|
| Architecture | Encoder only | Encoder + Decoder |
| Output | Labels / embeddings | Generated text |
| Use case | Classification, QA | Summarization, translation |

## Stack

Python, Hugging Face Transformers, PyTorch, Streamlit