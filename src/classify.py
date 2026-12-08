"""Glue: retrieve similar examples -> build prompt -> call LLM -> parse labels, for a list of posts."""
from collections import Counter

from src.llm import call_llm
from src.prompts import build_messages, parse_labels

RETRY_NOTE = ('Your previous answer was not usable. Reply with JSON only, e.g. '
              '{"labels": ["Tone > Glow"]}, using labels copied exactly from the taxonomy.')


def classify(text, retriever=None, k=5, model="llama-3.3-70b-versatile", provider="groq"):
    """Labels for one post, plus a status: 'ok', 'retried' or 'fallback'."""
    examples = retriever.search(text, k) if (retriever is not None and k) else []
    messages = build_messages(text, examples)
    raw = call_llm(messages, model=model, provider=provider)
    labels, ok = parse_labels(raw)
    if ok and labels:
        return labels, "ok"

    # One retry, showing the model its bad answer.
    messages += [{"role": "assistant", "content": raw}, {"role": "user", "content": RETRY_NOTE}]
    labels, ok = parse_labels(call_llm(messages, model=model, provider=provider))
    if ok and labels:
        return labels, "retried"

    # Last resort: the most common label among the retrieved neighbours.
    votes = Counter(l for ex in examples for l in ex["labels"])
    return ([votes.most_common(1)[0][0]] if votes else []), "fallback"


def classify_many(texts, retriever=None, k=5, model="llama-3.3-70b-versatile", provider="groq"):
    """Classify a list of posts. Returns (predictions, status counts)."""
    preds, status = [], Counter()
    for i, text in enumerate(texts, 1):
        labels, s = classify(text, retriever, k, model, provider)
        preds.append(labels)
        status[s] += 1
        if i % 10 == 0 or i == len(texts):
            print(f"{i}/{len(texts)} done  {dict(status)}")
    return preds, status
