"""Build the LLM prompt and turn the model's reply back into a clean list of labels."""
import json
import re

from src.labels import LABEL_DEFINITIONS

SEP = " > "

SYSTEM_PROMPT = """You are an expert annotator of skincare product reviews.
Tag each review with EVERY label from the taxonomy below that the review expresses.

Taxonomy (format "Level 1 > Level 2: meaning"):
{taxonomy}

Rules:
- Use only labels copied exactly from the taxonomy, in the form "Level 1 > Level 2".
- A review usually has 1-3 labels. Include every label that applies, but do not guess.
- Label the topic even when the statement is negative or says there was no effect
  (e.g. "it doesn't give any glow" is still about Glow).
- Follow how the labelled example reviews apply the labels: they show the annotation guidelines.

Respond with JSON only, in this format: {{"labels": ["Level 1 > Level 2", ...]}}"""


def taxonomy_text():
    return "\n".join(f"- {label}: {meaning}" for label, meaning in LABEL_DEFINITIONS.items())


def _user_turn(text):
    return f"Review: {text}"


def _assistant_turn(labels):
    return json.dumps({"labels": sorted(labels)})


def build_messages(text, examples=()):
    """Chat messages for one review. Each retrieved example becomes a user/assistant pair (few-shot)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(taxonomy=taxonomy_text())}]
    for ex in examples:
        messages.append({"role": "user", "content": _user_turn(ex["Post"])})
        messages.append({"role": "assistant", "content": _assistant_turn(ex["labels"])})
    messages.append({"role": "user", "content": _user_turn(text)})
    return messages


# ---------- parsing the reply ----------

def _norm(s):
    return re.sub(r"\s*>\s*", ">", re.sub(r"\s+", " ", s.strip().lower()))

_FULL = {_norm(l): l for l in LABEL_DEFINITIONS}            # "tone>glow" -> "Tone > Glow"
_BY_L2 = {}                                                 # "glow" -> ["Tone > Glow"]
for _l in LABEL_DEFINITIONS:
    _BY_L2.setdefault(_norm(_l.split(SEP)[1]), []).append(_l)


def parse_labels(raw):
    """Return (labels, ok). ok=False if the reply was not valid JSON.
    Labels not in the taxonomy are dropped; a bare Level 2 name is accepted when it has a single parent."""
    match = re.search(r"\{.*\}", raw or "", re.S)
    if not match:
        return [], False
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return [], False
    items = data.get("labels", []) if isinstance(data, dict) else []
    labels = set()
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, str):
            continue
        key = _norm(item)
        if key in _FULL:
            labels.add(_FULL[key])
        else:
            parents = _BY_L2.get(key.split(">")[-1], [])
            if len(parents) == 1:              # e.g. "Glow" -> "Tone > Glow"; "Elasticity" is ambiguous, dropped
                labels.add(parents[0])
    return sorted(labels), True
