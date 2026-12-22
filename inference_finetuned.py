import os
from functools import lru_cache
from transformers import pipeline


MODEL_NAME = "results/roberta_finetuned_small"
FALLBACK_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"

VALID = {"negative", "neutral", "positive"}


def has_finetuned_weights():
    return os.path.exists(os.path.join(MODEL_NAME, "model.safetensors")) or \
           os.path.exists(os.path.join(MODEL_NAME, "pytorch_model.bin"))


@lru_cache(maxsize=1)
def get_pipe():
    """
    Load the fine-tuned Transformer once and reuse it.
    If fine-tuned weights were not saved to disk, fall back to the pre-trained model.
    """
    if has_finetuned_weights():
        return pipeline(
            "sentiment-analysis",
            model=MODEL_NAME,
            tokenizer=MODEL_NAME,
            top_k=None,
            truncation=True,
            max_length=512,
        )
    return pipeline(
        "sentiment-analysis",
        model=FALLBACK_MODEL,
        tokenizer=FALLBACK_MODEL,
        top_k=None,
        truncation=True,
        max_length=512,
    )


def _scores(raw):
    """
    Convert Transformer output into:
    {
        "negative": probability,
        "neutral": probability,
        "positive": probability
    }
    """

    # Different Transformers versions can return
    # list or list-of-lists.
    if raw and isinstance(raw[0], list):
        raw = raw[0]

    return {
        r["label"].strip().lower(): float(r["score"])
        for r in raw
    }


def _pack(scores):
    """
    Select the class having the highest probability.
    """

    label = max(scores, key=scores.get)

    return {
        "sentiment": label,
        "confidence": scores[label],
        "scores": scores,
    }


def predict(text: str):
    """
    Predict sentiment for one text using the fine-tuned model.
    """

    raw = get_pipe()(text)

    return _pack(_scores(raw))


def predict_batch(texts, batch_size: int = 16):
    """
    Predict sentiment for multiple texts using the fine-tuned model.
    """

    outputs = get_pipe()(list(texts), batch_size=batch_size)

    return [_pack(_scores(output)) for output in outputs]
