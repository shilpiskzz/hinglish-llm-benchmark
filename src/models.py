"""Model wrappers. Every model exposes .predict(texts, labels) -> list of labels.

LABELS are always one of: "positive", "negative", "neutral".
"""
import re

import numpy as np

LABELS = ["positive", "negative", "neutral"]


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# 1. Lexicon baseline (no download, no training)
# ---------------------------------------------------------------------------
class LexiconBaseline:
    """Counts positive / negative words (English + Romanized Hindi)."""

    name = "lexicon_baseline"

    POS = {
        "good", "great", "awesome", "best", "nice", "superb", "perfect", "love", "happy",
        "beautiful", "cute", "smooth", "fast", "amazing", "fire", "proud", "thank", "thanks",
        "accha", "acchi", "achha", "achhi", "acha", "badhiya", "mast", "maza", "mazaa",
        "pasand", "khush", "zabardast", "kamaal", "jhakaas", "pyaara", "shandar",
    }
    NEG = {
        "bad", "worst", "boring", "disappointed", "dirty", "pathetic", "annoying", "buggy",
        "waste", "slow", "late", "crash", "cancel",
        "bakwas", "bekar", "bura", "ganda", "ghatiya", "faltu", "kharab", "barbaad",
        "gussa", "mehngi", "badtameezi", "loot",
    }
    NEGATORS = {"nahi", "nhi", "na", "not", "no", "never", "bilkul"}

    def predict(self, texts, labels=None):
        preds = []
        for t in texts:
            tokens = re.findall(r"\w+", t.lower())
            score = 0
            for i, tok in enumerate(tokens):
                s = 1 if tok in self.POS else -1 if tok in self.NEG else 0
                # naive negation: a negator within the next 2 tokens flips polarity
                if s and any(w in self.NEGATORS for w in tokens[i + 1:i + 3]):
                    s = -s
                score += s
            preds.append("positive" if score > 0 else "negative" if score < 0 else "neutral")
        return preds


# ---------------------------------------------------------------------------
# 2. Off-the-shelf multilingual sentiment model (zero-shot transfer)
# ---------------------------------------------------------------------------
class XLMRSentiment:
    name = "xlmr_sentiment"
    model_id = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

    def predict(self, texts, labels=None):
        from transformers import pipeline
        clf = pipeline("sentiment-analysis", model=self.model_id, device=_device())
        out = clf(list(texts), batch_size=16, truncation=True)
        return [o["label"].lower() for o in out]


# ---------------------------------------------------------------------------
# 3. Encoder models (MuRIL, IndicBERT): frozen embeddings + linear probe
#    Low compute: the encoder is NOT fine-tuned, only a logistic regression
#    is trained, using 5-fold cross-validation so every example is a test item once.
# ---------------------------------------------------------------------------
class EncoderProbe:
    def __init__(self, name, model_id):
        self.name = name
        self.model_id = model_id

    def _embed(self, texts):
        import torch
        from transformers import AutoModel, AutoTokenizer
        dev = _device()
        tok = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModel.from_pretrained(self.model_id).to(dev).eval()
        vecs = []
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                batch = tok(list(texts[i:i + 16]), padding=True, truncation=True,
                            max_length=64, return_tensors="pt").to(dev)
                hidden = model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).float()
                vecs.append(((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy())  # mean pool
        return np.vstack(vecs)

    def predict(self, texts, labels):
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        X = self._embed(texts)
        clf = LogisticRegression(max_iter=2000, C=1.0)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        return list(cross_val_predict(clf, X, list(labels), cv=cv))


# ---------------------------------------------------------------------------
# 4. Instruction-tuned LLM, zero-shot prompting.
#    Instead of free generation we score each label word and pick the most
#    likely one, so the output is always a valid label.
# ---------------------------------------------------------------------------
class InstructLLM:
    PROMPT = (
        "Classify the sentiment of the following Hinglish (Hindi-English code-mixed) "
        "sentence as positive, negative, or neutral.\n\n"
        "Sentence: {text}\n\nAnswer with one word: positive, negative, or neutral."
    )

    def __init__(self, name, model_id):
        self.name = name
        self.model_id = model_id

    def predict(self, texts, labels=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dev = _device()
        tok = AutoTokenizer.from_pretrained(self.model_id)
        dtype = torch.float16 if dev == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=dtype).to(dev).eval()

        preds = []
        for t in texts:
            msgs = [{"role": "user", "content": self.PROMPT.format(text=t)}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            p_ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
            scores = {}
            for lab in LABELS:
                l_ids = tok(lab, return_tensors="pt", add_special_tokens=False).input_ids
                ids = torch.cat([p_ids, l_ids], dim=1).to(dev)
                with torch.no_grad():
                    logp = torch.log_softmax(model(ids).logits[0, :-1].float(), -1)
                n = l_ids.shape[1]
                targets = ids[0, -n:]
                scores[lab] = logp[-n:].gather(1, targets.unsqueeze(1)).sum().item()
            preds.append(max(scores, key=scores.get))
        return preds


def get_models():
    """All available models, keyed by short name."""
    return {
        "lexicon": LexiconBaseline(),
        "xlmr": XLMRSentiment(),
        "muril": EncoderProbe("muril_probe", "google/muril-base-cased"),
        "indicbert": EncoderProbe("indicbert_v2_probe", "ai4bharat/IndicBERTv2-MLM-only"),
        "qwen": InstructLLM("qwen2.5_1.5b_instruct", "Qwen/Qwen2.5-1.5B-Instruct"),
    }
