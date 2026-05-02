"""
ReCEval Artifact Runner
========================
Runs the full ReCEval 5-metric evaluation on MASEF artifact fact trees.

This script:
  1. Loads the JSONL trees from evaluation_output/<run_id>/receval_trees/
  2. Loads ReCEval models (DeBERTa, GPT-2-XL, T5-large PVI)
  3. Evaluates each tree with all 5 metrics
  4. Saves per-agent + global results to evaluation_output/<run_id>/receval.json

Usage:
    python -m layers.artifact.receval.run_receval_artifact --run-id research_team
    python -m layers.artifact.receval.run_receval_artifact --run-id research_team --metrics entail contradict
"""

import json
import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import numpy as np


# ──────────────────────────────────────────────────────────────────────────
#  Ensure NLTK Resources
# ──────────────────────────────────────────────────────────────────────────

def _ensure_nltk_resources():
    import nltk
    try:
        nltk.data.find("tokenizers/punkt_tab")
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        print("  [INFO] Downloading required NLTK datasets...")
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)
        nltk.download("averaged_perceptron_tagger", quiet=True)
        nltk.download("averaged_perceptron_tagger_eng", quiet=True)

_ensure_nltk_resources()


# ──────────────────────────────────────────────────────────────────────────
#  Path resolution
# ──────────────────────────────────────────────────────────────────────────

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_EVAL_ROOT = _ROOT / "evaluation_output"


def resolve_run_paths(run_id):
    """Resolve input/output paths from a run_id."""
    run_dir = DEFAULT_EVAL_ROOT / run_id
    return {
        "run_dir": run_dir,
        "input": run_dir / "receval_trees" / "artifact_facts.jsonl",
        "output": run_dir / "receval.json",
    }


# ──────────────────────────────────────────────────────────────────────────
#  Lazy model loading  (avoids crashing if models aren't available)
# ──────────────────────────────────────────────────────────────────────────


# ──────────────────────────────────────────────────────────────────────────
#  PVI model auto-download from Google Drive
# ──────────────────────────────────────────────────────────────────────────

_RECEVAL_DIR = Path(__file__).resolve().parent
PVI_MODELS_DIR = _RECEVAL_DIR / "pvi_models"

# Google Drive file IDs for the PVI model zips
_GDRIVE_INP_ID = "18y6J0l0b-NtlgAc77JghYRRBybqiEAvi"
_GDRIVE_NOINP_ID = "1ChxpA-C7tEIhPgMG3rVBneCU65SnB0Qv"
_GDRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1qhWKqEAFAoIar3ydSUtMoh2YyYctutG6"


def _find_model_dir(extract_root):
    """Find the directory containing the actual model files (config.json + weights)."""
    for root, dirs, files in os.walk(extract_root):
        fnames = [f.lower() for f in files]
        if "config.json" in fnames and any("model" in f for f in fnames):
            return root
    # Fallback: look for any directory with .bin or .safetensors
    for root, dirs, files in os.walk(extract_root):
        if any(f.endswith((".bin", ".safetensors")) for f in files):
            return root
    return None


def ensure_pvi_models(models_dir=None):
    """Check if PVI models exist locally; download from Google Drive if not.

    This replicates the notebook workflow:
      1. gdown to download the two zip files from Google Drive
      2. Extract each zip
      3. Find the model directory inside the extracted archive
      4. Copy model files to the final location
      5. Clean up temp files

    Args:
        models_dir: Override directory for PVI models. Defaults to
                     ``<receval_package>/pvi_models/``.

    Returns:
        Tuple of (inp_models_dir, noinp_models_dir) as Path objects.
    """
    import shutil
    import zipfile
    import glob

    models_dir = Path(models_dir) if models_dir else PVI_MODELS_DIR
    inp_dir = models_dir / "inp_models"
    noinp_dir = models_dir / "noinp_models"

    # ── Check if models already exist ──
    inp_ok = (inp_dir / "config.json").exists()
    noinp_ok = (noinp_dir / "config.json").exists()

    if inp_ok and noinp_ok:
        n_inp = len(list(inp_dir.iterdir()))
        n_noinp = len(list(noinp_dir.iterdir()))
        print(f"  ✅ PVI models already present  "
              f"(inp_models: {n_inp} files, noinp_models: {n_noinp} files)")
        return inp_dir, noinp_dir

    # ── Models missing — download from Google Drive ──
    print("  ⬇️  PVI models not found. Downloading from Google Drive...")
    try:
        import gdown
    except ImportError:
        print("  [INFO] Installing gdown...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown"])
        import gdown

    models_dir.mkdir(parents=True, exist_ok=True)
    tmp_download = models_dir / "_tmp_download"
    tmp_extract_inp = models_dir / "_tmp_extract_inp"
    tmp_extract_noinp = models_dir / "_tmp_extract_noinp"

    try:
        # Download zip files using gdown folder download
        print(f"  Downloading from: {_GDRIVE_FOLDER_URL}")
        gdown.download_folder(
            url=_GDRIVE_FOLDER_URL,
            output=str(tmp_download),
            quiet=False,
            remaining_ok=True,
        )

        # Find the downloaded zips
        inp_zips = glob.glob(str(tmp_download / "**" / "intra-inp*"), recursive=True)
        noinp_zips = glob.glob(str(tmp_download / "**" / "intra-noinp*"), recursive=True)

        if not inp_zips:
            # Fallback: download individual files by ID
            print("  Folder download didn't find expected files. Trying direct download...")
            inp_zip_path = str(tmp_download / "intra-inp-models.zip")
            noinp_zip_path = str(tmp_download / "intra-noinp-models.zip")
            tmp_download.mkdir(parents=True, exist_ok=True)
            gdown.download(id=_GDRIVE_INP_ID, output=inp_zip_path, quiet=False)
            gdown.download(id=_GDRIVE_NOINP_ID, output=noinp_zip_path, quiet=False)
            inp_zips = [inp_zip_path]
            noinp_zips = [noinp_zip_path]

        # Extract inp models
        if inp_zips and not inp_ok:
            print(f"  Extracting {os.path.basename(inp_zips[0])}...")
            with zipfile.ZipFile(inp_zips[0], "r") as z:
                z.extractall(str(tmp_extract_inp))
            src = _find_model_dir(str(tmp_extract_inp))
            if src:
                if inp_dir.exists():
                    shutil.rmtree(inp_dir)
                shutil.copytree(src, str(inp_dir))
                print(f"  ✅ inp_models: {len(list(inp_dir.iterdir()))} files")
            else:
                print("  ❌ Could not find model files in inp extract")

        # Extract noinp models
        if noinp_zips and not noinp_ok:
            print(f"  Extracting {os.path.basename(noinp_zips[0])}...")
            with zipfile.ZipFile(noinp_zips[0], "r") as z:
                z.extractall(str(tmp_extract_noinp))
            src = _find_model_dir(str(tmp_extract_noinp))
            if src:
                if noinp_dir.exists():
                    shutil.rmtree(noinp_dir)
                shutil.copytree(src, str(noinp_dir))
                print(f"  ✅ noinp_models: {len(list(noinp_dir.iterdir()))} files")
            else:
                print("  ❌ Could not find model files in noinp extract")

    finally:
        # Clean up temp files regardless of success/failure
        for tmp in [tmp_download, tmp_extract_inp, tmp_extract_noinp]:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
        print("  ✅ Temp files cleaned up")

    # Final verification
    inp_ok = (inp_dir / "config.json").exists()
    noinp_ok = (noinp_dir / "config.json").exists()
    if not inp_ok or not noinp_ok:
        missing = []
        if not inp_ok:
            missing.append("inp_models")
        if not noinp_ok:
            missing.append("noinp_models")
        raise RuntimeError(
            f"PVI model download failed. Missing: {', '.join(missing)}. "
            f"Manually download from {_GDRIVE_FOLDER_URL} and extract to {models_dir}"
        )

    return inp_dir, noinp_dir


class ModelManager:
    """Lazy-loading manager for all ReCEval models."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._srl = None
        self._ent_model = None
        self._ent_tokenizer = None
        self._inp_model = None
        self._inp_tokenizer = None
        self._noinp_model = None
        self._noinp_tokenizer = None
        self._ll_model = None
        self._ll_tokenizer = None
        self._ig_model = None
        self._ig_tokenizer = None

    @property
    def srl_predictor(self):
        if self._srl is None:
            try:
                print("  Loading AllenNLP SRL predictor...")
                from allennlp.predictors.predictor import Predictor
                import allennlp_models.tagging
                self._srl = Predictor.from_path(
                    "https://storage.googleapis.com/allennlp-public-models/"
                    "structured-prediction-srl-bert.2020.12.15.tar.gz"
                )
            except (ImportError, Exception) as e:
                print(f"  [WARN] AllenNLP not available ({e}). Using clause splitter.")
                self._srl = "FALLBACK"
        return self._srl

    @property
    def ent_model(self):
        if self._ent_model is None:
            print("  Loading DeBERTa-v3-large NLI model...")
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            name = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
            self._ent_tokenizer = AutoTokenizer.from_pretrained(name)
            self._ent_model = AutoModelForSequenceClassification.from_pretrained(name).to(self.device)
        return self._ent_model

    @property
    def ent_tokenizer(self):
        _ = self.ent_model  # trigger loading
        return self._ent_tokenizer

    def load_pvi_models(self, inp_dir=None, noinp_dir=None):
        """Load PVI T5 models. Auto-downloads from Google Drive if not present."""
        if self._inp_model is None:
            # Ensure models exist (download if needed)
            default_inp, default_noinp = ensure_pvi_models()
            inp_dir = inp_dir or str(default_inp)
            noinp_dir = noinp_dir or str(default_noinp)

            print("  Loading PVI T5 models...")
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            self._inp_tokenizer = AutoTokenizer.from_pretrained(inp_dir)
            self._inp_model = AutoModelForSeq2SeqLM.from_pretrained(inp_dir).to(self.device).eval()
            self._noinp_tokenizer = AutoTokenizer.from_pretrained(noinp_dir)
            self._noinp_model = AutoModelForSeq2SeqLM.from_pretrained(noinp_dir).to(self.device).eval()

    def load_infogain_pvi(self, ig_dir=None):
        if self._ig_model is None:
            print("  Loading Info-Gain PVI T5 model...")
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            ig_dir = ig_dir or str(PVI_MODELS_DIR / "infogain_models")
            self._ig_tokenizer = AutoTokenizer.from_pretrained(ig_dir)
            self._ig_model = AutoModelForSeq2SeqLM.from_pretrained(ig_dir).to(self.device).eval()

    def load_gpt2(self):
        if self._ll_model is None:
            print("  Loading GPT-2-XL for info-gain...")
            from transformers import AutoTokenizer, AutoModelForCausalLM
            self._ll_tokenizer = AutoTokenizer.from_pretrained("gpt2")
            self._ll_model = AutoModelForCausalLM.from_pretrained("gpt2-xl").to(self.device).eval()
            self._ll_tokenizer.padding_side = "left"
            self._ll_tokenizer.pad_token = self._ll_tokenizer.eos_token
            self._ll_model.config.pad_token_id = self._ll_model.config.eos_token_id


# ──────────────────────────────────────────────────────────────────────────
#  Core metric functions (adapted from evaluate_receval.py)
# ──────────────────────────────────────────────────────────────────────────

def obtain_entailment_score(models, premise, hypothesis):
    inp = models.ent_tokenizer(premise, hypothesis, truncation=True, return_tensors="pt").to(models.device)
    with torch.no_grad():
        output = models.ent_model(inp["input_ids"])
    pred = torch.softmax(output["logits"][0], -1).tolist()
    return pred[0]  # entailment probability


def obtain_contradiction_prob(models, premise, hypothesis):
    inp = models.ent_tokenizer(premise, hypothesis, truncation=True, return_tensors="pt").to(models.device)
    with torch.no_grad():
        output = models.ent_model(inp["input_ids"])
    pred = torch.softmax(output["logits"][0], -1).tolist()
    return pred[2]  # contradiction probability


def entailment_score(models, premise_units, conc_units):
    if premise_units:
        premise = " and ".join(premise_units)
        hypothesis = " and ".join(conc_units)
        return obtain_entailment_score(models, premise, hypothesis)
    return 1.0


def contradiction_score(models, context_sents, conc_units):
    hypothesis = " and ".join(conc_units)
    scores = []
    for premise in context_sents:
        scores.append(obtain_contradiction_prob(models, premise, hypothesis))
    if scores:
        return 1.0 - max(scores)
    return 1.0


def pvi_score(models, premise_units, conc_units):
    """Compute Pointwise V-Information score using trained T5 PVI models.

    PVI = log P(conclusion | premises) - log P(conclusion | no input)
    Positive PVI means the premises provide useful information for the conclusion.
    """
    import torch.nn.functional as F

    max_input_length = 512
    max_target_length = 64
    padding = "max_length"
    pad_token = '<pad>'
    prefix = 'Generate entailed sentence: '

    # Build input text
    parent_text = " & ".join(premise_units) + ' ->'
    child_text = " " + conc_units[0]  # assume one conclusion unit

    # Tokenize for inp_model (with premises)
    inp_input = prefix + parent_text
    inp_enc = models._inp_tokenizer(
        inp_input, max_length=max_input_length, padding=padding,
        truncation=True, return_tensors="pt"
    )
    target_with_pad = pad_token + child_text
    # Tokenize targets directly (as_target_tokenizer removed in transformers>=4.30)
    inp_labels = models._inp_tokenizer(
        text_target=target_with_pad, max_length=max_target_length, padding=padding,
        truncation=True, return_tensors="pt"
    )
    inp_enc["decoder_input_ids"] = inp_labels["input_ids"]
    inp_enc["decoder_attention_mask"] = inp_labels["attention_mask"]

    # Tokenize for noinp_model (no premises)
    noinp_input = prefix + 'None ->'
    noinp_enc = models._noinp_tokenizer(
        noinp_input, max_length=max_input_length, padding=padding,
        truncation=True, return_tensors="pt"
    )
    noinp_labels = models._noinp_tokenizer(
        text_target=target_with_pad, max_length=max_target_length, padding=padding,
        truncation=True, return_tensors="pt"
    )
    noinp_enc["decoder_input_ids"] = noinp_labels["input_ids"]
    noinp_enc["decoder_attention_mask"] = noinp_labels["attention_mask"]

    # Forward pass — inp model
    with torch.no_grad():
        inp_logits = models._inp_model(
            input_ids=inp_enc['input_ids'].to(models.device),
            attention_mask=inp_enc['attention_mask'].to(models.device),
            decoder_input_ids=inp_enc['decoder_input_ids'].to(models.device),
            decoder_attention_mask=inp_enc['decoder_attention_mask'].to(models.device)
        ).logits
        noinp_logits = models._noinp_model(
            input_ids=noinp_enc['input_ids'].to(models.device),
            attention_mask=noinp_enc['attention_mask'].to(models.device),
            decoder_input_ids=noinp_enc['decoder_input_ids'].to(models.device),
            decoder_attention_mask=noinp_enc['decoder_attention_mask'].to(models.device)
        ).logits

    # Compute log probabilities
    inp_logprobs = torch.log(torch.softmax(inp_logits, dim=-1))
    noinp_logprobs = torch.log(torch.softmax(noinp_logits, dim=-1))

    # Get label token ids for the target
    label_ids = models._inp_tokenizer(child_text, max_length=max_target_length).input_ids
    label_ids = label_ids[:-1]  # remove EOS
    if not label_ids:
        return 0.0

    vocab = inp_logprobs.shape[-1]
    loc = F.one_hot(torch.tensor(label_ids), num_classes=vocab).numpy().astype(bool)

    inp_row = inp_logprobs[0, :len(label_ids), :].detach().cpu().numpy()
    noinp_row = noinp_logprobs[0, :len(label_ids), :].detach().cpu().numpy()

    min_len = min(len(label_ids), inp_row.shape[0], noinp_row.shape[0], loc.shape[0])
    if min_len == 0:
        return 0.0

    inp_val = np.sum(inp_row[:min_len], where=loc[:min_len]) / min_len
    noinp_val = np.sum(noinp_row[:min_len], where=loc[:min_len]) / min_len

    return float(inp_val - noinp_val)


def info_gain_score_gpt2(models, prev_steps, current_step, conc_units, target):
    import torch.nn.functional as F
    target_text = " " + target
    inp_text = " " + " ".join(prev_steps + [current_step]) + " Therefore," + target_text
    if prev_steps:
        ref_text = " " + " ".join(prev_steps) + " Therefore," + target_text
    else:
        ref_text = " Therefore," + target_text

    labels = models._ll_tokenizer(target_text).input_ids
    inp_ids = models._ll_tokenizer(inp_text, return_tensors="pt").input_ids.to(models.device)
    ref_ids = models._ll_tokenizer(ref_text, return_tensors="pt").input_ids.to(models.device)

    with torch.no_grad():
        inp_logits = models._ll_model(input_ids=inp_ids).logits.detach().cpu()
        ref_logits = models._ll_model(input_ids=ref_ids).logits.detach().cpu()

    inp_lp = torch.log(torch.softmax(inp_logits, dim=-1))
    ref_lp = torch.log(torch.softmax(ref_logits, dim=-1))

    vocab = inp_lp.shape[-1]
    label_oh = torch.nn.functional.one_hot(torch.tensor(labels), num_classes=vocab).numpy().astype(bool)

    inp_slice = inp_lp[0, -len(labels) - 1:-1, :].numpy()
    ref_slice = ref_lp[0, -len(labels) - 1:-1, :].numpy()

    # Handle size mismatch
    min_len = min(len(labels), inp_slice.shape[0], ref_slice.shape[0], label_oh.shape[0])
    if min_len == 0:
        return 0.0

    inp_val = np.sum(inp_slice[:min_len], where=label_oh[:min_len]) / min_len
    ref_val = np.sum(ref_slice[:min_len], where=label_oh[:min_len]) / min_len

    return float(inp_val - ref_val)


# ──────────────────────────────────────────────────────────────────────────
#  Phrase extraction: SRL (AllenNLP) or fallback clause splitter
# ──────────────────────────────────────────────────────────────────────────

def get_phrases_simple(sent):
    """Fallback phrase extraction using clause splitting.

    Splits on connectors like ', so ', ' and ', ' because ' etc.
    This replaces AllenNLP SRL when it's not available (e.g., Colab).
    The quality is slightly lower but the metrics still work correctly.
    """
    import re
    sent = sent.strip().rstrip(".")

    # Split on reasoning connectors
    connectors = [', so ', ', therefore ', ', thus ', ', hence ']
    for conn in connectors:
        if conn in sent:
            parts = sent.split(conn, 1)
            premises = parts[0].strip()
            conclusion = parts[1].strip()
            # Further split premises on ' and '
            premise_parts = [p.strip() for p in re.split(r'\s+and\s+', premises) if p.strip()]
            if premise_parts and conclusion:
                return premise_parts + [conclusion]

    # Split on ' and ' if no reasoning connector
    parts = [p.strip() for p in re.split(r'\s+and\s+', sent) if p.strip()]
    if len(parts) >= 2:
        return parts

    return [sent]


def get_phrases_srl(models, sent):
    """Extract SRL-based phrases from a sentence (RCU extraction)."""
    import nltk
    from nltk import word_tokenize
    from nltk.tokenize.treebank import TreebankWordDetokenizer
    import re
    import string

    def detok(tokens):
        return TreebankWordDetokenizer().detokenize(tokens)

    def verb_mods(desc):
        filtered = []
        mods = re.findall(r"\[ARGM.*?\]", desc)
        for mod in mods:
            phrase = mod.split(": ")[1].rstrip("]")
            vm = ["VB" in k[1] for k in nltk.pos_tag(word_tokenize(phrase))]
            if sum(vm) and len(phrase.split()) > 2:
                filtered.append(phrase)
        return filtered

    def remove_mods(s, mods):
        for mod in mods:
            s = s.replace(mod, "")
            s = re.sub(" +", " ", s).strip(string.punctuation + " ")
        return s

    def extract_frame(tags, words, desc):
        if len(set(tags)) == 1:
            return ""
        tags = [t if "C-ARG" not in t else "O" for t in tags]
        start, end = None, None
        for w in range(len(words)):
            if "B-" in tags[w] and start is None:
                start = w
            if tags[len(words) - w - 1] != "O" and end is None:
                end = len(words) - w - 1
        if end is None:
            end = start
        return detok(words[start : end + 1]).rstrip(".")

    srl_out = models.srl_predictor.predict(sent)
    words = srl_out["words"]
    frames = [s["tags"] for s in srl_out["verbs"]]
    descs = [s["description"] for s in srl_out["verbs"]]
    mod_sent = detok(words).rstrip(".")

    phrases = []
    history = ""
    for frame, desc in zip(frames, descs):
        phrase = extract_frame(frame, words, desc)
        if phrase == mod_sent:
            phrase = remove_mods(phrase, verb_mods(desc))
        phrases.append(phrase)

    phrases.sort(key=lambda s: len(s), reverse=True)
    filtered = []
    for p in phrases:
        if p not in history:
            history += " " + p
            filtered.append(p)

    if filtered:
        filtered.sort(key=lambda s: mod_sent.find(s))
        return filtered
    return [sent.rstrip(".")]


def get_phrases(models, sent):
    """Extract phrases - uses SRL if available, else clause splitting."""
    if models.srl_predictor != "FALLBACK":
        try:
            return get_phrases_srl(models, sent)
        except Exception:
            pass
    return get_phrases_simple(sent)


# ──────────────────────────────────────────────────────────────────────────
#  Tree → reasoning chain text
# ──────────────────────────────────────────────────────────────────────────

def get_reasoning_chain_text(steps, sentences):
    """Convert tree steps+sentences into sequential text (from evaluate_receval.py)."""
    step_texts = []
    covered = []
    for step in steps:
        parent_text = " and ".join(
            [sentences[p] for p in step["parents"] if p not in covered]
        )
        if parent_text:
            text = parent_text + ", so " + sentences[step["child"]] + "."
        else:
            text = "so " + sentences[step["child"]] + "."
        covered.extend(step["parents"])
        covered.append(step["child"])
        step_texts.append(text)
    return step_texts


# ──────────────────────────────────────────────────────────────────────────
#  Main evaluation loop
# ──────────────────────────────────────────────────────────────────────────

def evaluate_tree_entry(entry, models, score_keys, K=0):
    """Evaluate one reasoning tree entry with selected metrics."""
    from nltk import sent_tokenize

    question = entry["question"]
    steps = entry["steps"]["perturbed"]
    sentences = entry["sentences"]["perturbed"]

    input_sents = sent_tokenize(question)
    reasoning_steps = get_reasoning_chain_text(steps, sentences)
    hypothesis = sentences.get("hypothesis", "")

    if not reasoning_steps:
        return None

    ent_scores = []
    pvi_scores = []
    contra_scores = []
    ll_scores = []
    running_conc = []

    for sid, step_text in enumerate(reasoning_steps):
        try:
            units = get_phrases(models, step_text)
        except Exception as e:
            print(f"    [WARN] SRL failed on step {sid}: {e}")
            continue

        premise_units = units[:-1]
        conc_units = [units[-1]]

        # Entailment
        if "entail" in score_keys:
            ctx = premise_units + running_conc[-K:] if K else premise_units + running_conc
            ent_scores.append(entailment_score(models, ctx, conc_units))

        # PVI (Pointwise V-Information)
        if "pvi" in score_keys:
            try:
                pvi_ctx = premise_units + running_conc[-K:] if K else premise_units + running_conc
                pvi_val = pvi_score(models, pvi_ctx if pvi_ctx else ['None'], conc_units)
                pvi_scores.append(pvi_val)
            except Exception as e:
                print(f"    [WARN] PVI failed on step {sid}: {e}")

        # Contradiction
        if "contradict" in score_keys:
            contra_scores.append(
                contradiction_score(models, input_sents + running_conc, conc_units)
            )

        # Log-likelihood info gain
        if "ll-info" in score_keys:
            try:
                ig = info_gain_score_gpt2(
                    models, reasoning_steps[:sid], step_text, conc_units, hypothesis
                )
                ll_scores.append(ig)
            except Exception as e:
                print(f"    [WARN] Info-gain failed on step {sid}: {e}")

        running_conc.extend(conc_units)

    result = {"num_steps": len(reasoning_steps)}

    if ent_scores:
        result["entailment_min"] = round(float(min(ent_scores)), 6)
        result["entailment_mean"] = round(float(np.mean(ent_scores)), 6)
        result["entailment_scores"] = [round(s, 6) for s in ent_scores]
    if pvi_scores:
        result["pvi_min"] = round(float(min(pvi_scores)), 6)
        result["pvi_mean"] = round(float(np.mean(pvi_scores)), 6)
        result["pvi_scores"] = [round(s, 6) for s in pvi_scores]
    if contra_scores:
        result["contradiction_min"] = round(float(min(contra_scores)), 6)
        result["contradiction_mean"] = round(float(np.mean(contra_scores)), 6)
        result["contradiction_scores"] = [round(s, 6) for s in contra_scores]
    if ll_scores:
        result["ll_info_min"] = round(float(min(ll_scores)), 6)
        result["ll_info_mean"] = round(float(np.mean(ll_scores)), 6)
        result["ll_info_scores"] = [round(s, 6) for s in ll_scores]

    return result


def run_evaluation(run_id="research_team", *, input_path=None, output_path=None, score_keys=None):
    """Main evaluation pipeline.

    Args:
        run_id: Evaluation output folder name (e.g. 'research_team').
        input_path: Override input JSONL path.
        output_path: Override output JSON path.
        score_keys: List of metrics to compute.
    """
    paths = resolve_run_paths(run_id)
    input_path = str(input_path or paths["input"])
    output_path = str(output_path or paths["output"])
    score_keys = score_keys or ["entail", "pvi", "contradict", "ll-info"]

    print("=" * 60)
    print("  ReCEval Artifact Evaluation")
    print("=" * 60)
    print(f"  Run ID  : {run_id}")
    print(f"  Input   : {input_path}")
    print(f"  Output  : {output_path}")
    print(f"  Metrics : {score_keys}")
    print(f"  Device  : {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print()

    if not os.path.exists(input_path):
        print(f"  [ERROR] Input not found: {input_path}")
        print(f"  Run the adapter first:")
        print(f"  python -m layers.artifact.receval.receval_artifact_adapter --run-id {run_id}")
        return None

    # Load trees
    entries = [json.loads(line) for line in open(input_path, "r")]
    print(f"  Loaded {len(entries)} tree(s)\n")

    # Initialize models
    models = ModelManager()

    print("  Loading models...")
    if "entail" in score_keys or "contradict" in score_keys:
        _ = models.ent_model  # force load
    if "pvi" in score_keys:
        models.load_pvi_models()
    if "ll-info" in score_keys:
        models.load_gpt2()
    print("  Models ready.\n")

    # Evaluate each tree
    results = {
        "domain_trees": {},
        "meta_trees": {},
        "step_trees": {},
        "global_pipeline": None,
    }
    all_results = []

    for i, entry in enumerate(entries):
        agent = entry.get("agent", f"tree_{i}")
        tree_type = entry.get("tree_type", "unknown")
        n_steps = len(entry.get("steps", {}).get("perturbed", []))
        label = f"{agent}/{tree_type}"
        print(f"  [{i + 1}/{len(entries)}] {label} ({n_steps} steps)...")

        t0 = time.time()
        result = evaluate_tree_entry(entry, models, score_keys)
        elapsed = time.time() - t0

        if result:
            result["agent"] = agent
            result["tree_type"] = tree_type
            result["eval_time_sec"] = round(elapsed, 2)
            all_results.append(result)

            if "global" in tree_type:
                results["global_pipeline"] = result
            elif tree_type == "domain_only":
                results["domain_trees"][agent] = result
            elif tree_type == "meta_reasoning":
                results["meta_trees"][agent] = result
            elif tree_type.startswith("step_"):
                if agent not in results["step_trees"]:
                    results["step_trees"][agent] = []
                results["step_trees"][agent].append(result)

            parts = []
            if "entailment_min" in result:
                parts.append(f"Ent={result['entailment_mean']:.4f}")
            if "pvi_min" in result:
                parts.append(f"PVI={result['pvi_mean']:.4f}")
            if "contradiction_min" in result:
                parts.append(f"Con={result['contradiction_min']:.4f}")
            if "ll_info_min" in result:
                parts.append(f"IG={result['ll_info_mean']:.4f}")
            print(f"           {' | '.join(parts)}  ({elapsed:.1f}s)")

    # Save results
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    output = {
        "evaluation": "receval_artifact",
        "run_id": run_id,
        "source": input_path,
        "timestamp": datetime.now().isoformat(),
        "metrics": score_keys,
        "device": str(models.device),
        "results": results,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved -> {output_path}")
    print("=" * 60)
    return output


# ──────────────────────────────────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run ReCEval on MASEF artifact trees")
    parser.add_argument(
        "--run-id",
        default="research_team",
        help="Evaluation output folder name (default: research_team)",
    )
    parser.add_argument(
        "--metrics", nargs="+",
        default=["entail", "pvi", "contradict", "ll-info"],
        choices=["entail", "pvi", "contradict", "ll-info", "pvi-info"],
        help="Which metrics to compute (default: entail pvi contradict ll-info)",
    )
    args = parser.parse_args()

    run_evaluation(args.run_id, score_keys=args.metrics)


if __name__ == "__main__":
    main()
