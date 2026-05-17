"""
Shared Model Manager
=====================
Handles lazy loading of all evaluation models with explicit VRAM lifecycle
management for running on constrained GPUs (e.g., Colab T4 with 16 GB).

Core models (always available):
  - Embeddings: BAAI/bge-large-en-v1.5 (1024d) by default
  - NLI: cross-encoder/nli-deberta-v3-large by default

ReCEval models (loaded on demand, unloaded after use):
  - PVI: Two fine-tuned T5-large models (inp + noinp)
  - InfoGain: GPT-2-XL

VRAM lifecycle on T4:
  Phase 1 (ROSCOE core):  bge-large + nli-deberta  ~2.5 GB
  Phase 2 (PVI):          bge-large + T5x2          ~6.7 GB
  Phase 3 (InfoGain):     bge-large + GPT-2-XL      ~6.7 GB

This module was previously located at ``layers/artifact/roscoe/models.py``.
That location is now a thin re-export shim for backwards compatibility.
"""

from __future__ import annotations

import gc
import os
import sys

# Reduce CUDA memory fragmentation — must be set before torch initializes CUDA
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from pathlib import Path
from typing import Any, Optional, Tuple

from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sentence_transformers import SentenceTransformer

# Default high-performance models
DEFAULT_SENTENCE_MODEL = "BAAI/bge-large-en-v1.5"
DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-large"

# ---------------------------------------------------------------------------
#  PVI model auto-download from Google Drive
# ---------------------------------------------------------------------------

# Keep the historical default download location alongside the roscoe package
# so previously downloaded weights are still found.
_PVI_DEFAULT_DIR = (
    Path(__file__).resolve().parent.parent.parent
    / "layers" / "artifact" / "roscoe" / "pvi_models"
)
PVI_MODELS_DIR = _PVI_DEFAULT_DIR

_GDRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1qhWKqEAFAoIar3ydSUtMoh2YyYctutG6"
_GDRIVE_INP_ID = "18y6J0l0b-NtlgAc77JghYRRBybqiEAvi"
_GDRIVE_NOINP_ID = "1ChxpA-C7tEIhPgMG3rVBneCU65SnB0Qv"


def _find_model_dir(extract_root: str) -> Optional[str]:
    """Find the directory containing the actual model files (config.json + weights)."""
    for root, _dirs, files in os.walk(extract_root):
        fnames = [f.lower() for f in files]
        if "config.json" in fnames and any("model" in f for f in fnames):
            return root
    for root, _dirs, files in os.walk(extract_root):
        if any(f.endswith((".bin", ".safetensors")) for f in files):
            return root
    return None


def ensure_pvi_models(models_dir: Optional[Path] = None) -> Tuple[Path, Path]:
    """Check if PVI models exist locally; download from Google Drive if not.

    Downloads two fine-tuned T5-large models required for PVI computation:
      - intra-inp (conditioned on premises)
      - intra-noinp (unconditional baseline)

    Returns:
        Tuple of (inp_models_dir, noinp_models_dir) as Path objects.
    """
    import glob
    import shutil
    import zipfile

    models_dir = Path(models_dir) if models_dir else PVI_MODELS_DIR
    inp_dir = models_dir / "inp_models"
    noinp_dir = models_dir / "noinp_models"

    inp_ok = (inp_dir / "config.json").exists()
    noinp_ok = (noinp_dir / "config.json").exists()

    if inp_ok and noinp_ok:
        n_inp = len(list(inp_dir.iterdir()))
        n_noinp = len(list(noinp_dir.iterdir()))
        print(
            f"      [INFO] PVI models already present "
            f"(inp_models: {n_inp} files, noinp_models: {n_noinp} files)"
        )
        return inp_dir, noinp_dir

    print("      [INFO] PVI models not found. Downloading from Google Drive...")
    try:
        import gdown
    except ImportError:
        print("      [INFO] Installing gdown...")
        import subprocess

        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown"])
        import gdown

    models_dir.mkdir(parents=True, exist_ok=True)
    tmp_download = models_dir / "_tmp_download"
    tmp_extract_inp = models_dir / "_tmp_extract_inp"
    tmp_extract_noinp = models_dir / "_tmp_extract_noinp"

    try:
        print(f"      Downloading from: {_GDRIVE_FOLDER_URL}")
        gdown.download_folder(
            url=_GDRIVE_FOLDER_URL,
            output=str(tmp_download),
            quiet=False,
            remaining_ok=True,
        )

        inp_zips = glob.glob(str(tmp_download / "**" / "intra-inp*"), recursive=True)
        noinp_zips = glob.glob(str(tmp_download / "**" / "intra-noinp*"), recursive=True)

        if not inp_zips:
            print("      Folder download didn't find expected files. Trying direct download...")
            inp_zip_path = str(tmp_download / "intra-inp-models.zip")
            noinp_zip_path = str(tmp_download / "intra-noinp-models.zip")
            tmp_download.mkdir(parents=True, exist_ok=True)
            gdown.download(id=_GDRIVE_INP_ID, output=inp_zip_path, quiet=False)
            gdown.download(id=_GDRIVE_NOINP_ID, output=noinp_zip_path, quiet=False)
            inp_zips = [inp_zip_path]
            noinp_zips = [noinp_zip_path]

        if inp_zips and not inp_ok:
            print(f"      Extracting {os.path.basename(inp_zips[0])}...")
            with zipfile.ZipFile(inp_zips[0], "r") as z:
                z.extractall(str(tmp_extract_inp))
            src = _find_model_dir(str(tmp_extract_inp))
            if src:
                if inp_dir.exists():
                    shutil.rmtree(inp_dir)
                shutil.copytree(src, str(inp_dir))
                print(f"      [OK] inp_models: {len(list(inp_dir.iterdir()))} files")
            else:
                print("      [ERROR] Could not find model files in inp extract")

        if noinp_zips and not noinp_ok:
            print(f"      Extracting {os.path.basename(noinp_zips[0])}...")
            with zipfile.ZipFile(noinp_zips[0], "r") as z:
                z.extractall(str(tmp_extract_noinp))
            src = _find_model_dir(str(tmp_extract_noinp))
            if src:
                if noinp_dir.exists():
                    shutil.rmtree(noinp_dir)
                shutil.copytree(src, str(noinp_dir))
                print(f"      [OK] noinp_models: {len(list(noinp_dir.iterdir()))} files")
            else:
                print("      [ERROR] Could not find model files in noinp extract")

    finally:
        for tmp in [tmp_download, tmp_extract_inp, tmp_extract_noinp]:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
        print("      Temp files cleaned up")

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


# ---------------------------------------------------------------------------
#  VRAM helpers
# ---------------------------------------------------------------------------

def _vram_report(label: str = ""):
    """Print current VRAM usage (no-op on CPU)."""
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1e9
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"      [VRAM] {label}: {alloc:.2f} GB allocated, {peak:.2f} GB peak")


def _force_free():
    """Force garbage collection and CUDA cache clearing."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def compute_safe_nli_batch(device: torch.device, default: int = 32) -> int:
    """Return the largest safe NLI batch size for the current GPU.

    DeBERTa-v3-large NLI uses ~0.05 GB per sample at max_length=256.
    We target using at most 40% of *free* VRAM for a single batch.
    """
    if device.type != "cuda":
        return default
    try:
        free, _total = torch.cuda.mem_get_info(device)
        free_gb = free / (1024 ** 3)
        # Each NLI sample ≈ 50 MB (tokenized + attention + logits)
        per_sample_gb = 0.05
        safe = int((free_gb * 0.40) / per_sample_gb)
        safe = max(4, min(safe, 256))  # clamp between 4 and 256
        print(f"      [VRAM] Free: {free_gb:.2f} GB → NLI batch size: {safe}")
        return safe
    except Exception:
        return default


class ModelManager:
    """Manages lazy-loading of models with FP16 support and explicit unload.

    Designed for T4 (16 GB VRAM): models are loaded on demand and can be
    explicitly unloaded to make room for heavier models in subsequent phases.
    """

    def __init__(
        self,
        sentence_model_name: str = DEFAULT_SENTENCE_MODEL,
        nli_model_name: str = DEFAULT_NLI_MODEL,
        device: Optional[str] = None,
        *,
        embedder_fp16: Optional[bool] = None,
        nli_fp16: Optional[bool] = None,
        pvi_inp_dir: Optional[Path] = None,
        pvi_noinp_dir: Optional[Path] = None,
        infogain_model: str = "gpt2-xl",
    ):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.sentence_model_name = sentence_model_name
        self.nli_model_name = nli_model_name
        # Default: FP16 on CUDA, FP32 on CPU
        self._embedder_fp16 = (
            embedder_fp16 if embedder_fp16 is not None else (self.device.type == "cuda")
        )
        self._nli_fp16 = (
            nli_fp16 if nli_fp16 is not None else (self.device.type == "cuda")
        )
        self._pvi_inp_dir = pvi_inp_dir
        self._pvi_noinp_dir = pvi_noinp_dir
        self._infogain_model_name = infogain_model

        # Core models (ROSCOE)
        self._sentence_model = None
        self._nli_model = None
        self._nli_tokenizer = None

        # ReCEval PVI models (T5-large x2)
        self._pvi_inp_model = None
        self._pvi_inp_tokenizer = None
        self._pvi_noinp_model = None
        self._pvi_noinp_tokenizer = None

        # ReCEval InfoGain model (GPT-2-XL)
        self._ig_model = None
        self._ig_tokenizer = None

        print(f"      [INFO] ModelManager initialized on {self.device}")

    # ── Core: Sentence Embeddings ──────────────────────────────────────

    def get_sentence_model(self) -> SentenceTransformer:
        if self._sentence_model is None:
            print(f"      [LOAD] Loading sentence model: {self.sentence_model_name}...")
            self._sentence_model = SentenceTransformer(
                self.sentence_model_name, device=str(self.device)
            )
            if self._embedder_fp16 and self.device.type == "cuda":
                self._sentence_model.half()
            self._sentence_model.eval()
            _vram_report("after sentence model")
        return self._sentence_model

    def unload_sentence_model(self):
        """Explicitly unload sentence model to free VRAM."""
        if self._sentence_model is not None:
            del self._sentence_model
            self._sentence_model = None
            _force_free()
            _vram_report("after unload sentence model")

    # ── Core: NLI ──────────────────────────────────────────────────────

    def get_nli_model(self) -> tuple[Any, Any]:
        if self._nli_model is None:
            print(f"      [LOAD] Loading NLI model: {self.nli_model_name}...")
            self._nli_tokenizer = AutoTokenizer.from_pretrained(self.nli_model_name)

            if self._nli_fp16 and self.device.type == "cuda":
                self._nli_model = AutoModelForSequenceClassification.from_pretrained(
                    self.nli_model_name,
                    dtype=torch.float16,
                ).to(self.device)
            else:
                self._nli_model = AutoModelForSequenceClassification.from_pretrained(
                    self.nli_model_name
                ).to(self.device)

            self._nli_model.eval()
            _vram_report("after NLI model")

        return self._nli_model, self._nli_tokenizer

    def unload_nli(self):
        """Explicitly unload NLI model to free VRAM for ReCEval models."""
        if self._nli_model is not None:
            print("      [UNLOAD] Releasing NLI model for VRAM...")
            del self._nli_model
            del self._nli_tokenizer
            self._nli_model = None
            self._nli_tokenizer = None
            _force_free()
            _vram_report("after unload NLI")

    @property
    def contradiction_idx(self) -> int:
        """Dynamically detect contradiction label index."""
        model, _ = self.get_nli_model()
        label2id = getattr(model.config, "label2id", {})
        label2id_lower = {k.lower(): v for k, v in label2id.items()}
        if "contradiction" in label2id_lower:
            return label2id_lower["contradiction"]
        return 2

    @property
    def entailment_idx(self) -> int:
        """Dynamically detect entailment label index."""
        model, _ = self.get_nli_model()
        label2id = getattr(model.config, "label2id", {})
        label2id_lower = {k.lower(): v for k, v in label2id.items()}
        if "entailment" in label2id_lower:
            return label2id_lower["entailment"]
        return 0

    # ── ReCEval: PVI T5 Models ─────────────────────────────────────────

    def get_pvi_models(self) -> tuple:
        """Lazy-load PVI T5 models. Auto-downloads from Google Drive if missing.

        Returns:
            (inp_model, inp_tokenizer, noinp_model, noinp_tokenizer)
        """
        if self._pvi_inp_model is None:
            from transformers import AutoModelForSeq2SeqLM

            inp_dir, noinp_dir = ensure_pvi_models()
            if self._pvi_inp_dir is not None:
                inp_dir = self._pvi_inp_dir
            if self._pvi_noinp_dir is not None:
                noinp_dir = self._pvi_noinp_dir

            print("      [LOAD] Loading PVI T5 inp model...")
            self._pvi_inp_tokenizer = AutoTokenizer.from_pretrained(str(inp_dir))
            if self.device.type == "cuda":
                self._pvi_inp_model = AutoModelForSeq2SeqLM.from_pretrained(
                    str(inp_dir), torch_dtype=torch.float16
                ).to(self.device).eval()
            else:
                self._pvi_inp_model = AutoModelForSeq2SeqLM.from_pretrained(
                    str(inp_dir)
                ).to(self.device).eval()
            _vram_report("after PVI inp model")

            print("      [LOAD] Loading PVI T5 noinp model...")
            self._pvi_noinp_tokenizer = AutoTokenizer.from_pretrained(str(noinp_dir))
            if self.device.type == "cuda":
                self._pvi_noinp_model = AutoModelForSeq2SeqLM.from_pretrained(
                    str(noinp_dir), torch_dtype=torch.float16
                ).to(self.device).eval()
            else:
                self._pvi_noinp_model = AutoModelForSeq2SeqLM.from_pretrained(
                    str(noinp_dir)
                ).to(self.device).eval()
            _vram_report("after PVI noinp model")

        return (
            self._pvi_inp_model, self._pvi_inp_tokenizer,
            self._pvi_noinp_model, self._pvi_noinp_tokenizer,
        )

    def unload_pvi(self):
        """Explicitly unload PVI models to free VRAM for InfoGain."""
        if self._pvi_inp_model is not None:
            print("      [UNLOAD] Releasing PVI models for VRAM...")
            del self._pvi_inp_model
            del self._pvi_inp_tokenizer
            del self._pvi_noinp_model
            del self._pvi_noinp_tokenizer
            self._pvi_inp_model = None
            self._pvi_inp_tokenizer = None
            self._pvi_noinp_model = None
            self._pvi_noinp_tokenizer = None
            _force_free()
            _vram_report("after unload PVI")

    # ── ReCEval: InfoGain GPT-2-XL ─────────────────────────────────────

    def get_infogain_model(self) -> tuple:
        """Lazy-load GPT-2-XL for information gain computation.

        Returns:
            (model, tokenizer)
        """
        if self._ig_model is None:
            from transformers import AutoModelForCausalLM

            print(f"      [LOAD] Loading {self._infogain_model_name} for info-gain...")
            # The fast GPT2 tokenizer is loaded from the base 'gpt2' repo for
            # speed; weights are loaded from the configured model.
            self._ig_tokenizer = AutoTokenizer.from_pretrained("gpt2")
            if self.device.type == "cuda":
                self._ig_model = AutoModelForCausalLM.from_pretrained(
                    self._infogain_model_name, torch_dtype=torch.float16
                ).to(self.device).eval()
            else:
                self._ig_model = AutoModelForCausalLM.from_pretrained(
                    self._infogain_model_name
                ).to(self.device).eval()

            self._ig_tokenizer.padding_side = "left"
            self._ig_tokenizer.pad_token = self._ig_tokenizer.eos_token
            self._ig_model.config.pad_token_id = self._ig_model.config.eos_token_id
            _vram_report(f"after {self._infogain_model_name}")

        return self._ig_model, self._ig_tokenizer

    def unload_infogain(self):
        """Explicitly unload GPT-2-XL to free VRAM."""
        if self._ig_model is not None:
            print(f"      [UNLOAD] Releasing {self._infogain_model_name} for VRAM...")
            del self._ig_model
            del self._ig_tokenizer
            self._ig_model = None
            self._ig_tokenizer = None
            _force_free()
            _vram_report(f"after unload {self._infogain_model_name}")

    # ── Unload everything ──────────────────────────────────────────────

    def unload_all(self):
        """Unload every loaded model. Call at end of pipeline."""
        self.unload_sentence_model()
        self.unload_nli()
        self.unload_pvi()
        self.unload_infogain()