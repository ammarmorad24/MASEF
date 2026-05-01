"""
ROSCOE Model Manager
====================
Handles lazy loading of larger, high-performance models from Hugging Face.
- Embeddings: BAAI/bge-large-en-v1.5 (1024d)
- NLI: cross-encoder/nli-deberta-v3-large
"""

import torch
from typing import Optional, Any
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel
from sentence_transformers import SentenceTransformer

# Default high-performance models
DEFAULT_SENTENCE_MODEL = "BAAI/bge-large-en-v1.5"
DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-large"

class ModelManager:
    """Manages lazy-loading of models with FP16 support where possible."""

    def __init__(
        self,
        sentence_model_name: str = DEFAULT_SENTENCE_MODEL,
        nli_model_name: str = DEFAULT_NLI_MODEL,
        device: Optional[str] = None
    ):
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.sentence_model_name = sentence_model_name
        self.nli_model_name = nli_model_name

        self._sentence_model = None
        self._nli_model = None
        self._nli_tokenizer = None

        print(f"      [INFO] ModelManager initialized on {self.device}")

    def get_sentence_model(self) -> SentenceTransformer:
        if self._sentence_model is None:
            print(f"      [LOAD] Loading sentence model: {self.sentence_model_name}...")
            self._sentence_model = SentenceTransformer(self.sentence_model_name, device=str(self.device))
            # Use FP16 for embeddings if on CUDA
            if self.device.type == "cuda":
                self._sentence_model.half()
            self._sentence_model.eval()
        return self._sentence_model

    def get_nli_model(self) -> tuple[Any, Any]:
        if self._nli_model is None:
            print(f"      [LOAD] Loading NLI model: {self.nli_model_name}...")
            self._nli_tokenizer = AutoTokenizer.from_pretrained(self.nli_model_name)
            
            # Load with FP16 on CUDA
            if self.device.type == "cuda":
                self._nli_model = AutoModelForSequenceClassification.from_pretrained(
                    self.nli_model_name, 
                    dtype=torch.float16
                ).to(self.device)
            else:
                self._nli_model = AutoModelForSequenceClassification.from_pretrained(
                    self.nli_model_name
                ).to(self.device)
            
            self._nli_model.eval()
            
        return self._nli_model, self._nli_tokenizer

    @property
    def contradiction_idx(self) -> int:
        """Dynamically detect contradiction label index."""
        model, _ = self.get_nli_model()
        label2id = getattr(model.config, "label2id", {})
        label2id_lower = {k.lower(): v for k, v in label2id.items()}
        # Most cross-encoders use 'contradiction' or 'label_2'
        if "contradiction" in label2id_lower:
            return label2id_lower["contradiction"]
        # Fallback for standard 3-label NLI models
        return 2

    @property
    def entailment_idx(self) -> int:
        """Dynamically detect entailment label index."""
        model, _ = self.get_nli_model()
        label2id = getattr(model.config, "label2id", {})
        label2id_lower = {k.lower(): v for k, v in label2id.items()}
        # Standard labels are entailment, neutral, contradiction
        if "entailment" in label2id_lower:
            return label2id_lower["entailment"]
        # Fallback to index 0 (standard for many models)
        return 0
