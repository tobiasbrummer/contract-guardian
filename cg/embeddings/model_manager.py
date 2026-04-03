"""Central model loading and memory management for Contract Guardian."""

from __future__ import annotations

import os
import gc
import logging
import time
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cg.models.config import Settings

logger = logging.getLogger(__name__)

#os.environ["HF_HUB_OFFLINE"] = "1"

class ModelType(str, Enum):
    DENSE = "dense"
    SPARSE = "sparse"
    NLI = "nli"
    SPACY = "spacy"
    STANZA = "stanza"
    SENTENCES = "sentences"
    GLINER = "gliner"


MODEL_MEMORY: dict[ModelType, float] = {
    ModelType.DENSE: 2.5,
    ModelType.SPARSE: 1.0,
    ModelType.NLI: 1.5,
    ModelType.SPACY: 1.5,
    ModelType.STANZA: 1.0,
    ModelType.SENTENCES: 0.5,
    ModelType.GLINER: 1.5,
}


class ModelManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._models: dict[ModelType, Any] = {}
        self._device: str | None = None

    @property
    def device(self) -> str:
        if self._device is None:
            self._device = self._detect_device()
        return self._device

    def _detect_device(self) -> str:
        if self.settings.hardware.device != "auto":
            return self.settings.hardware.device
        try:
            import torch
            if torch.cuda.is_available(): return "cuda"
        except: pass
        return "cpu"

    def load(self, model_type: ModelType) -> Any:
        if model_type in self._models:
            return self._models[model_type]
        logger.info("Loading model: %s", model_type.value)
        model = self._load_model(model_type)
        self._models[model_type] = model
        return model

    def unload(self, model_type: ModelType) -> None:
        if model_type not in self._models: return
        logger.info("Unloading model: %s", model_type.value)
        del self._models[model_type]
        self.cleanup()

    def unload_all(self) -> None:
        for m in list(self._models.keys()):
            del self._models[m]
        self.cleanup()

    def cleanup(self) -> None:
        """Force garbage collection and clear GPU cache."""
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except: pass
        time.sleep(0.5) # Give the hardware a breath

    def _load_model(self, model_type: ModelType) -> Any:
        if model_type == ModelType.DENSE: return self._load_dense()
        if model_type == ModelType.SPARSE: return self._load_sparse()
        if model_type == ModelType.NLI: return self._load_nli()
        if model_type == ModelType.SPACY: return self._load_spacy(self.settings.models.spacy)
        if model_type == ModelType.STANZA: return self._load_stanza()
        if model_type == ModelType.SENTENCES: return self._load_spacy(self.settings.models.sentences)
        if model_type == ModelType.GLINER: return self._load_gliner()
        raise ValueError(f"Unknown model type: {model_type}")

    def _load_dense(self) -> dict[str, Any]:
        from transformers import AutoModel, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.settings.models.dense, trust_remote_code=True)
        model = AutoModel.from_pretrained(self.settings.models.dense, trust_remote_code=True, attn_implementation="eager", use_flash_attn=False)
        return {"tokenizer": tokenizer, "model": model.to(self.device).eval()}

    def _load_sparse(self) -> dict[str, Any]:
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.settings.models.sparse)
        model = AutoModelForMaskedLM.from_pretrained(self.settings.models.sparse)
        return {"tokenizer": tokenizer, "model": model.to(self.device).eval()}

    def _load_nli(self) -> dict[str, Any]:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.settings.models.nli)
        model = AutoModelForSequenceClassification.from_pretrained(self.settings.models.nli)
        return {"tokenizer": tokenizer, "model": model.to(self.device).eval()}

    def _load_spacy(self, model_name: str) -> Any:
        import spacy
        return spacy.load(model_name)

    def _load_gliner(self) -> Any:
        from gliner import GLiNER
        return GLiNER.from_pretrained(self.settings.models.gliner)

    def _load_stanza(self) -> Any:
        import stanza
        use_gpu = self.device == "cuda"
        # Download model if not present (silent if exists)
        stanza.download("de", verbose=False)
        return stanza.Pipeline(
            lang="de",
            processors="tokenize,mwt,pos,lemma,depparse",
            verbose=False,
            use_gpu=use_gpu,
        )
