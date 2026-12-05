"""Multimodal extension (ROADMAP 阶段十二).

Layer 1 lands the registry + DataModule contract; Layer 2
adds a standalone :class:`MultimodalModel` that fuses modal
embeddings into token-embedding space plus a ``multimodal`` training task.
Nothing here patches :class:`DecoderModel` (see
``docs/adr/013-multimodal-encoder-contract.md``).
"""

from __future__ import annotations

from llm.multimodal.alignment import ContrastiveAligner, contrastive_loss
from llm.multimodal.asr import spectrogram_to_tokens, tokens_to_spectrogram
from llm.multimodal.audio import AudioSpectrogramEncoder
from llm.multimodal.data import MultimodalDataModule
from llm.multimodal.encoders import (
    MODALITY_ENCODER_REGISTRY,
    LinearModalityEncoder,
    ModalityEncoder,
    register_encoder,
)
from llm.multimodal.model import ModalityFusion, MultimodalModel, build_multimodal_model
from llm.multimodal.task import MultimodalTask
from llm.multimodal.tokenizer import DiscreteImageTokenizer, quantize_nearest
from llm.multimodal.vision import VisionTransformerBlock, VisionTransformerEncoder
from llm.runtime.plugins import load_entry_point_registry


def ensure_multimodal_encoders_registered() -> None:
    """Register built-ins (idempotent) and discover third-party encoders."""
    import llm.multimodal.encoders as _encoders  # noqa: F401 - registers built-ins on import

    load_entry_point_registry("llm.modality_encoders", MODALITY_ENCODER_REGISTRY)


ensure_multimodal_encoders_registered()

__all__ = [
    "MODALITY_ENCODER_REGISTRY",
    "AudioSpectrogramEncoder",
    "ContrastiveAligner",
    "DiscreteImageTokenizer",
    "LinearModalityEncoder",
    "ModalityEncoder",
    "ModalityFusion",
    "MultimodalDataModule",
    "MultimodalModel",
    "MultimodalTask",
    "VisionTransformerBlock",
    "VisionTransformerEncoder",
    "build_multimodal_model",
    "contrastive_loss",
    "ensure_multimodal_encoders_registered",
    "quantize_nearest",
    "register_encoder",
    "spectrogram_to_tokens",
    "tokens_to_spectrogram",
]
