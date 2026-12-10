from src.models.timm import TIMMModel

# Refactoring: TIMM supplies DenseNet201; the simple and segmentation
# model wrappers are not part of the supported image pipeline.
__all__ = [
    "TIMMModel",
]
