from ._model import InferenceConfig
from ._sklearn import TabICLClassifier

__all__ = [
    "TabICLClassifier",
    "FinetunedTabICLClassifier",
    "InferenceConfig",
]


def __getattr__(name):
    if name == "FinetunedTabICLClassifier":
        from . import _finetune

        return getattr(_finetune, name)

    raise AttributeError(f"module 'tabicl' has no attribute {name}")
