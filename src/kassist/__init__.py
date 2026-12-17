"""kassist — enterprise GenAI knowledge assistant."""

import os

__version__ = "1.0.0"

# Privacy: the local model runtimes report usage to their vendors unless told not to.
# ONNX Runtime (embeddings, reranker) uploads telemetry with a persistent device id, and
# huggingface_hub reports downloads. Set before either library is imported; an operator
# can still override these in the environment.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")
