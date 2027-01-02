"""Download the embedding weights named in configs/config.yaml.

Story: the image bakes those weights so container start does not fetch them.
Steps: read the model name from the config, then load it once.
Downstream: the running app loads the same files from HF_HOME.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from sentence_transformers import SentenceTransformer


def model_name() -> str:
    """The embedding model named in configs/config.yaml."""
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
    return str(cfg["index"]["embedding_model"])


def download_model() -> None:
    """Fetch the embedding weights into the Hugging Face cache."""
    SentenceTransformer(model_name())


def main() -> None:
    download_model()


if __name__ == "__main__":
    main()
