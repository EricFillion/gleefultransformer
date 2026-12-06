"""Download the local checkpoint used by the chat integration tests."""

import os
from pathlib import Path


MODEL_DIR = Path(os.environ.get("GLEEFULTRANSFORMER_TEST_MODELS", "models")).resolve()
CHAT_MODEL_PATH = str(MODEL_DIR / "chat")


def main():
    from gleefultransformer import GleefulChat

    GleefulChat(model_name="microsoft/DialoGPT-small").save(CHAT_MODEL_PATH)


if __name__ == "__main__":
    main()
