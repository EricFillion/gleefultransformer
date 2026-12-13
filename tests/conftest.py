from pathlib import Path

import pytest

from gleefultransformer import GleefulChat, GleefulEvalArgs, GleefulTrainArgs
from tests.get_test_models import CHAT_MODEL_PATH
from gleefultransformer._core.utils import get_device


@pytest.fixture
def nf4_device():
    device = get_device()
    if device.type not in ("mps", "cuda"):
        pytest.skip("NF4 requires CUDA or Apple MPS")
    pytest.importorskip("peft")
    backend = pytest.importorskip("bitsandbytes")
    if device.type not in backend.supported_torch_devices:
        pytest.skip(f"bitsandbytes lacks a {device.type} backend")
    return device


def require_checkpoint(path):
    if not Path(path).is_dir():
        pytest.skip(f"Local model missing at {path}. Run python -m tests.get_test_models.")


@pytest.fixture(scope="session")
def chat_checkpoint():
    require_checkpoint(CHAT_MODEL_PATH)
    return CHAT_MODEL_PATH


@pytest.fixture(scope="module")
def gleeful_chat(chat_checkpoint):
    return GleefulChat(model_name=chat_checkpoint)


@pytest.fixture(scope="module")
def gleeful_chat_train(chat_checkpoint):
    return GleefulChat(model_name=chat_checkpoint)


@pytest.fixture
def chat_train_args(tmp_path):
    return GleefulTrainArgs(save_best=False, checkpoint_steps=-1, out_dir=str(tmp_path / "train"))


@pytest.fixture
def chat_eval_args(tmp_path):
    return GleefulEvalArgs(out_dir=str(tmp_path / "eval"))
