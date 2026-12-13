import json
from pathlib import Path
from types import SimpleNamespace

import torch

from gleefultransformer.mcp import preflight
from gleefultransformer.mcp.service import RunService
from gleefultransformer.mcp.worker import _Worker
from tests.test_gleeful_chat import chat_adapter_data, tokenizer


def test_cuda_memory_report(monkeypatch):
    device = torch.device("cuda:0")
    synchronized = []
    reset = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (1000, 2000))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _device: "Test GPU")
    monkeypatch.setattr(torch.cuda, "synchronize", synchronized.append)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset.append)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 20)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _device: 400)

    assert preflight.device_profile(device) == {
        "device": "cuda:0", "device_name": "Test GPU", "device_memory_available_bytes": 1000,
        "device_memory_capacity_bytes": 2000,
    }
    memory = preflight.ProbeMemory(device)
    memory.sample()
    assert synchronized == reset == [device]
    assert memory.report == {"memory_metric": "cuda_peak_allocated", "baseline_bytes": 20, "peak_bytes": 400}


def test_preflight_resource_errors(tmp_path, chat_adapter_data, monkeypatch):
    base, data = chat_adapter_data
    (tmp_path / "registry.json").write_text(json.dumps({
        "models": [{"id": "base", "path": Path(base).name, "revision": "v1"}],
        "datasets": [{"id": "train", "path": Path(data).name, "role": "train"}],
    }))
    recipe = {"model_id": "base", "train_dataset_id": "train", "max_steps": 2, "max_sequence_tokens": 16,
              "batch_size": 2}
    service = RunService(tmp_path)
    worker = _Worker(tmp_path, torch.device("cpu"))

    def check(request_id):
        pending = service.submit_preflight(recipe, request_id, probe=True)
        assert worker.process_one()
        completed = service.read_run(pending["run_id"])
        assert completed["state"] == "succeeded" and not completed["result"]["ready"], completed
        return completed["result"]

    with monkeypatch.context() as patch:
        patch.setattr(preflight.shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
        low_disk = check("low-disk")
    assert low_disk["issues"][0]["code"] == "insufficient_disk" and low_disk["probe"]["status"] == "skipped"

    def fail_load(*args):
        raise RuntimeError("MPS backend out of memory")

    monkeypatch.setattr(worker, "_load_training_model", fail_load)
    no_memory = check("no-memory")
    assert no_memory["probe"]["status"] == "failed"
    assert no_memory["issues"][0]["code"] == "device_out_of_memory"
    assert "batch_size=1 or max_sequence_tokens=8" in no_memory["issues"][0]["message"]

    (Path(base) / "model.safetensors").unlink()
    (Path(base) / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"key": "missing.safetensors"}}))
    missing_shard = check("missing-shard")
    assert missing_shard["issues"][0]["code"] == "invalid_model" and missing_shard["probe"]["status"] == "skipped"
