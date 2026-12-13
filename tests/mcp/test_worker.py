import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from pyarrow import table, parquet

from gleefultransformer.mcp.errors import ServiceError
from gleefultransformer.mcp.service import RunService
from gleefultransformer.mcp import sources
from gleefultransformer.mcp.store import RunStore
from gleefultransformer.mcp.worker import _Worker
from tests.test_gleeful_chat import chat_adapter_data, make_chat_model, tokenizer


@pytest.mark.parametrize("adapter", [False, True])
def test_worker_stages_hub_inputs_and_exports(tmp_path, tokenizer, monkeypatch, adapter):
    if adapter:
        pytest.importorskip("peft")
    remote_model = tmp_path / "checkpoint"
    make_chat_model(tokenizer).save_pretrained(remote_model)
    tokenizer.save_pretrained(remote_model)
    data_path = tmp_path / "rows.parquet"
    parquet.write_table(table({"prompt": ["hello", "hello", "world", "canada"],
                               "text": ["world", "canada", "hello", "hello world"]}), data_path)
    repos = {
        "model": {file.name: file for file in remote_model.iterdir()},
        "dataset": {"data/wikihow/train-000.parquet": data_path},
    }
    revision = "a" * 40
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    def repo_info(repo_id, *, repo_type, revision, files_metadata):
        assert files_metadata
        files = repos[repo_type]
        return SimpleNamespace(sha="a" * 40, siblings=[
            SimpleNamespace(rfilename=name, size=path.stat().st_size) for name, path in files.items()
        ])

    def download(repo_id, *, repo_type, revision, allow_patterns, local_dir, cache_dir):
        assert revision == "a" * 40 and cache_dir.is_relative_to(workspace)
        for name in allow_patterns:
            dest = local_dir / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(repos[repo_type][name], dest)

    monkeypatch.setattr(sources, "HfApi", lambda: SimpleNamespace(repo_info=repo_info))
    monkeypatch.setattr(sources, "snapshot_download", download)
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    service = RunService(workspace)
    recipe = {
        "model_id": "base", "train_dataset_id": "train", "validation_dataset_id": "valid",
        "model_source": {"repo_id": "example/model"},
        "dataset_source": {"repo_id": "example/data", "files": ["data/wikihow/*.parquet"],
                           "train_rows": 2, "validation_rows": 1},
        "batch_size": 2,
    }
    if adapter:
        recipe["lora"] = {"target_modules": ["c_attn"]}
    worker = _Worker(workspace, torch.device("cpu"))
    preflight = service.submit_preflight(recipe, "preflight")
    assert service.find_models()["items"] == []
    assert worker.process_one()
    checked = service.read_run(preflight["run_id"])
    assert checked["result"]["ready"] and checked["result"]["overlapping_prompts"] == 0
    assert checked["result"]["train"]["rows"] == 2 and checked["result"]["probe"]["status"] == "skipped"
    run = service.submit_finetune(recipe, "first")
    assert service.submit_finetune(recipe, "first")["run_id"] == run["run_id"]
    assert worker.process_one()
    trained = service.read_run(run["run_id"])
    assert trained["state"] == "succeeded", trained
    assert trained["progress"]["total_steps"] == 1
    assert trained["metrics"]["training"]["step"] == 1
    assert (workspace / trained["artifacts"]["loss_curve"]).is_file()
    model = workspace / trained["result"]["export_path"]
    assert (model / "adapter_model.safetensors").exists() == adapter
    assert service.find_models()["items"][-1]["tokenizer_revision"]
    assert service.registry.list_models()[0]["revision"] == revision
    splits = service.registry.list_datasets()
    prompts = [
        {json.loads(line)["messages"][0]["content"] for line in Path(split["path"]).read_text().splitlines()}
        for split in splits
    ]
    assert [len(split) for split in prompts] == [2, 1] and not prompts[0] & prompts[1]

    evaluation = service.submit_evaluation(trained["result"]["final_model_id"], "valid", "eval", eval_batch_size=2)
    assert worker.process_one()
    outcome = service.read_run(evaluation["run_id"])
    assert outcome["state"] == "succeeded", outcome
    assert math.isfinite(outcome["result"]["loss"])


@pytest.mark.parametrize("adapter", [False, True])
def test_worker_runs_and_reloads_local_custom_model_with_registry_opt_in(
    tmp_path, tokenizer, monkeypatch, adapter,
):
    from transformers import dynamic_module_utils

    if adapter:
        pytest.importorskip("peft")
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(dynamic_module_utils, "HF_MODULES_CACHE", str(tmp_path / "modules"))
    base = tmp_path / "base"
    make_chat_model(tokenizer).save_pretrained(base)
    tokenizer.save_pretrained(base)
    (base / "modeling_local.py").write_text(
        "from transformers import GPT2Config, GPT2LMHeadModel\n\n"
        "class RegisteredConfig(GPT2Config):\n"
        "    model_type = 'gleeful-local-test'\n\n"
        "class RegisteredModel(GPT2LMHeadModel):\n"
        "    config_class = RegisteredConfig\n",
        encoding="utf-8",
    )
    config_path = base / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update(
        model_type="gleeful-local-test",
        architectures=["RegisteredModel"],
        auto_map={
            "AutoConfig": "modeling_local.RegisteredConfig",
            "AutoModelForCausalLM": "modeling_local.RegisteredModel",
        },
    )
    config_path.write_text(json.dumps(config), encoding="utf-8")
    for name, user, answer in (("train", "hello", "world"), ("valid", "world", "hello")):
        messages = [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
        (tmp_path / f"{name}.jsonl").write_text(json.dumps({"messages": messages}) + "\n", encoding="utf-8")
    registry_file = tmp_path / "registry.json"
    model = {"id": "base", "path": "base", "revision": "v1"}
    manifest = {
        "models": [model],
        "datasets": [
            {"id": "train", "path": "train.jsonl", "role": "train"},
            {"id": "valid", "path": "valid.jsonl", "role": "validation"},
        ],
    }
    registry_file.write_text(json.dumps(manifest), encoding="utf-8")

    service = RunService(tmp_path)
    worker = _Worker(tmp_path, torch.device("cpu"))
    recipe = {"model_id": "base", "train_dataset_id": "train", "max_steps": 1, "max_sequence_tokens": 8}
    if adapter:
        recipe["lora"] = {"target_modules": ["c_attn"]}

    preflight = service.submit_preflight(recipe, "without-opt-in", probe=True)
    assert worker.process_one()
    result = service.read_run(preflight["run_id"])["result"]
    assert not result["ready"] and result["probe"]["status"] == "skipped"
    assert result["issues"]

    model["trust_remote_code"] = "true"
    registry_file.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ServiceError) as invalid:
        service.registry
    assert invalid.value.code == "invalid_registry"

    model["trust_remote_code"] = True
    registry_file.write_text(json.dumps(manifest), encoding="utf-8")
    assert service.check_dataset("train", "base")["valid"]
    run = service.submit_finetune(recipe, "with-opt-in")
    assert worker.process_one()
    trained = service.read_run(run["run_id"])
    assert trained["state"] == "succeeded", trained
    export = service.store.published_models()[0]
    assert export["trust_remote_code"] is True
    if adapter:
        assert export["adapter_base"]["trust_remote_code"] is True

    evaluation = service.submit_evaluation(export["model_id"], "valid", "reload")
    assert worker.process_one()
    evaluated = service.read_run(evaluation["run_id"])
    assert evaluated["state"] == "succeeded", evaluated
    assert math.isfinite(evaluated["result"]["loss"])

    # Warm caches must not carry a previous approval into the default loading path.
    del model["trust_remote_code"]
    registry_file.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ServiceError):
        service.check_dataset("train", "base")


def test_worker_exports_nf4_adapter(tmp_path, chat_adapter_data, nf4_device):
    base, data = chat_adapter_data
    (tmp_path / "registry.json").write_text(json.dumps({
        "models": [{"id": "base", "path": Path(base).name, "revision": "v1"}],
        "datasets": [{"id": "train", "path": Path(data).name, "role": "train"}],
    }))
    service = RunService(tmp_path)
    recipe = {
        "model_id": "base", "train_dataset_id": "train", "max_steps": 1,
        "quantization": "nf4", "lora": {"rank": 4, "target_modules": ["q_proj", "v_proj"]},
    }
    worker = _Worker(tmp_path, nf4_device)
    preflight = service.submit_preflight(recipe, "nf4-check", probe=True)
    assert worker.process_one()
    check = service.read_run(preflight["run_id"])
    assert check["state"] == "succeeded" and check["result"]["ready"], check
    probe = check["result"]["probe"]
    assert probe["status"] == "passed" and probe["optimizer_steps"] == 1
    assert probe["peak_bytes"] >= probe["baseline_bytes"] and probe["peak_bytes"] > 0
    assert service.find_models()["items"][0]["model_id"] == "base"
    run = service.submit_finetune(recipe, "nf4")
    assert worker.process_one()
    trained = service.read_run(run["run_id"])
    assert trained["state"] == "succeeded", trained
    export = tmp_path / trained["result"]["export_path"]
    assert (export / "adapter_model.safetensors").is_file()
    config = json.loads((export / "config.json").read_text())["quantization_config"]
    assert config["load_in_4bit"] and config["bnb_4bit_quant_type"] == "nf4"


def test_worker_stops_after_an_optimizer_step(tmp_path, tokenizer, monkeypatch):
    model_path = tmp_path / "base"
    make_chat_model(tokenizer).save_pretrained(model_path)
    tokenizer.save_pretrained(model_path)
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]
    (tmp_path / "train.jsonl").write_text(
        "\n".join(json.dumps({"messages": messages}) for _ in range(4)) + "\n"
    )
    (tmp_path / "registry.json").write_text(json.dumps({
        "models": [{"id": "base", "path": "base", "revision": "v1"}],
        "datasets": [{"id": "train", "path": "train.jsonl", "role": "train"}],
    }))
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets"))
    service = RunService(tmp_path)
    recipe = {
        "model_id": "base", "train_dataset_id": "train", "max_steps": 3,
        "max_sequence_tokens": 8,
    }
    run_id = service.submit_finetune(recipe, "stop-one-step")["run_id"]
    worker = _Worker(tmp_path, torch.device("cpu"))
    observer_factory = worker._observer

    def stop_after_first_step(current_run_id, provenance):
        observe = observer_factory(current_run_id, provenance)

        def request_stop(event, fields):
            if event == "step" and fields["current_step"] == 1:
                worker.store.stop(current_run_id)
            return observe(event, fields)

        return request_stop

    monkeypatch.setattr(worker, "_observer", stop_after_first_step)
    assert worker.process_one()
    snapshot = service.read_run(run_id)
    assert snapshot["state"] == "cancelled"
    assert snapshot["progress"] == {"current_step": 1, "total_steps": 3}
    assert service.store.published_models() == []
    assert not (worker.artifacts / run_id / "model").exists()


def test_restart_removes_unpublished_export_directories(tmp_path):
    store = RunStore(tmp_path)
    run_id = store.submit("finetune", "crash-during-export", {})["run_id"]
    assert store.claim("interrupted-worker")["run_id"] == run_id
    worker = _Worker(tmp_path, torch.device("cpu"))
    run_directory = worker.artifacts / run_id
    for name in ("export.staging", "model", "training"):
        (run_directory / name).mkdir(parents=True)

    worker.recover()

    assert store.read(run_id)["state"] == "interrupted"
    assert not (run_directory / "export.staging").exists()
    assert not (run_directory / "model").exists()
    assert (run_directory / "training").is_dir()
