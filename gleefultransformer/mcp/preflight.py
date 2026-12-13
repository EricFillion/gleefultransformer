"""Checks performed in the training worker's environment."""

import json
import shutil

import torch

from gleefultransformer._core.gleeful_tasks.chat_adapters import _resolve_qlora_config
from gleefultransformer._core.utils import get_precision

from .errors import ServiceError


def device_profile(device):
    report = {"device": str(device)}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        report.update(device_name=torch.cuda.get_device_name(device),
                      device_memory_available_bytes=free, device_memory_capacity_bytes=total)
    elif device.type == "mps":
        report.update(device_name="Apple MPS", device_memory_capacity_bytes=torch.mps.recommended_max_memory())
    return report


def check_device(device, recipe):
    if recipe.get("quantization") == "nf4" and device.type not in {"mps", "cuda"}:
        raise ServiceError("unsupported_device", "NF4 training requires CUDA or Apple MPS. Use a GPU worker or omit NF4.")
    if recipe.get("lora") is not None:
        try:
            from peft import LoraConfig  # noqa: F401
        except ImportError as exc:
            raise ServiceError("missing_dependency", "Install gleefultransformer[qlora] on the worker for LoRA.") from exc
    if recipe.get("quantization") != "nf4":
        return
    try:
        import bitsandbytes as bnb
    except ImportError as exc:
        raise ServiceError("missing_dependency", "Install gleefultransformer[qlora] on the worker for NF4.") from exc
    try:
        if device.type not in bnb.supported_torch_devices:
            raise ValueError("The bitsandbytes backend does not support this device.")
        config = _resolve_qlora_config("nf4", None, device, get_precision(device))
        dtype = config.bnb_4bit_compute_dtype
        with torch.no_grad():
            layer = bnb.nn.Linear4bit(64, 64, bias=False, compute_dtype=dtype, quant_type="nf4").to(device)
            result = layer(torch.ones(1, 64, dtype=dtype, device=device))
            if not torch.isfinite(result).all().item():
                raise ValueError("The NF4 test returned a non-finite result.")
    except (ImportError, OSError, RuntimeError, ValueError, NotImplementedError) as exc:
        raise ServiceError(
            "nf4_unavailable", "The worker could not run a small NF4 operation. Check its PyTorch and bitsandbytes installation."
        ) from exc


def check_weights(path, *, adapter):
    if adapter:
        if any((path / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
            return
        raise ServiceError("invalid_model", "The adapter checkpoint is missing its weights.")

    for filename in ("model.safetensors", "pytorch_model.bin"):
        if (path / filename).is_file():
            return
        index = path / f"{filename}.index.json"
        if index.is_file():
            try:
                shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
                if shards and all((path / shard).resolve().is_relative_to(path) and (path / shard).is_file()
                                  for shard in shards):
                    return
            except (AttributeError, KeyError, OSError, TypeError, ValueError):
                pass
            raise ServiceError("invalid_model", "The checkpoint weight index is invalid or a shard is missing.")
    raise ServiceError("invalid_model", "The checkpoint has no Transformers model weights.")


def dataset_disk_report(directory, datasets, sequence_limit):
    # Each padded JSONL token uses at least two bytes in each of the three arrays.
    minimum = sum(dataset["bytes"] + 6 * dataset["rows"] * sequence_limit for dataset in datasets)
    return {"free_bytes": shutil.disk_usage(directory).free, "minimum_dataset_bytes": minimum}


class ProbeMemory:
    def __init__(self, device):
        self.device = device
        self.report = {}
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            baseline = torch.cuda.memory_allocated(device)
            self.report.update(memory_metric="cuda_peak_allocated", baseline_bytes=baseline, peak_bytes=baseline)
        elif device.type == "mps":
            torch.mps.synchronize()
            baseline = torch.mps.driver_allocated_memory()
            self.report.update(memory_metric="mps_sampled_driver_allocated", baseline_bytes=baseline, peak_bytes=baseline)

    def sample(self):
        if self.device.type == "cuda":
            self.report["peak_bytes"] = torch.cuda.max_memory_allocated(self.device)
        elif self.device.type == "mps":
            self.report["peak_bytes"] = max(self.report["peak_bytes"], torch.mps.driver_allocated_memory())
