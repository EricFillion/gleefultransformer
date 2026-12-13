"""Independent worker for the local Gleeful Transformer MCP queue."""

import hashlib
import json
import logging
import math
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from time import monotonic, sleep
from uuid import uuid4

import torch
from filelock import FileLock, Timeout

from gleefultransformer import CHATCallArgs, CHATTokArgs, GleefulChat, GleefulEvalArgs, GleefulTrainArgs
from gleefultransformer._core.exceptions.gleeful_exceptions import GleefulChatError
from gleefultransformer._core.trainer import resolve_training_precision
from gleefultransformer._core.utils import get_device, get_precision

from .errors import ServiceError
from .preflight import ProbeMemory, check_device, check_weights, dataset_disk_report, device_profile
from .registry import LIMITS, Registry, _recipe_quantization, check_model_code_references, model_digest, tokenizer_digest
from .sources import prepare_sources
from .store import RunStore

_LOGGER = logging.getLogger(__name__)
_PROGRESS_INTERVAL = 0.25


class _Cancelled(Exception):
    pass


def _device():
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ServiceError("invalid_worker_configuration", "Start the MCP worker as a single process.")
    return get_device()


def _device_lock(device) -> FileLock:
    identity = str(device)
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        identity = f"cuda:{getattr(properties, 'uuid', None) or device.index}"
    suffix = hashlib.sha256(identity.encode()).hexdigest()[:16]
    # Distinct workspaces on this host still share a physical accelerator.
    account = str(os.getuid()) if hasattr(os, "getuid") else os.environ.get("USERNAME", "user")
    private_dir = Path(gettempdir()) / f"gleeful-mcp-{account}"
    private_dir.mkdir(mode=0o700, exist_ok=True)
    info = private_dir.stat()
    if private_dir.is_symlink() or (
        hasattr(os, "getuid") and (info.st_uid != os.getuid() or info.st_mode & 0o077)
    ):
        raise ServiceError("invalid_worker_configuration", "The local device lock directory is not private.")
    lock_path = private_dir / f"device-{suffix}.lock"
    if lock_path.is_symlink():
        raise ServiceError("invalid_worker_configuration", "The device lock must not be a symlink.")
    return FileLock(lock_path, timeout=0)


def _metric(value):
    return float(value) if value is not None and math.isfinite(value) else None


def _loss_report(loss) -> dict:
    value = _metric(loss)
    result = {"loss": value}
    if value is None:
        result["warnings"] = ["Non-finite evaluation loss."]
    return result


def _probe_out_of_memory(exc):
    while exc is not None:
        if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower():
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _train_args(settings, directory):
    return GleefulTrainArgs(
        out_dir=str(directory), run_name="training",
        max_steps=settings["max_steps"],
        bs=settings["batch_size"], eval_bs=settings["eval_batch_size"],
        gas=settings["gradient_accumulation_steps"], lr=settings["learning_rate"],
        precision=settings["precision"], seed=settings["seed"],
        log_steps=settings["log_steps"], eval_steps=settings["eval_steps"],
        checkpoint_steps=settings["checkpoint_steps"], save_best=settings["save_best"],
    )


class _Worker:
    def __init__(self, workspace: Path, device):
        self.workspace = workspace
        self.store = RunStore(workspace)
        self.device = device
        self.id = f"worker_{uuid4().hex}"
        self.artifacts = workspace / ".gleeful" / "artifacts"
        self._reply_model = None
        if self.artifacts.is_symlink():
            raise ServiceError("invalid_workspace", "The worker artifact directory must not be a symlink.")
        self.artifacts.mkdir(parents=True, exist_ok=True)

    def recover(self):
        self.store.interrupt_abandoned(self.id)
        for directory in self.artifacts.iterdir():
            if not directory.name.startswith("run_") or not directory.is_dir() or directory.is_symlink():
                continue
            try:
                snapshot = self.store.read(directory.name)
            except ServiceError:
                continue
            if snapshot["state"] in {"cancelled", "failed", "interrupted"}:
                if snapshot["kind"] == "preflight":
                    shutil.rmtree(directory)
                else:
                    self._discard_export(directory)

    @staticmethod
    def _discard_export(directory: Path):
        if directory.is_symlink():
            return
        for name in ("export.staging", "model"):
            path = directory / name
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)

    def _cancelled(self, run_id):
        return self.store.read(run_id)["state"] == "cancel_requested"

    def _check_cancel(self, run_id):
        if self._cancelled(run_id):
            raise _Cancelled

    def _phase(self, run_id, phase):
        snapshot = self.store.update(run_id, self.id, phase=phase)
        if snapshot["state"] == "cancel_requested":
            raise _Cancelled

    def _local_path(self, record):
        try:
            path = (self.workspace / record["path"]).resolve(strict=True)
        except OSError as exc:
            raise ServiceError("snapshot_changed", "A registered snapshot is no longer available.") from exc
        if not path.is_relative_to(self.workspace):
            raise ServiceError("snapshot_changed", "The registered snapshot no longer resolves inside the workspace.")
        return path

    def _pin_dataset(self, record, destination: Path, limits, *, sample_rows=None, check_cancel=None):
        source = self._local_path(record)
        max_bytes = limits.get("max_dataset_bytes", LIMITS["max_dataset_bytes"][0])
        max_row_bytes = limits.get("max_row_bytes", LIMITS["max_row_bytes"][0])
        digest = hashlib.sha256()
        row_count = size = 0
        with source.open("rb") as original, destination.open("xb") as snapshot:
            while line := original.readline(max_row_bytes + 1):
                size += len(line)
                if size > max_bytes or len(line) > max_row_bytes:
                    raise ServiceError("snapshot_changed", "A registered dataset no longer fits its limits.")
                digest.update(line)
                if sample_rows is None or row_count < sample_rows:
                    snapshot.write(line)
                row_count += bool(line.strip())
                if check_cancel is not None and row_count % 128 == 0:
                    check_cancel()
        if digest.hexdigest() != record["sha256"]:
            raise ServiceError("snapshot_changed", "A registered dataset has changed. Register the new revision.")
        return row_count

    def _verified_model_path(self, record, limits):
        source = self._local_path(record)
        digest = model_digest(
            source, workspace=self.workspace,
            max_bytes=limits.get("max_model_bytes", LIMITS["max_model_bytes"][0]),
            max_files=limits.get("max_model_files", LIMITS["max_model_files"][0]),
        )
        if digest != record["sha256"]:
            raise ServiceError("snapshot_changed", "A registered model has changed. Register the new revision.")
        return source

    def _load_model(self, record, limits, *, cache_reply=False, lora=None, quantization=None):
        source = self._verified_model_path(record, limits)
        adapter_config = source / "adapter_config.json"
        base_record = record.get("adapter_base")
        if adapter_config.is_file():
            if base_record is None:
                raise ServiceError("invalid_model", "The local adapter needs its pinned base checkpoint.")
            base_path = self._verified_model_path(base_record, limits)
            config = json.loads(adapter_config.read_text(encoding="utf-8"))
            if config.get("base_model_name_or_path") != str(base_path):
                raise ServiceError("snapshot_changed", "The adapter no longer refers to its pinned local base.")
        trust_remote_code = (base_record or record).get("trust_remote_code") is True
        if trust_remote_code:
            check_model_code_references(source)
            if base_record is not None:
                check_model_code_references(base_path)
        key = (source, record["sha256"], trust_remote_code)
        if cache_reply and self._reply_model is not None and self._reply_model[0] == key:
            return self._reply_model[1]
        self._reply_model = None
        adapter = None
        if lora is not None:
            try:
                from peft import LoraConfig
            except ImportError as exc:
                raise ServiceError("missing_dependency", "LoRA requires gleefultransformer[qlora].") from exc
            adapter = LoraConfig(r=lora.get("rank", 8), lora_alpha=lora.get("alpha", 16),
                                 target_modules=lora.get("target_modules"))
        chat = GleefulChat(model_name=str(source) if adapter is not None or base_record is not None else source,
                           trust_remote_code=trust_remote_code, adapter=adapter, quantization=quantization)
        chat.device = self.device
        chat.precision_type = get_precision(self.device)
        if cache_reply:
            self._reply_model = (key, chat)
        return chat

    def _load_training_model(self, model, limits, settings):
        quantization = settings.get("quantization")
        chat = self._load_model(model, limits, lora=settings.get("lora"), quantization=quantization)
        if quantization == "nf4":
            config = getattr(chat.model.config, "quantization_config", None)
            if not getattr(chat.model, "is_loaded_in_4bit", False) or getattr(config, "bnb_4bit_quant_type", None) != "nf4":
                raise ServiceError("invalid_model", "NF4 training requires a bitsandbytes NF4 base.")
        elif getattr(chat.model, "is_quantized", False):
            raise ServiceError("invalid_model", "Quantized fine-tuning requires an explicit NF4 LoRA recipe.")
        return chat

    @staticmethod
    def _provenance(model, dataset, max_sequence_tokens, row_count):
        return {
            "model_id": model["id"],
            "model_revision": model["revision"],
            "tokenizer_revision": model.get("tokenizer_revision") or model.get("tokenizer_sha256"),
            "dataset_id": dataset["id"],
            "dataset_revision": dataset.get("revision") or dataset["sha256"],
            "max_sequence_tokens": max_sequence_tokens,
            "row_count": row_count,
        }

    def _observer(self, run_id, provenance):
        last_update = None
        metrics = {}
        training_dir = self.artifacts / run_id / "training"

        def observe(event, fields):
            nonlocal last_update
            current_step = fields["current_step"]
            total_steps = fields["total_steps"]
            now = monotonic()
            if (
                event == "step" and last_update is not None and current_step < total_steps
                and now - last_update < _PROGRESS_INTERVAL
                and not self._cancelled(run_id)
            ):
                return False

            update = {
                "phase": "training",
                "progress": {"current_step": current_step, "total_steps": total_steps},
            }
            if event == "log":
                metrics["training"] = {**_loss_report(fields["loss"]), "step": current_step}
            if event == "evaluation" and provenance is not None and fields["loss"] is not None:
                metrics["validation"] = {
                    **provenance, **_loss_report(fields["loss"]), "step": current_step,
                }
            if event in {"log", "evaluation", "checkpoint"}:
                update["metrics"] = metrics
                update["artifacts"] = {
                    key: str(path.relative_to(self.workspace))
                    for key, filename in (("loss_curve", "loss_curve.png"), ("training_log", "logs.jsonl"))
                    if (path := training_dir / filename).is_file()
                }
            snapshot = self.store.update(run_id, self.id, **update)
            last_update = now
            if event == "train_begin" and snapshot["state"] == "cancel_requested":
                # Trainer enters its first epoch even if a start callback sets the stop flag.
                raise _Cancelled
            return snapshot["state"] == "cancel_requested"

        return observe

    def _training_plan(self, run_id, recipe, exported_model, *, dataset_report=None):
        if recipe.get("model_source") is not None or recipe.get("dataset_source") is not None:
            registry = prepare_sources(
                self.workspace, recipe, lambda phase: self._phase(run_id, phase),
                lambda: self._check_cancel(run_id),
            )
        else:
            registry = Registry(self.workspace)
        if dataset_report is not None:
            self._phase(run_id, "checking_inputs")
        training = {key: value for key, value in recipe.items() if key not in {"model_source", "dataset_source"}}
        return registry.plan(training, model=exported_model, dataset_report=dataset_report,
                             check_cancel=lambda: self._check_cancel(run_id))

    def _preflight(self, run_id, payload, directory):
        recipe = payload["recipe"]
        report = {**device_profile(self.device), "ready": False, "issues": [], "probe": {"status": "skipped"}}
        issues = report["issues"]
        self._phase(run_id, "checking_device")
        try:
            _recipe_quantization(recipe)
            check_device(self.device, recipe)
            plan = self._training_plan(run_id, recipe, payload.get("exported_model"), dataset_report=report)
            model, settings = plan["model"], plan["settings"]
            report.update(model_revision=model["revision"], tokenizer_revision=model["tokenizer_revision"])
            report["settings"] = {
                **settings,
                "effective_batch_size": settings["batch_size"] * settings["gradient_accumulation_steps"],
                "training_precision": resolve_training_precision(settings["precision"], self.device),
            }
            datasets = [report[role] for role in ("train", "validation") if role in report]
            for dataset in datasets:
                if dataset["over_limit"]:
                    issue = ServiceError("sequence_limit", f"{dataset['over_limit']} rows in {dataset['dataset_id']} "
                                         "exceed max_sequence_tokens.")
                    issues.append({**issue.to_dict(), "severity": "error"})
            if overlap := report.get("overlapping_prompts"):
                issue = ServiceError("split_overlap", f"{overlap} distinct user prompts appear in both splits.")
                issues.append({**issue.to_dict(), "severity": "warning"})

            model_path = self._local_path(model)
            adapter = (model_path / "adapter_config.json").is_file()
            if adapter and model.get("adapter_base") is None:
                raise ServiceError("invalid_model", "The adapter needs its pinned base checkpoint.")
            check_weights(model_path, adapter=adapter)
            if adapter:
                check_weights(self._verified_model_path(model["adapter_base"], plan["limits"]), adapter=False)
            disk = dataset_disk_report(self.artifacts, datasets, settings["max_sequence_tokens"])
            report["disk"] = disk
            if disk["free_bytes"] < disk["minimum_dataset_bytes"]:
                raise ServiceError("insufficient_disk", "The workspace lacks space for copies of the training datasets "
                                   "and their padded token files.", True)

            if any(issue["severity"] == "error" for issue in issues):
                return report
            if payload["probe"]:
                self._run_probe(run_id, plan, directory, report)
        except ServiceError as exc:
            issues.append({**exc.to_dict(), "severity": "error"})
        else:
            report["ready"] = True
        return report

    def _run_probe(self, run_id, plan, directory, report):
        settings = plan["settings"]
        self._phase(run_id, "probing_training")
        probe = report["probe"]
        probe["status"] = "failed"
        memory = ProbeMemory(self.device)

        def observe(event, fields):
            memory.sample()
            self._check_cancel(run_id)
            probe["optimizer_steps"] = fields["current_step"]

        try:
            directory.mkdir()
            with TemporaryDirectory(dir=directory) as scratch:
                train_path = Path(scratch) / "train.jsonl"
                self._pin_dataset(plan["train_dataset"], train_path, plan["limits"],
                                  sample_rows=report["settings"]["effective_batch_size"],
                                  check_cancel=lambda: self._check_cancel(run_id))
                chat = self._load_training_model(plan["model"], plan["limits"], settings)
                memory.sample()
                args = _train_args({**settings, "max_steps": 1, "eval_steps": 0, "log_steps": 0,
                                    "checkpoint_steps": 0}, scratch)
                output = chat._train(str(train_path), args, "", observer=observe,
                                     tok_args=CHATTokArgs(max_len=settings["max_sequence_tokens"]))
                probe["training_loss"] = _metric(output.final_train_loss)
                if probe.get("optimizer_steps") != 1 or probe["training_loss"] is None:
                    raise ServiceError("probe_failed", "The probe did not complete one optimizer step with a finite loss.")
                probe["status"] = "passed"
        except ServiceError:
            raise
        except (GleefulChatError, ImportError, OSError, RuntimeError, ValueError) as exc:
            _LOGGER.exception("Training preflight probe %s failed.", run_id)
            if _probe_out_of_memory(exc):
                suggestions = []
                if settings["batch_size"] > 1:
                    suggestions.append(f"batch_size={max(1, settings['batch_size'] // 2)}")
                if smaller := report["train"].get("smaller_limit"):
                    suggestions.append(f"max_sequence_tokens={smaller['max_sequence_tokens']} "
                                       f"({smaller['over_limit']} training rows would exceed it)")
                advice = f" Try {' or '.join(suggestions)}." if suggestions else " Try a smaller model."
                raise ServiceError("device_out_of_memory", "The training probe ran out of memory." + advice) from exc
            if "target modules" in str(exc).lower():
                raise ServiceError("invalid_lora_targets", "PEFT could not resolve the requested LoRA target modules.") from exc
            raise ServiceError("probe_failed", "The training probe failed. Inspect the local worker logs.") from exc
        finally:
            memory.sample()
            probe.update(memory.report)

    def _finetune(self, run_id, payload, directory):
        if "source_recipe" in payload:
            payload = self._training_plan(run_id, payload["source_recipe"], payload.get("exported_model"))
        model = payload["model"]
        settings = payload["settings"]
        limits = payload.get("limits", {})
        train_path = directory / "train.jsonl"
        eval_path = directory / "validation.jsonl"
        validation = payload.get("validation_dataset")
        self._phase(run_id, "preparing")
        self._pin_dataset(payload["train_dataset"], train_path, limits)
        provenance = None
        if validation is not None:
            row_count = self._pin_dataset(validation, eval_path, limits)
            provenance = self._provenance(model, validation, settings["max_sequence_tokens"], row_count)
            provenance["input_model_id"] = provenance.pop("model_id")
            provenance["input_model_revision"] = provenance.pop("model_revision")

        self._phase(run_id, "loading_model")
        chat = self._load_training_model(model, limits, settings)
        self._phase(run_id, "tokenizing")
        args = _train_args(settings, directory)
        output = chat._train(
            str(train_path), args, str(eval_path) if validation is not None else "",
            tok_args=CHATTokArgs(max_len=settings["max_sequence_tokens"]),
            observer=self._observer(run_id, provenance),
        )
        self._phase(run_id, "exporting")
        staging = directory / "export.staging"
        chat.save(staging)
        del chat
        self._check_cancel(run_id)

        digest = model_digest(
            staging, workspace=self.workspace,
            max_bytes=min(limits.get("max_output_bytes", LIMITS["max_output_bytes"][0]),
                          limits.get("max_model_bytes", LIMITS["max_model_bytes"][0])),
            max_files=limits.get("max_model_files", LIMITS["max_model_files"][0]),
        )
        self._check_cancel(run_id)
        artifact_id = f"mdl_{run_id.removeprefix('run_')}"
        published = {
            **model,
            "id": artifact_id, "model_id": artifact_id,
            "path": str(staging),
            "origin": "export",
            "sha256": digest, "revision": f"sha256:{digest}",
        }
        if (staging / "adapter_config.json").is_file():
            published["adapter_base"] = model.get("adapter_base") or model
        # Register an export only after the worker can reload it with its pinned inputs.
        verified = self._load_model(published, limits)
        tokenizer_sha = tokenizer_digest(verified.tokenizer)
        del verified
        self._check_cancel(run_id)
        final = directory / "model"
        staging.rename(final)
        published.update(path=str(final), tokenizer_sha256=tokenizer_sha,
                         tokenizer_revision=f"sha256:{tokenizer_sha}")
        result = {
            "final_model_id": artifact_id,
            "final_train_loss": _metric(output.final_train_loss),
            "best_eval_loss": _metric(output.best_eval_loss),
            "export_path": str(final.relative_to(self.workspace)),
        }
        if provenance is not None and output.final_eval_loss is not None:
            result["validation"] = {**provenance, **_loss_report(output.final_eval_loss)}
        return result, published

    def _evaluate(self, run_id, payload, directory):
        model = payload["model"]
        settings = payload["settings"]
        limits = payload.get("limits", {})
        dataset = payload["dataset"]
        path = directory / "evaluation.jsonl"
        self._phase(run_id, "preparing")
        row_count = self._pin_dataset(dataset, path, limits)
        self._phase(run_id, "loading_model")
        chat = self._load_model(model, limits)
        self._phase(run_id, "evaluating")
        result = chat.eval(
            str(path),
            GleefulEvalArgs(
                bs=settings["eval_batch_size"], out_dir=str(directory),
                run_name="evaluation", seed=settings["seed"],
            ),
            tok_args=CHATTokArgs(max_len=settings["max_sequence_tokens"]),
        )
        self._check_cancel(run_id)
        return {
            **self._provenance(model, dataset, settings["max_sequence_tokens"], row_count),
            **_loss_report(result.loss),
        }

    def _reply(self, run_id, payload):
        model = payload["model"]
        self._phase(run_id, "loading_model")
        limits = payload.get("limits", {})
        chat = self._load_model(model, limits, cache_reply=True)
        self._phase(run_id, "generating")
        messages = payload["messages"]
        requested = payload["max_new_tokens"]
        try:
            prompt = chat.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            )
            prefix_tokens = len(prompt["input_ids"])
        except Exception as exc:
            raise ServiceError("invalid_messages", "The messages do not match the model's chat template.") from exc
        context_limit = model.get("max_sequence_tokens") or limits.get("max_sequence_tokens", 4096)
        available = context_limit - prefix_tokens
        if available <= 0:
            raise ServiceError("invalid_messages", "The messages fill the model's context window.")
        result = chat(messages, CHATCallArgs(max_len=min(requested, available)))
        self._check_cancel(run_id)
        return {"text": result.text, "model_id": model["id"], "model_revision": model["revision"]}

    def process_one(self):
        job = self.store.claim(self.id)
        if job is None:
            return False
        run_id = job["run_id"]
        directory = self.artifacts / run_id
        try:
            self._check_cancel(run_id)
            kind = job["kind"]
            payload = job["payload"]
            if kind == "reply":
                result, published = self._reply(run_id, payload), None
            elif kind == "preflight":
                if payload["probe"]:
                    self._reply_model = None
                result, published = self._preflight(run_id, payload, directory), None
            elif kind in {"finetune", "evaluation"}:
                self._reply_model = None
                directory.mkdir()
                if kind == "finetune":
                    result, published = self._finetune(run_id, payload, directory)
                else:
                    result, published = self._evaluate(run_id, payload, directory), None
            else:
                raise ServiceError("unknown_run_kind", "The worker does not support this run kind.")
        except _Cancelled:
            snapshot = self.store.finish(run_id, self.id)
        except ServiceError as exc:
            snapshot = self.store.finish(run_id, self.id, error=exc.to_dict())
        except torch.OutOfMemoryError:
            _LOGGER.exception("Run %s ran out of device memory.", run_id)
            snapshot = self.store.finish(run_id, self.id, error={
                "code": "device_out_of_memory", "message": "The run exceeded available device memory.",
                "retryable": False,
            })
        except Exception:
            _LOGGER.exception("Worker failed while running %s.", run_id)
            snapshot = self.store.finish(run_id, self.id, error={
                "code": "worker_error", "message": "Execution failed. Inspect the local worker logs.",
                "retryable": False,
            })
        else:
            snapshot = self.store.finish(run_id, self.id, result=result, model=published)
        if snapshot["state"] != "succeeded":
            self._discard_export(directory)
        return True


def run_forever(workspace: str | Path, *, poll_interval: float = 0.1):
    """Process queued runs until the worker is stopped by its operator."""
    if poll_interval <= 0:
        raise ValueError("poll_interval must be positive")
    workspace = Path(workspace).resolve(strict=True)
    device = _device()
    work_directory = workspace / ".gleeful"
    if work_directory.is_symlink():
        raise ServiceError("invalid_workspace", "The worker control directory must not be a symlink.")
    work_directory.mkdir(mode=0o700, exist_ok=True)
    lock_path = work_directory / "worker.lock"
    if lock_path.is_symlink():
        raise ServiceError("invalid_workspace", "The workspace lock must not be a symlink.")
    workspace_lock = FileLock(lock_path, timeout=0)
    try:
        with workspace_lock, _device_lock(device):
            worker = _Worker(workspace, device)
            worker.recover()
            print(f"Gleeful Transformer MCP worker ready on {device} for {workspace}", file=sys.stderr, flush=True)
            while True:
                if not worker.process_one():
                    sleep(poll_interval)
    except Timeout as exc:
        raise ServiceError("device_busy", "A worker already holds this workspace or device.", retryable=True) from exc
