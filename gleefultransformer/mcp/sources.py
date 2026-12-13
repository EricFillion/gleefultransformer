"""Stage pinned Hugging Face inputs for a workspace fine-tune."""

import hashlib
import json
import os
import re
import shutil
from contextlib import ExitStack
from fnmatch import fnmatchcase
from glob import escape
from pathlib import Path, PurePosixPath
from random import Random
from tempfile import NamedTemporaryFile, TemporaryDirectory

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HFValidationError
from pyarrow import ArrowException, parquet

from .errors import ServiceError
from .registry import Registry, _ID, _bounded_int, _json_bytes, _recipe_quantization, user_prompt


def validate_sources(recipe, limits):
    _recipe_quantization(recipe)
    for name in ("model_id", "train_dataset_id", "validation_dataset_id"):
        value = recipe.get(name)
        if (value is not None or name != "validation_dataset_id") and (
            not isinstance(value, str) or not _ID.fullmatch(value)
        ):
            raise ServiceError("invalid_recipe", f"{name} must be a valid registry ID.")
    if recipe.get("max_steps") is not None:
        if recipe.get("epochs") is not None:
            raise ServiceError("invalid_recipe", "Choose either epochs or max_steps.")
        _bounded_int(recipe["max_steps"], "max_steps", 1, limits["max_steps"])
    source = recipe.get("dataset_source")
    if source is not None:
        _bounded_int(source["train_rows"], "train_rows", 1, limits["max_dataset_rows"])
        held_out = _bounded_int(source.get("validation_rows", 0), "validation_rows", 0, limits["max_dataset_rows"])
        if held_out and recipe.get("validation_dataset_id") in (None, recipe["train_dataset_id"]):
            raise ServiceError("invalid_recipe", "Generated validation rows require a separate validation_dataset_id.")


def _location(workspace, *parts):
    path = workspace.joinpath(*parts)
    if path.is_symlink() or not path.resolve().is_relative_to(workspace):
        raise ServiceError("path_outside_workspace", "Download and split paths must stay inside the workspace.")
    return path


def _repo(source, kind):
    info = HfApi().repo_info(
        source["repo_id"], repo_type=kind, revision=source.get("revision"), files_metadata=True,
    )
    if not info.sha or not re.fullmatch(r"[0-9a-f]{40,64}", info.sha):
        raise ServiceError("source_unavailable", "Hugging Face did not return a pinned commit for the source.")
    files = {
        sibling.rfilename: sibling.size for sibling in info.siblings or ()
        if not PurePosixPath(sibling.rfilename).is_absolute()
        and ".." not in PurePosixPath(sibling.rfilename).parts
    }
    return info.sha, files


def _download(workspace, source, kind, revision, files, destination, sizes):
    paths = [_location(workspace, destination, name) for name in files]
    destination.mkdir(parents=True, exist_ok=True)
    missing_bytes = sum(sizes[name] or 0 for name, path in zip(files, paths, strict=True) if not path.is_file())
    free_bytes = shutil.disk_usage(destination).free
    if missing_bytes > free_bytes:
        raise ServiceError("insufficient_disk", f"The {kind} download needs at least {missing_bytes} bytes, "
                           f"but its destination has {free_bytes} bytes free.", True)
    cache = _location(workspace, "cache", "hub")
    snapshot_download(
        source["repo_id"], repo_type=kind, revision=revision, allow_patterns=[escape(name) for name in files],
        local_dir=destination, cache_dir=cache,
    )
    for path in paths:
        if not _location(workspace, path).is_file():
            raise ServiceError("source_unavailable", "A selected Hugging Face file did not download.")


def _add_entry(document, section, entry):
    for current in document.setdefault(section, []):
        if current["id"] == entry["id"]:
            if section == "models" and current.get("trust_remote_code") is True:
                raise ServiceError("invalid_recipe", "Use the registered model ID without model_source for a trusted model.")
            if any(current.get(key) != value for key, value in entry.items()):
                raise ServiceError("invalid_recipe", f"Registry ID {entry['id']} already refers to a different input.")
            return
    document[section].append(entry)


def _model(workspace, document, recipe, limits, phase):
    source = recipe["model_source"]
    revision, files = _repo(source, "model")
    root_files = [name for name in files if "/" not in name]
    weights = [name for name in root_files if name.endswith(".safetensors")]
    extras = (".json", ".jinja", ".model", ".txt", ".tiktoken", ".bpe")
    unused_index = "pytorch_model.bin.index.json" if weights else "model.safetensors.index.json"
    if not weights:
        weights = [name for name in root_files if name.startswith("pytorch_model") and name.endswith(".bin")]
    selected = sorted(weights + [name for name in root_files if name.endswith(extras) and name != unused_index])
    if not weights or "config.json" not in selected or "adapter_config.json" in selected:
        raise ServiceError("invalid_model", "The source must provide a complete base checkpoint at the repository root.")
    if len(selected) > limits["max_model_files"] or sum(files[name] or 0 for name in selected) > limits["max_model_bytes"]:
        raise ServiceError("asset_too_large", "The Hugging Face checkpoint exceeds the workspace model limits.")
    destination = _location(workspace, "models", recipe["model_id"], revision)
    _add_entry(document, "models", {
        "id": recipe["model_id"], "path": str(destination.relative_to(workspace)), "revision": revision,
    })
    if not all(_location(workspace, destination, name).is_file() for name in selected):
        phase("downloading_model")
        _download(workspace, source, "model", revision, selected, destination, files)


def _source_rows(root, files, source):
    prompt_column, response_column = source.get("prompt_column", "prompt"), source.get("response_column", "text")
    for name in files:
        path = root / name
        if path.suffix == ".parquet":
            with parquet.ParquetFile(path) as table:
                columns = ["messages"] if "messages" in table.schema.names else [prompt_column, response_column]
                if not set(columns) <= set(table.schema.names):
                    raise ServiceError("invalid_dataset", "The source is missing the selected prompt or response column.")
                for batch in table.iter_batches(batch_size=128, columns=columns):
                    yield from batch.to_pylist()
        else:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)


def _write_splits(source_root, files, source, outputs, registry, check_cancel):
    train_count, valid_count = source["train_rows"], source.get("validation_rows", 0)
    roles = ["train"] * train_count + ["validation"] * valid_count
    Random(42).shuffle(roles)
    prompt_column, response_column = source.get("prompt_column", "prompt"), source.get("response_column", "text")
    seen = set()
    sizes = dict.fromkeys(outputs, 0)
    with ExitStack() as stack:
        streams = {role: stack.enter_context(path.open("wb")) for role, path in outputs.items()}
        for index, row in enumerate(_source_rows(source_root, files, source)):
            if index % 128 == 0:
                check_cancel()
            if not isinstance(row, dict):
                continue
            messages = row.get("messages")
            if messages is None:
                messages = [{"role": "user", "content": row.get(prompt_column)},
                            {"role": "assistant", "content": row.get(response_column)}]
            line = _json_bytes({"messages": messages}) + b"\n"
            if len(line) > registry.limits["max_row_bytes"]:
                continue
            try:
                messages = registry._messages(line, index + 1, require_assistant=True)
            except ServiceError:
                continue
            prompt = user_prompt(messages)
            key = hashlib.sha256(_json_bytes(prompt)).digest()
            if not prompt or key in seen:
                continue
            role = roles[len(seen)]
            seen.add(key)
            sizes[role] += len(line)
            if sizes[role] > registry.limits["max_dataset_bytes"]:
                raise ServiceError("dataset_too_large", "The converted split exceeds the workspace dataset byte limit.")
            streams[role].write(line)
            if len(seen) == len(roles):
                return
    raise ServiceError("invalid_dataset", "The selected source files do not contain enough distinct chat prompts.")


def _datasets(workspace, document, recipe, registry, phase, check_cancel):
    source = recipe["dataset_source"]
    revision, available = _repo(source, "dataset")
    files = sorted(name for name in available if name.endswith((".parquet", ".jsonl"))
                   and any(fnmatchcase(name, pattern) for pattern in source["files"]))
    if not files:
        raise ServiceError("invalid_dataset", "No Parquet or JSONL files match the source selection.")
    source_key = hashlib.sha256(_json_bytes([source["repo_id"], revision, files])).hexdigest()[:24]
    split_key = hashlib.sha256(_json_bytes([source_key, source])).hexdigest()[:24]
    raw = _location(workspace, "data", "source", source_key)
    split_dir = _location(workspace, "data", "splits", split_key)
    ids = {"train": recipe["train_dataset_id"]}
    if source.get("validation_rows", 0):
        ids["validation"] = recipe["validation_dataset_id"]
    for role, dataset_id in ids.items():
        _add_entry(document, "datasets", {
            "id": dataset_id, "path": str((split_dir / f"{role}.jsonl").relative_to(workspace)), "role": role,
        })
    if all(_location(workspace, split_dir, f"{role}.jsonl").is_file() for role in ids):
        return
    if not all(_location(workspace, raw, name).is_file() for name in files):
        phase("downloading_dataset")
        _download(workspace, source, "dataset", revision, files, raw, available)
    phase("converting_dataset")
    split_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=split_dir.parent) as temporary:
        staging = Path(temporary)
        _write_splits(raw, files, source, {role: staging / f"{role}.jsonl" for role in ids}, registry, check_cancel)
        check_cancel()
        staging.rename(split_dir)


def prepare_sources(workspace, recipe, phase, check_cancel):
    registry = Registry(workspace)
    validate_sources(recipe, registry.limits)
    manifest = _location(workspace, "registry.json")
    original = manifest.read_bytes() if manifest.exists() else None
    document = json.loads(original) if original is not None else {"version": 1}
    try:
        if recipe.get("model_source") is not None:
            _model(workspace, document, recipe, registry.limits, phase)
        if recipe.get("dataset_source") is not None:
            _datasets(workspace, document, recipe, registry, phase, check_cancel)
        Registry._read_records(document.get("models", []), "model")
        Registry._read_records(document.get("datasets", []), "dataset")
        check_cancel()
        with NamedTemporaryFile(dir=workspace, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(json.dumps(document, indent=2).encode() + b"\n")
                stream.flush()
                if (manifest.read_bytes() if manifest.exists() else None) != original:
                    raise ServiceError("asset_changed", "The workspace registry changed while sources were preparing.")
                os.replace(temporary, manifest)
            finally:
                temporary.unlink(missing_ok=True)
    except (OSError, ValueError, ArrowException, HFValidationError) as exc:
        raise ServiceError("source_unavailable", "Could not download or convert the selected Hugging Face sources.") from exc
    return Registry(workspace)
