# Gleeful Transformer MCP

Use a local MCP client to evaluate chat models, run supervised fine-tunes, and ask a registered or exported model to reply. The client starts `gleeful-mcp` and communicates with it over stdio, a standard MCP transport. The separate `gleeful-mcp-worker` runs model jobs and stores their progress in the workspace, so jobs can continue if the client disconnects.

## Install and create a workspace

Follow the [installation quickstart](index.md#install) and keep the Python environment active. The standard installation includes MCP. Set the workspace path to a new directory for this example.

```sh
GLEEFUL_WORKSPACE="$HOME/gleeful-mcp-workspace"
mkdir -p "$GLEEFUL_WORKSPACE"/models "$GLEEFUL_WORKSPACE"/data
```

To let the worker download and register the model and dataset, [connect the client](#connect) and [submit Hugging Face sources](#fine-tune-from-hugging-face-sources). To register files you already have, use the manual example below.

Place a complete local causal model checkpoint under the workspace. Use its chat template for conversation datasets. Inkling 2 Mini Base uses Gleeful's text completion template and loads its packed expert weights as trainable floating-point weights. The following command downloads one pinned snapshot and selects the files the Transformers loader needs. [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/main/en/guides/cli) · [SmolLM2-135M-Instruct snapshot](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)

```sh
hf download HuggingFaceTB/SmolLM2-135M-Instruct \
  config.json generation_config.json model.safetensors tokenizer.json \
  tokenizer_config.json special_tokens_map.json merges.txt vocab.json \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac \
  --local-dir "$GLEEFUL_WORKSPACE/models/smollm2-v1"
```

Create the workspace registry and three one-row JSONL files for the smoke test. The registry paths are relative to the workspace. Each line contains a conversation with a `messages` list, and each message has a `role` and string `content`. Use separate examples for training, validation during training, and the final comparison.

```sh
(
set -eC
cat > "$GLEEFUL_WORKSPACE/registry.json" <<'JSON'
{
  "version": 1,
  "models": [
    {
      "id": "smollm2-v1",
      "path": "models/smollm2-v1",
      "revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac"
    }
  ],
  "datasets": [
    {"id": "train-v1", "path": "data/train.jsonl", "role": "train"},
    {"id": "valid-v1", "path": "data/validation.jsonl", "role": "validation"},
    {"id": "test-v1", "path": "data/test.jsonl", "role": "test"}
  ]
}
JSON

cat > "$GLEEFUL_WORKSPACE/data/train.jsonl" <<'JSONL'
{"messages":[{"role":"user","content":"What planet do we live on?"},{"role":"assistant","content":"We live on Earth."}]}
JSONL

cat > "$GLEEFUL_WORKSPACE/data/validation.jsonl" <<'JSONL'
{"messages":[{"role":"user","content":"Is the Sun a star?"},{"role":"assistant","content":"Yes. The Sun is a star."}]}
JSONL

cat > "$GLEEFUL_WORKSPACE/data/test.jsonl" <<'JSONL'
{"messages":[{"role":"user","content":"Which planet is famous for its rings?"},{"role":"assistant","content":"Saturn is famous for its rings."}]}
JSONL
)
```

Keep model and dataset contents fixed under their registered IDs. When you replace a snapshot or split, give it a new ID. The server reads updated registry entries on the next tool call.

### Models that require custom code

A workspace operator can set `"trust_remote_code": true` on an individual model in `registry.json`. Review the checkpoint's Python files and stage the complete pinned snapshot, including its model code, under the workspace first. Give each custom-code snapshot a distinct directory name so Transformers can keep its cached Python modules separate. For example, this local entry enables Nanbeige4.3-3B.

```json
{
  "id": "nanbeige4-3-3b",
  "path": "models/nanbeige4-3-3b",
  "revision": "2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12",
  "trust_remote_code": true
}
```

Use that registered ID in MCP calls. The flag defaults to `false`. It is a local registry setting and cannot be set in a tool recipe or a Hugging Face source request. The checkpoint’s auto-class references must point to code in its local snapshot. Opted-in code runs with the server or worker's permissions. Queued jobs and exports carry the approval for their pinned inputs.

## Connect

Start one worker in a terminal and leave it running. It uses the local device and processes one job at a time. The workspace and device locks prevent another worker from taking the same job or device.

```sh
gleeful-mcp-worker --workspace "$GLEEFUL_WORKSPACE"
```

In your MCP client, add a local stdio server named `gleeful`. Set its command to the absolute path of `gleeful-mcp` in the installed Python environment. Pass `--workspace` followed by the same absolute workspace path you used for the worker. Run `command -v gleeful-mcp` in that environment to find the executable.

If your client uses `mcpServers` JSON, use this example and replace both paths.

```json
{
  "mcpServers": {
    "gleeful": {
      "type": "stdio",
      "command": "/absolute/path/to/.venv/bin/gleeful-mcp",
      "args": ["--workspace", "/absolute/path/to/mcp-workspace"]
    }
  }
}
```

Open a client session and call `gleeful_find_model_profiles` to check that the connection works and your models are listed.

## Fine-tune from Hugging Face sources

After connecting the server and worker, you can ask your assistant to fine-tune a named Hugging Face model on a named dataset. It can include `model_source` and `dataset_source` directly in `gleeful_submit_finetune`. Use the existing registry IDs when the inputs are already present. The worker resolves sources to commits, downloads selected files into the workspace, creates disjoint chat JSONL splits, and registers the inputs before training. Poll the returned run ID through downloading, conversion, and training.

```json
{
  "recipe": {
    "model_id": "smollm2-135m",
    "model_source": {"repo_id": "HuggingFaceTB/SmolLM2-135M-Instruct"},
    "train_dataset_id": "wikihow-train",
    "validation_dataset_id": "wikihow-validation",
    "dataset_source": {
      "repo_id": "HuggingFaceTB/cosmopedia",
      "files": ["data/wikihow/*.parquet"],
      "train_rows": 100,
      "validation_rows": 20
    },
    "epochs": 1,
    "max_sequence_tokens": 2300,
    "lora": {"rank": 8, "alpha": 16}
  },
  "request_id": "wikihow-tutorial-v1"
}
```

Install `gleefultransformer[qlora]` in the worker environment to enable LoRA. Inkling 2 Mini Base defaults to `q_proj.linear` and `v_proj.linear`. Nanbeige4.3-3B defaults to `q_proj` and `v_proj`. Other models use PEFT defaults. Supply `target_modules` to choose the model modules explicitly. Add `"quantization": "nf4"` to the recipe alongside `lora` to load the base with bitsandbytes NF4 on CUDA or Apple Silicon running macOS 14 or later with MPS. On MPS the worker uses BF16 compute and keeps frozen floating-point weights in BF16. The memory requirement depends on which layers bitsandbytes can quantize.

The worker exports the adapter and keeps a reference to the pinned base checkpoint so the export can be evaluated or used for replies.

Choose Parquet or JSONL files that contain chat `messages` or prompt and response columns. The default columns are `prompt` and `text`. Set `prompt_column` and `response_column` for other names. The worker assigns distinct user prompts to the requested splits and checks sequence length against the model's chat template before training. Set `revision` on either source to select a specific commit. Models, raw data, converted splits, and the Hub cache go under the worker's workspace.

## Check a recipe before training

Submit the same recipe you plan to train with to `gleeful_submit_preflight`. The tool returns a run ID. Poll it with `gleeful_read_run_snapshot` and use `result.ready` to decide whether the recipe passed. A preflight run can complete successfully and report issues that prevent training. Check `result.issues` for details. Reuse the same request ID when retrying an identical preflight. Use a new ID after changing the recipe or enabling the probe.

```json
{
  "recipe": {
    "model_id": "smollm2-v1",
    "train_dataset_id": "train-v1",
    "validation_dataset_id": "valid-v1",
    "max_steps": 32,
    "max_sequence_tokens": 128,
    "lora": {"rank": 8, "alpha": 16},
    "quantization": "nf4"
  },
  "request_id": "smollm2-check-v1"
}
```

The workspace worker checks its own device, the model files, the workspace disk, and the training and validation splits. On CUDA and Apple Silicon the NF4 check runs a small bitsandbytes operation. For a CPU worker, omit NF4. Dataset results include the longest example, the 95th percentile, the number of rows over the sequence limit, and how many would exceed half the proposed limit. A repeated user prompt across splits raises a warning. The reported disk minimum covers raw dataset copies and padded token files. Allow additional space for caches, exports, and checkpoints.

For recipes with Hugging Face sources, preflight stages the source files and registers the inputs using the same workflow as training. The worker downloads inputs that are missing and checks the destination against known download sizes first. You can then submit the training recipe using just the registered IDs to reuse the revisions that passed preflight. For local registered inputs, the quick checks read model files for verification and validate the tokenizer without loading the checkpoint onto the training device.

Set `"probe": true` alongside `recipe` and `request_id` to load the model and run one optimizer step with the same batch size, gradient accumulation, and padded sequence length. The probe exercises the actual model and LoRA targets. It uses up to one effective batch from the training split and removes its temporary training files. The probe runs without validation, checkpoints, or publication. CUDA reports the allocator peak. MPS reports its recommended working set as capacity and the largest driver allocation sampled around model loading and training as the probe peak. Memory for later steps, evaluation, and export can be higher. If the probe runs out of memory, try its suggested recipe adjustments and check the dataset counts before lowering the sequence limit.

A `queued` snapshot means the preflight is waiting for the workspace worker to claim it. Use `gleeful_find_experiment_runs` to see whether another run is active and confirm that the worker is running if the queue stops moving.

## Run a fine-tuning experiment

The following JSON objects are tool arguments. Your MCP client handles the tool calls.

1. Call `gleeful_find_model_profiles` and `gleeful_find_dataset_splits` with no arguments to list the IDs. Call `gleeful_check_dataset_contract` with `{"dataset_id":"train-v1","model_id":"smollm2-v1","max_sequence_tokens":128}` to review template compatibility and token counts. The checker also works with validation and test splits.
2. Call `gleeful_submit_dataset_evaluation` to establish a baseline. Save the returned `run_id`, then call `gleeful_read_run_snapshot` with that ID until the evaluation finishes.

    ```json
    {
      "model_id": "smollm2-v1",
      "dataset_id": "test-v1",
      "request_id": "smollm2-baseline-v1",
      "max_sequence_tokens": 128
    }
    ```

3. Call `gleeful_submit_finetune` with a model ID, training dataset ID, and request ID. Set `epochs` for full passes or `max_steps` for a fixed optimizer-step budget. The default is one epoch. The validation dataset and sequence limit are optional. The server checks registered inputs before queuing the job. Repeat the same request and request ID after a client timeout to recover the existing run. Use a new request ID if you change the recipe.

    ```json
    {
      "recipe": {
        "model_id": "smollm2-v1",
        "train_dataset_id": "train-v1",
        "validation_dataset_id": "valid-v1",
        "max_steps": 2,
        "max_sequence_tokens": 128
      },
      "request_id": "smollm2-tune-v1"
    }
    ```

4. Reconnect with the same workspace and call `gleeful_read_run_snapshot` with the fine-tune's `run_id`. Use `gleeful_find_experiment_runs` to recover a lost run ID. On success, copy the ID from `artifacts.final_model_id`.
5. Submit another dataset evaluation using the export's ID, `test-v1`, the same `max_sequence_tokens`, and a new request ID. Check that the dataset and tokenizer revisions match the baseline before comparing `result.loss`. Fine-tune validation loss measures the weights at the time of training evaluation, and the base model ID records the input checkpoint. The separate evaluation measures the final exported weights. Both evaluations measure next-token loss over the templated conversation with padding masked.
6. Call `gleeful_reply_to_messages` with the export ID. Supply all the conversation turns needed for the reply. The tool returns `text` and `model_revision`.

    ```json
    {
      "model_id": "REPLACE_WITH_FINAL_MODEL_ID",
      "messages": [{"role": "user", "content": "Which planet is famous for its rings?"}],
      "max_new_tokens": 32
    }
    ```

## Read and stop runs

Run snapshots include state, phase, timestamps, and progress or metrics as they become available. Use `poll_after_ms` for active runs. During training, `metrics.training` reports the latest logged loss and `artifacts.loss_curve` points to the workspace-relative plot when available. The final result includes the workspace-relative `export_path`. Terminal states are `succeeded`, `failed`, `cancelled`, and `interrupted`. Failed runs stay readable and return a structured `error` when available.

The workspace database at `.gleeful/runs.sqlite3` stores messages submitted for reply jobs and the replies they generate. The worker writes run files under `.gleeful/artifacts/`, including copies of the JSONL files used for training and evaluation.

Call `gleeful_request_run_stop` with a `run_id` to cancel queued work. For an active run, the call records `cancel_requested`. Supervised training checks for the request at optimizer-step boundaries. Evaluation and generation honor a stop after the current blocking operation returns. When a replacement worker starts, it marks any abandoned active run as `interrupted`. Submit a fresh run with a new request ID to run it again.

## Limits

By default, a workspace allows 10,000 optimizer steps, 128 MiB and 100,000 rows per split, and 128 GiB each for models and exports. Configure these with `limits` in `registry.json`. The default training sequence limit is 4,096 tokens, up to the model's context length, and the default workspace ceiling is 8,192. Set `max_sequence_tokens` in the recipe to choose a different training limit. Rows over the effective limit are rejected. Exported checkpoints must fit within both `max_model_bytes` and `max_output_bytes`.

Batch size and gradient accumulation default to one. Set `batch_size`, `eval_batch_size`, and `gradient_accumulation_steps` in the recipe to tune them. An attached validation dataset is evaluated at the end by default. Set `eval_steps` for periodic evaluation or `0` to disable it. Set `checkpoint_steps` to save intermediate checkpoints. Loss logging defaults to roughly 100 updates for long runs, and `log_steps` sets the precise cadence.

A workspace accepts up to 32 queued runs. `gleeful_reply_to_messages` accepts up to 512 requested new tokens and only starts when the workspace worker has no queued or running jobs. Generation also respects the model's remaining context. The server waits up to 30 seconds by default. For checkpoints that take longer to load, set `limits.reply_timeout_seconds` in `registry.json` to a value up to 120 seconds.

Use the [Python training guide](chat/train.md) for custom memory management or checkpoint resume.
