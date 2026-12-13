import json
from typing import Annotated, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from .errors import ServiceError
from .service import RunService

Identifier = Annotated[str, Field(min_length=1, max_length=128)]
Cursor = Annotated[str, Field(max_length=512)]
PageLimit = Annotated[int, Field(ge=1, le=100)]
SequenceLimit = Annotated[int, Field(ge=2, le=32768)]
PositiveInt = Annotated[int, Field(ge=1)]
NonnegativeInt = Annotated[int, Field(ge=0)]
HubReference = Annotated[str, Field(min_length=1, max_length=256)]
Operation = Literal["finetune", "evaluation", "reply", "preflight"]
Role = Literal["train", "validation", "test"]
State = Literal[
    "queued", "running", "cancel_requested", "succeeded", "failed", "cancelled", "interrupted"
]


class StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class LoRARecipe(StrictInput):
    rank: Annotated[int, Field(ge=1, le=128)] = 8
    alpha: Annotated[int, Field(ge=1, le=512)] = 16
    target_modules: Annotated[list[Identifier], Field(min_length=1, max_length=32)] | None = None


class ModelSource(StrictInput):
    repo_id: HubReference
    revision: HubReference | None = None


class DatasetSource(ModelSource):
    files: Annotated[list[HubReference], Field(min_length=1, max_length=32)]
    train_rows: PositiveInt
    validation_rows: NonnegativeInt = 0
    prompt_column: HubReference = "prompt"
    response_column: HubReference = "text"


class Recipe(StrictInput):
    model_id: Identifier
    train_dataset_id: Identifier
    max_steps: PositiveInt | None = None
    epochs: PositiveInt | None = None
    validation_dataset_id: Identifier | None = None
    max_sequence_tokens: SequenceLimit | None = None
    batch_size: PositiveInt | None = None
    eval_batch_size: PositiveInt | None = None
    gradient_accumulation_steps: PositiveInt | None = None
    log_steps: PositiveInt | None = None
    eval_steps: NonnegativeInt | None = None
    checkpoint_steps: NonnegativeInt | None = None
    lora: LoRARecipe | None = None
    quantization: Literal["nf4"] | None = None
    model_source: ModelSource | None = None
    dataset_source: DatasetSource | None = None


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    role: Annotated[str, Field(min_length=1, max_length=64)]
    content: Annotated[str, Field(min_length=1, max_length=16384)]


class ModelProfile(BaseModel):
    model_id: str
    revision: str
    origin: str
    capabilities: list[str]
    tokenizer_revision: str | None
    max_sequence_tokens: int | None


class DatasetSplit(BaseModel):
    dataset_id: str
    revision: str | None
    display_name: str
    role: Role | None
    format: Literal["chat_jsonl"]
    row_count: int | None


class ModelCatalog(BaseModel):
    items: list[ModelProfile]


class DatasetCatalog(BaseModel):
    items: list[DatasetSplit]


class DatasetCheck(BaseModel):
    dataset_id: str
    model_id: str
    valid: bool
    row_count: int | None = None
    sha256: str | None = None
    bytes: int | None = None
    min_tokens: int | None = None
    max_tokens: int | None = None
    total_tokens: int | None = None
    over_limit: int | None = None
    max_sequence_tokens: int | None = None
    issues: list[dict[str, JsonValue]]


class Progress(BaseModel):
    current_step: int | None = None
    total_steps: int | None = None


class RunError(BaseModel):
    code: str
    message: str
    retryable: bool


class EvaluationMetrics(BaseModel):
    tokenizer_revision: str | None
    dataset_id: str
    dataset_revision: str
    max_sequence_tokens: int
    row_count: int
    loss: float | None
    step: int | None = None
    warnings: list[str] | None = None


class EvaluationReport(EvaluationMetrics):
    model_id: str
    model_revision: str


class TrainingValidationReport(EvaluationMetrics):
    input_model_id: str
    input_model_revision: str


class FineTuneResult(BaseModel):
    final_model_id: str
    final_train_loss: float | None
    best_eval_loss: float | None
    export_path: str | None = None
    validation: TrainingValidationReport | None = None


class PreflightIssue(RunError):
    severity: Literal["error", "warning"]


class SequenceCheck(BaseModel):
    max_sequence_tokens: int
    over_limit: int


class PreflightDataset(SequenceCheck):
    dataset_id: str
    sha256: str
    rows: int
    bytes: int
    min_tokens: int
    p95_tokens: int
    max_tokens: int
    total_tokens: int
    smaller_limit: SequenceCheck | None = None


class PreflightSettings(BaseModel):
    max_sequence_tokens: int
    max_steps: int
    batch_size: int
    gradient_accumulation_steps: int
    effective_batch_size: int
    eval_batch_size: int
    training_precision: str
    quantization: Literal["nf4"] | None = None


class PreflightDisk(BaseModel):
    free_bytes: int
    minimum_dataset_bytes: int


class PreflightProbe(BaseModel):
    status: Literal["skipped", "passed", "failed"]
    optimizer_steps: int = 0
    training_loss: float | None = None
    memory_metric: Literal["cuda_peak_allocated", "mps_sampled_driver_allocated"] | None = None
    baseline_bytes: int | None = None
    peak_bytes: int | None = None


class PreflightReport(BaseModel):
    ready: bool
    device: str
    device_name: str | None = None
    device_memory_available_bytes: int | None = None
    device_memory_capacity_bytes: int | None = None
    model_revision: str | None = None
    tokenizer_revision: str | None = None
    settings: PreflightSettings | None = None
    train: PreflightDataset | None = None
    validation: PreflightDataset | None = None
    overlapping_prompts: int | None = None
    disk: PreflightDisk | None = None
    issues: list[PreflightIssue]
    probe: PreflightProbe


class Reply(BaseModel):
    text: str
    model_revision: str


class RunSnapshot(BaseModel):
    run_id: str
    kind: Operation
    state: State
    phase: str
    model_id: str | None
    published_model_id: str | None
    created_at: str
    started_at: str | None
    updated_at: str
    cancel_requested_at: str | None
    finished_at: str | None
    progress: Progress
    metrics: dict[str, JsonValue]
    artifacts: dict[str, JsonValue]
    result: FineTuneResult | EvaluationReport | Reply | PreflightReport | None
    error: RunError | None
    poll_after_ms: int | None
    stop_action: Literal["cancelled_queued", "requested", "already_requested", "already_terminal"] | None = None


class RunPage(BaseModel):
    items: list[RunSnapshot]
    next_cursor: str | None


def _result(result_type, operation, *args, **kwargs):
    try:
        data = operation(*args, **kwargs)
    except ServiceError as exc:
        raise ToolError(json.dumps(exc.to_dict(), ensure_ascii=True)) from exc
    return result_type.model_validate(data)


def create_server(service: RunService) -> MCPServer:
    server = MCPServer(
        "GleefulTransformer",
        title="Gleeful Transformer",
        instructions=(
            "Reuse registered IDs when available. When the user names Hugging Face sources, provide "
            "model_source or dataset_source with IDs for the worker to download and register them in the workspace. "
            "Set lora for adapter training, optionally with quantization=nf4. "
            "Use gleeful_submit_preflight to check a fine-tuning recipe on the worker's device. "
            "Submit once and poll by run ID, including during source preparation. "
            "Evaluate the exported model on the same held-out split before comparing it."
        ),
    )

    @server.tool()
    def gleeful_find_model_profiles() -> ModelCatalog:
        """List registered and exported chat models and their revisions."""
        return _result(ModelCatalog, service.find_models)

    @server.tool()
    def gleeful_find_dataset_splits() -> DatasetCatalog:
        """List registered chat JSONL splits and their roles."""
        return _result(DatasetCatalog, service.find_datasets)

    @server.tool()
    def gleeful_check_dataset_contract(
        dataset_id: Identifier, model_id: Identifier, max_sequence_tokens: SequenceLimit | None = None,
    ) -> DatasetCheck:
        """Validate a registered split against a pinned model's chat template without loading weights."""
        return _result(DatasetCheck, service.check_dataset, dataset_id, model_id, max_sequence_tokens)

    @server.tool()
    def gleeful_submit_finetune(recipe: Recipe, request_id: Identifier) -> RunSnapshot:
        """Enqueue supervised training, optionally staging Hugging Face inputs. Retry with the same request ID."""
        return _result(
            RunSnapshot, service.submit_finetune, recipe.model_dump(exclude_none=True),
            request_id,
        )

    @server.tool()
    def gleeful_submit_preflight(recipe: Recipe, request_id: Identifier, probe: bool = False) -> RunSnapshot:
        """Enqueue recipe checks on the training worker. Opt in to one optimizer step with probe=true."""
        return _result(RunSnapshot, service.submit_preflight, recipe.model_dump(exclude_none=True), request_id, probe)

    @server.tool()
    def gleeful_submit_dataset_evaluation(
        model_id: Identifier, dataset_id: Identifier, request_id: Identifier,
        max_sequence_tokens: SequenceLimit | None = None,
        eval_batch_size: PositiveInt = 1,
    ) -> RunSnapshot:
        """Enqueue loss evaluation on a registered chat split."""
        return _result(
            RunSnapshot, service.submit_evaluation, model_id, dataset_id, request_id,
            max_sequence_tokens=max_sequence_tokens, eval_batch_size=eval_batch_size,
        )

    @server.tool()
    def gleeful_read_run_snapshot(run_id: Identifier) -> RunSnapshot:
        """Read the latest persisted run state, progress, metrics, and ready artifacts."""
        return _result(RunSnapshot, service.read_run, run_id)

    @server.tool()
    def gleeful_find_experiment_runs(
        kind: Operation | None = None, state: State | None = None, model_id: Identifier | None = None,
        cursor: Cursor | None = None, limit: PageLimit = 20,
    ) -> RunPage:
        """Find recent workspace runs, including terminal failures and published model IDs."""
        return _result(RunPage, service.find_runs, kind, state, model_id, cursor, limit)

    @server.tool()
    def gleeful_request_run_stop(run_id: Identifier) -> RunSnapshot:
        """Cancel a queued run or request a cooperative stop for an active run."""
        return _result(RunSnapshot, service.request_stop, run_id)

    @server.tool()
    def gleeful_reply_to_messages(
        model_id: Identifier, messages: Annotated[list[ChatMessage], Field(min_length=1, max_length=64)],
        max_new_tokens: Annotated[int, Field(ge=1, le=512)],
    ) -> Reply:
        """Return one bounded reply from a registered or exported model using the supplied history."""
        return _result(
            Reply, service.reply, model_id, [message.model_dump() for message in messages], max_new_tokens
        )

    return server
