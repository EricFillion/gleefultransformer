from functools import cache
from importlib.resources import files
from typing import Optional, Union

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.models.auto.tokenization_auto import get_tokenizer_config

from gleefultransformer._core.exceptions import GleefulLoadModelError, GleefulLoadTokenizerError


@cache
def get_inkling_base_template() -> str:
    return files(__package__).joinpath("inkling_base.jinja").read_text(encoding="utf-8").removesuffix("\n")


def is_inkling2_loop_config(config: PretrainedConfig | None) -> bool:
    return getattr(config, "model_type", None) in {"inkling2_loop", "inkling2_loop_text"}


def apply_model_chat_template(tokenizer: PreTrainedTokenizerBase, config: PretrainedConfig | None) -> None:
    if not getattr(tokenizer, "chat_template", None) and is_inkling2_loop_config(config):
        tokenizer.chat_template = get_inkling_base_template()


def _get_torch_dtype(torch_dtype: str) -> Union[torch.dtype, str]:
    if torch_dtype == "auto":
        return "auto"
    elif torch_dtype == "fp32":
        return torch.float32
    elif torch_dtype == "fp16":
        return torch.float16
    elif torch_dtype == "bf16":
        return torch.bfloat16
    else:
        raise ValueError(
            f"Invalid torch_dtype {torch_dtype}. Provide one of auto, fp32, fp16, or bf16."
        )


def is_inkling2_loop_checkpoint(config: PretrainedConfig) -> bool:
    return config.model_type == "inkling2_loop"


def get_model(
    model_name_path: Union[str, PreTrainedModel],
    trust_remote_code: bool,
    precision,
    *,
    config: Optional[PretrainedConfig] = None,
    **model_kwargs,
) -> PreTrainedModel:
    try:
        if isinstance(model_name_path, PreTrainedModel):
            return model_name_path

        if config is None:
            config = AutoConfig.from_pretrained(
                model_name_path, trust_remote_code=trust_remote_code
            )
        if is_inkling2_loop_checkpoint(config):
            # Load the language tower and let Transformers convert the published expert weights.
            text_config = config.get_text_config()
            eos_token_id = getattr(config, "eos_token_id", None)
            if eos_token_id is not None:
                text_config.eos_token_id = eos_token_id
            config = text_config
            precision = "auto"
        torch_dtype = _get_torch_dtype(precision)

        model = AutoModelForCausalLM.from_pretrained(
            model_name_path,
            config=config,
            trust_remote_code=trust_remote_code,
            dtype=torch_dtype,
            **model_kwargs,
        )

        if (
            config.model_type == "nanbeige"
            and not config.tie_word_embeddings
            and isinstance(getattr(model, "_tied_weights_keys", None), list)
        ):
            # Recent Transformers expects a mapping when saving tied-weight metadata.
            model._tied_weights_keys = {}
        return model

    except Exception as e:
        raise GleefulLoadModelError(f"Failed to load model from '{model_name_path}': {e}")


def _load_tokenizer(
    tokenizer_path: str,
    trust_remote_code: bool,
    *,
    revision: Optional[str] = None,
    local_files_only: bool = False,
):
    try:
        options = {"revision": revision, "local_files_only": local_files_only}
        tokenizer_config = get_tokenizer_config(tokenizer_path, **options)
        if tokenizer_config.get("tokenizer_class") == "Qwen4Tokenizer":
            # Qwen publishes the standard chat and response templates with its fast tokenizer.
            options.update(subfolder="tokenizer-compat", sanitize_control_tokens=True)
        return AutoTokenizer.from_pretrained(
            tokenizer_path, trust_remote_code=trust_remote_code, **options
        )
    except Exception as e:
        raise GleefulLoadTokenizerError(
            f"Failed to load tokenizer from '{tokenizer_path}': {e}"
        ) from e


def get_tokenizer(
    model_name_path: str,
    tokenizer_path: Union[str, PreTrainedTokenizerBase],
    trust_remote_code: bool,
    *,
    revision: Optional[str] = None,
    local_files_only: bool = False,
) -> PreTrainedTokenizerBase:
    if (
        tokenizer_path is None
    ):  # by default we use the same value provided to model_name_path
        tokenizer = _load_tokenizer(
            tokenizer_path=model_name_path,
            trust_remote_code=trust_remote_code,
            revision=revision,
            local_files_only=local_files_only,
        )

    elif isinstance(tokenizer_path, str):
        tokenizer = _load_tokenizer(
            tokenizer_path=tokenizer_path,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )

    elif isinstance(tokenizer_path, PreTrainedTokenizerBase):
        # tokenizer provided directly
        tokenizer = tokenizer_path
        # maybe remove the following code since if an advanced user provides their own tokenizer they might want full control
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
    else:
        raise ValueError(
            "Invalid tokenizer_path. Provide a None, a string or AutoTokenizer"
        )

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<pad>"})

    return tokenizer


def get_model_components(
    model_name_path: Union[str, PreTrainedModel, None],
    trust_remote_code: bool,
    tokenizer_path: Union[str, PreTrainedTokenizerBase],
    precision: str,
):
    tokenizer = get_tokenizer(
        model_name_path=model_name_path,
        tokenizer_path=tokenizer_path,
        trust_remote_code=trust_remote_code,
    )

    if model_name_path is not None:
        model = get_model(
            model_name_path=model_name_path,
            trust_remote_code=trust_remote_code,
            precision=precision,
        )
        config = model.config
    else:
        model = None
        config = None

    return config, tokenizer, model
