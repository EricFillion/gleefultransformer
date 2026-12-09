from transformers import PreTrainedModel, PreTrainedTokenizer

from gleefultransformer._core.exceptions import GleefulInferenceError


def get_pad_eos(tokenizer: PreTrainedTokenizer, model: PreTrainedModel):
    if tokenizer.pad_token_id is not None:
        pad_id = tokenizer.pad_token_id
    elif tokenizer.eos_token_id is not None:
        pad_id = tokenizer.eos_token_id
    else:
        raise GleefulInferenceError(
            "Tokenizer doesn't have a pad_token_id or eos_token_id token"
        )

    generation_config = getattr(model, "generation_config", None)
    eos_id = getattr(generation_config, "eos_token_id", None)
    if eos_id is None:
        eos_id = model.config.eos_token_id
    if eos_id is None:
        eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise GleefulInferenceError(
            "The model and the tokenizer don't define an eos_token_id"
        )
    return pad_id, eos_id
