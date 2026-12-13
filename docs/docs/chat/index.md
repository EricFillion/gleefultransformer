# Chat

## Initialization

`GleefulChat` loads a causal language model from a Hugging Face model ID or a local directory. You can also pass a loaded model with its tokenizer. The tokenizer needs a chat template, which determines the supported roles and how messages are formatted.

The text chat loader uses Transformers' `AutoModelForCausalLM`. For other checkpoints, check the architecture, tokenizer template, and supported message roles before testing the training mode you plan to use. Start with SmolLM2-135M-Instruct to check your setup.

For a local Qwen4 snapshot, keep `tokenizer-compat/` in the model directory so Gleeful can load the chat and response templates.

## Inkling 2 Mini Base and Nanbeige4.3-3B

For [Inkling 2 Mini Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base), Gleeful loads the language tower. Transformers dequantizes the published expert weights during loading, so allow memory for the expanded weights. Pass a string to generate a continuation. If the tokenizer has no template, Gleeful reads its packaged text completion template. For fine-tuning, put the text prefix in a user turn and its continuation in an assistant turn, including any leading whitespace in the continuation. This keeps a separator such as a space with the first answer token, so training and generation can tokenize the prompt consistently. Gleeful formats the turns as one text sequence and appends an end-of-text token after the assistant turn. For conversational fine-tuning, provide a tokenizer with the same role template you plan to use at inference. Thinking Machines uses its [role-colon renderer](https://tinker-docs.thinkingmachines.ai/changelog/renderers/) for this Base checkpoint. With automatic tokenization, both Inkling 2 Mini checkpoints use their published context limits. Training batches pad to their longest example. Set `CHATTokArgs(max_len=...)` to use a fixed sequence length. LoRA defaults to `q_proj.linear` and `v_proj.linear` when you omit the targets.

For [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B), use `GleefulChat("Nanbeige/Nanbeige4.3-3B", trust_remote_code=True)` after reviewing the repository's model code. The checkpoint supplies its own chat template. LoRA defaults to `q_proj` and `v_proj` when you omit the targets.

## Call

Pass a prompt string or a list of messages with `role` and `content`. The call returns a `CHATResult` with the reply in `text`.

```python
from gleefultransformer import CHATCallArgs, GleefulChat

chat = GleefulChat(model_name="HuggingFaceTB/SmolLM2-135M-Instruct")
args = CHATCallArgs(max_len=128)
messages = [{"role": "user", "content": "Explain why the sky is blue."}]

result = chat(messages, args=args)
print(result.text)
```

## Stream

`stream()` takes the same arguments and yields `CHATStreamResult` events. Gleeful uses the tokenizer's response template when available. Print events with the `text` marker to display the reply as it arrives.

```python
for event in chat.stream(messages, args=args):
    if event.marker == "text":
        print(event.text, end="", flush=True)
print()
```

See [Inference Arguments](../call-args.md) for sampling options.

## Cohere North Mini Code

For [North Mini Code 1.0](https://huggingface.co/CohereLabs/North-Mini-Code-1.0), use the checkpoint ID `CohereLabs/North-Mini-Code-1.0`. North streams reasoning as `thinking` events, and a regular call returns the answer in `.text`.
