# Chat

## Initialization

`GleefulChat` loads a causal language model from a Hugging Face model ID or a local directory. You can also pass a loaded model with its tokenizer. The tokenizer needs a chat template, which determines the supported roles and how messages are formatted.

The text chat loader uses Transformers' `AutoModelForCausalLM`. It can load instruction-tuned checkpoints such as Qwen2.5 and Qwen3, Llama 2 Chat and Llama 3 Instruct, and Gemma and Gemma 2 instruction-tuned models. Check the individual checkpoint for a chat template and supported message roles.

For a local Qwen4 snapshot, keep `tokenizer-compat/` in the model directory so Gleeful can load the chat and response templates.

## Call

Pass a prompt string or a list of messages with `role` and `content`. The call returns a `CHATResult` with the reply in `text`.

```python
from gleefultransformer import CHATCallArgs, GleefulChat

chat = GleefulChat(model_name="HuggingFaceTB/SmolLM2-360M-Instruct")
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
