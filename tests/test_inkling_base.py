"""Offline regression coverage for the Inkling text tower and its packed checkpoint."""

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    Inkling2LoopConfig,
    Inkling2LoopForCausalLM,
    Inkling2LoopTextConfig,
    PreTrainedTokenizerFast,
    TrainingArguments,
)

from gleefultransformer import (
    CHATCallArgs,
    CHATResult,
    CHATTokArgs,
    GleefulChat,
    GleefulTrainArgs,
)

from gleefultransformer.mcp.registry import Registry, tokenizer_digest


@pytest.fixture
def inkling_base(tmp_path, monkeypatch):
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    text_config = Inkling2LoopTextConfig(
        vocab_size=64,
        unpadded_vocab_size=60,
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        sliding_window_size=8,
        d_rel=4,
        rel_extent=8,
        max_position_embeddings=128,
        moe_intermediate_size=16,
        n_routed_experts=2,
        num_experts_per_tok=1,
        layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding"],
        n_layers_per_attn_res_block=1,
        loop_layer_index_start=1,
        loop_layer_index_end=2,
        loop_num_passes=2,
        loop_gate_rank=4,
        eos_token_id=2,
        pad_token_id=0,
    )
    text_model = Inkling2LoopForCausalLM(text_config)
    checkpoint = tmp_path / "inkling-base"
    checkpoint.mkdir()

    # Match the published outer configuration and source tensor names.
    vision_config = Inkling2LoopConfig().vision_config
    vision_config.text_hidden_size = text_config.hidden_size
    config = Inkling2LoopConfig(text_config=text_config, vision_config=vision_config)
    config.architectures = ["Inkling2LoopForConditionalGeneration"]
    config.quantization_config = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    config.save_pretrained(checkpoint)
    weights = {}
    for name, parameter in text_model.state_dict().items():
        source_name = name.replace("model.", "model.llm.", 1)
        source_name = source_name.replace("embed_tokens.embed_norm.", "embed_norm.")
        source_name = source_name.replace("sconv.weight_proj.weight", "sconv.weight_proj")
        weights[source_name] = parameter.contiguous()
    weights["model.llm.unembed.weight"] = torch.nn.functional.pad(weights.pop("lm_head.weight"), (0, 0, 0, 4))

    # Each nibble encodes +1.0 in NVFP4 and the expert and block scales are one.
    expert_prefix = "model.llm.layers.0.mlp.experts."
    experts, rows, columns = weights.pop(expert_prefix + "down_proj").shape
    weights[expert_prefix + "w2_weight"] = torch.full((experts, rows, columns // 2), 0x22, dtype=torch.uint8)
    weights[expert_prefix + "w2_weight_scale"] = torch.ones(experts, rows, columns // 16)
    weights[expert_prefix + "w2_weight_amax"] = torch.ones(experts)
    weights[expert_prefix + "w2_weight_outer_scale_denominator"] = torch.ones(experts)
    save_file(weights, checkpoint / "model.safetensors")

    backend = Tokenizer(
        WordLevel({"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "hello": 3, "world": 4}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[EOS]",
        model_max_length=128,
    ).save_pretrained(checkpoint)
    return checkpoint


def test_inkling_base_text_completion_and_export(tmp_path, inkling_base):
    chat = GleefulChat(inkling_base)
    assert isinstance(chat.model, Inkling2LoopForCausalLM)
    experts = chat.model.model.layers[0].mlp.experts.down_proj
    torch.testing.assert_close(experts, torch.ones_like(experts))
    assert not getattr(chat.config, "quantization_config", None)
    (tmp_path / "registry.json").write_text(json.dumps({
        "models": [{"id": "inkling", "path": inkling_base.name, "revision": "local"}],
    }), encoding="utf-8")
    assert Registry(tmp_path).model("inkling")["tokenizer_sha256"] == tokenizer_digest(chat.tokenizer)
    assert chat.tokenizer.apply_chat_template(
        [{"role": "user", "content": "hello "}],
        add_generation_prompt=True,
        tokenize=False,
    ) == "hello "
    assert isinstance(chat("hello", CHATCallArgs(max_len=2, temp=0)), CHATResult)

    export = tmp_path / "inkling-export"
    chat.save(export)
    reopened = GleefulChat(export)
    assert reopened.tokenizer.chat_template == chat.tokenizer.chat_template
    input_ids = torch.tensor([[3, 4]])
    with torch.inference_mode():
        torch.testing.assert_close(
            reopened.model(input_ids, use_cache=False).logits,
            chat.model(input_ids, use_cache=False).logits,
        )


def test_inkling_default_tokenization_preserves_long_examples(tmp_path, inkling_base):
    chat = GleefulChat(inkling_base)
    chat.tokenizer.model_max_length = 1024
    dataset = tmp_path / "train.jsonl"
    rows = [
        {"messages": [
            {"role": "user", "content": "hello " * prompt_length},
            {"role": "assistant", "content": "world"},
        ]}
        for prompt_length in (1, 600)
    ]
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    output = tmp_path / "tokenized"
    chat.tok(dataset, output, CHATTokArgs(procs=-1))
    details = json.loads((output / "gleeful_details.json").read_text())
    records = [json.loads(line) for line in Path(details["paths"][0]).read_text().splitlines()]

    assert [len(row["input_ids"]) for row in records] == [3, 602]
    assert records[1]["labels"][-1] == chat.tokenizer.eos_token_id

    trainer = chat._make_trainer(TrainingArguments(output_dir=str(tmp_path), use_cpu=True))
    batch = trainer.data_collator(records)
    assert batch["input_ids"].shape == (2, 602)
    assert batch["attention_mask"][0].sum() == 3
    assert torch.all(batch["labels"][0][batch["attention_mask"][0] == 0] == -100)


def test_inkling_base_lora_training_and_export(tmp_path, inkling_base):
    peft = pytest.importorskip("peft")
    chat = GleefulChat(
        inkling_base,
        adapter=peft.LoraConfig(r=2, lora_alpha=4),
    )
    assert chat.model.peft_config["default"].target_modules == {"q_proj.linear", "v_proj.linear"}
    dataset = tmp_path / "train.jsonl"
    dataset.write_text(json.dumps({"messages": [
        {"role": "user", "content": "hello "},
        {"role": "assistant", "content": "world"},
    ]}) + "\n", encoding="utf-8")
    result = chat.train(
        dataset,
        args=GleefulTrainArgs(out_dir=str(tmp_path), max_steps=1, bs=1),
        tok_args=CHATTokArgs(max_len=8, procs=-1),
    )
    assert math.isfinite(result.final_train_loss)

    export = tmp_path / "inkling-lora"
    chat.save(export)
    reopened = GleefulChat(export)
    assert reopened.tokenizer.chat_template == chat.tokenizer.chat_template
    assert reopened.model.peft_config
    input_ids = torch.tensor([[3, 4]])
    with torch.inference_mode():
        torch.testing.assert_close(
            reopened.model(input_ids, use_cache=False).logits,
            chat.model(input_ids, use_cache=False).logits,
        )
