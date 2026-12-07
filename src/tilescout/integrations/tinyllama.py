"""TinyLlama inference integration."""

from pathlib import Path

import torch

from tilescout.integrations.torch_compile import compiled_attention


def load_model(checkpoint=None):
    from transformers import LlamaConfig, LlamaForCausalLM

    if checkpoint is not None:
        if not Path(checkpoint).is_dir():
            raise ValueError("checkpoint must be a local Hugging Face model directory")
        return LlamaForCausalLM.from_pretrained(checkpoint, local_files_only=True,
                                                dtype=torch.float16).to("cuda").eval()
    # TinyLlama-1.1B dimensions, without downloading the trained checkpoint.
    config = LlamaConfig(hidden_size=2048, intermediate_size=5632, num_hidden_layers=22,
                         num_attention_heads=32, num_key_value_heads=4, vocab_size=32000,
                         max_position_embeddings=2048, rms_norm_eps=1e-5)
    with torch.device("cuda"):
        model = LlamaForCausalLM(config)
    return model.half().eval()


def register_decode(config):
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

    def decode(module, q, k, v, attention_mask, scaling, dropout=0.0, **kwargs):
        if q.shape[-2] != 1 or dropout or (attention_mask is not None and (
                attention_mask.ndim != 4 or attention_mask.dtype != torch.bool
                or attention_mask.shape[1] != 1 or attention_mask.shape[2] != 1)):
            return AttentionInterface()["sdpa"](module, q, k, v, attention_mask,
                                                scaling=scaling, dropout=dropout, **kwargs)
        out = compiled_attention(q, k, v, attention_mask, scaling, False,
                                 config.block_m, config.block_n, config.num_warps, config.num_stages)
        return out.transpose(1, 2), None

    AttentionInterface.register("tilescout_decode", decode)
    AttentionMaskInterface.register("tilescout_decode", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
