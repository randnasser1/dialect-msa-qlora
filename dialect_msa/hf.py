"""Model loading shared by generate.py and train_qlora.py.

On a T4: fp16 (no bf16), PyTorch SDPA attention (no FlashAttention 2), and
optionally 4-bit NF4 weights with double quantization (QLoRA).
Works with transformers 4.46+ and 5.x.
"""
from __future__ import annotations


def _dtype_kwarg(dtype) -> dict:
    import transformers
    from packaging.version import Version

    # transformers 4.56 renamed torch_dtype to dtype
    key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    return {key: dtype}


def load_base_model(model_name: str, load_in_4bit: bool, trust_remote_code: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kwargs = {"trust_remote_code": trust_remote_code}
    if torch.cuda.is_available():
        kwargs.update(_dtype_kwarg(torch.float16), device_map={"": 0}, attn_implementation="sdpa")
        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    elif load_in_4bit:
        raise SystemExit("4-bit loading needs a CUDA GPU; on CPU pass --no_4bit / --set load_in_4bit=false")
    return AutoModelForCausalLM.from_pretrained(model_name, **kwargs)


def load_tokenizer(model_name: str, padding_side: str, trust_remote_code: bool = False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    tok.padding_side = padding_side
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok
