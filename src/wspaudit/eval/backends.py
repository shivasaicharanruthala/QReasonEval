"""Generation backends with one interface.

- HFBackend: PyTorch + Transformers. Runs on CPU, ROCm (shows up as "cuda") or CUDA.
  This is also the backend weight edits are made with.
- VLLMBackend: vLLM, for GPU evaluation runs. Loads a model id or a saved (edited) checkpoint folder.

Both build prompts with the model's own chat template, so their outputs are comparable.
"""
from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class Generation:
    text: str
    n_tokens: int
    hit_cap: bool
    seconds: float


def load_tokenizer_and_template(model_id: str):
    """Qwen3.5 ships as a vision-language checkpoint: the card uses AutoProcessor.
    Fall back to AutoTokenizer for text-only models."""
    from transformers import AutoProcessor, AutoTokenizer

    try:
        proc = AutoProcessor.from_pretrained(model_id)
        tok = getattr(proc, "tokenizer", proc)
        return proc, tok
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_id)
        return tok, tok


def build_prompt(templater, question: str, suffix: str, chat_kwargs: dict) -> str:
    content = f"{question}\n\n{suffix}".strip()
    messages = [{"role": "user", "content": [{"type": "text", "text": content}]}]
    plain = [{"role": "user", "content": content}]
    try:
        out = templater.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, **chat_kwargs
        )
    except Exception:
        # Text-only tokenizers expect plain string content.
        out = None
    # Some templates (e.g. Qwen3) accept list content without error but render it as an empty message;
    # fall back to plain string content then. Templates that render the list correctly are unchanged.
    if out is None or content[:64] not in out:
        out = templater.apply_chat_template(plain, add_generation_prompt=True, tokenize=False, **chat_kwargs)
    return out


def load_hf_model(model_id: str, device: str, dtype: str):
    """Try the multimodal class the model card uses, then generic fallbacks."""
    import torch
    import transformers

    torch_dtype = getattr(torch, dtype)
    errors = []
    for cls_name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM"):
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(model_id, dtype=torch_dtype)  # Transformers 5.x name (was torch_dtype)
            return model.to(device).eval()
        except Exception as e:  # noqa: BLE001
            errors.append(f"{cls_name}: {e}")
    raise RuntimeError("could not load model:\n" + "\n".join(errors))


class HFBackend:
    def __init__(self, model_id: str, device: str = "cpu", dtype: str = "bfloat16", model=None):
        self.templater, self.tok = load_tokenizer_and_template(model_id)
        self.model = model if model is not None else load_hf_model(model_id, device, dtype)
        self.device = device

    def generate(self, prompts: list[str], max_new_tokens: int, temperature: float, top_p: float, seed: int):
        import torch

        out = []
        for p in prompts:  # batch size 1 keeps CPU memory flat; GPU runs use vLLM
            torch.manual_seed(seed)
            ids = self.tok(p, return_tensors="pt").to(self.device)
            t0 = time.time()
            with torch.no_grad():
                gen = self.model.generate(
                    **ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    top_p=top_p if temperature > 0 else None,
                )
            new = gen[0, ids["input_ids"].shape[1]:]
            n = int(new.shape[0])
            out.append(Generation(self.tok.decode(new, skip_special_tokens=False), n, n >= max_new_tokens, time.time() - t0))
        return out


class VLLMBackend:
    """vLLM backend. `lora_path` serves a weight edit packaged as a LoRA adapter on top of the
    (possibly quantized) base model, leaving the base weights untouched."""

    def __init__(self, model_id: str, dtype: str = "auto", max_model_len: int = 16384,
                 gpu_memory_utilization: float = 0.88, lora_path: str | None = None, max_lora_rank: int = 8):
        from vllm import LLM

        self.templater, self.tok = load_tokenizer_and_template(model_id)
        kw = dict(model=model_id, dtype=dtype, max_model_len=max_model_len,
                  gpu_memory_utilization=gpu_memory_utilization, seed=0)
        if lora_path:
            kw.update(enable_lora=True, max_lora_rank=max_lora_rank, max_loras=1)
        self.llm = LLM(**kw)
        self.lora_request = None
        if lora_path:
            from vllm.lora.request import LoRARequest
            self.lora_request = LoRARequest("edit", 1, lora_path)

    def generate(self, prompts: list[str], max_new_tokens: int, temperature: float, top_p: float, seed: int,
                 logit_bias: dict[int, float] | None = None, repetition_penalty: float = 1.0,
                 use_lora: bool = True):
        from vllm import SamplingParams

        kw = dict(max_tokens=max_new_tokens, temperature=temperature, top_p=top_p, seed=seed,
                  skip_special_tokens=False, repetition_penalty=repetition_penalty)
        if logit_bias:
            kw["logit_bias"] = logit_bias
        try:
            sp = SamplingParams(**kw)
        except TypeError as e:
            raise RuntimeError(f"this vLLM version rejected a sampling option ({e}); "
                               "if it's logit_bias, apply the marker penalty with a logits processor instead") from e
        t0 = time.time()
        res = self.llm.generate(prompts, sp, lora_request=self.lora_request if use_lora else None)
        per = (time.time() - t0) / max(len(prompts), 1)  # batched, so only an average is meaningful
        out = []
        for r in res:
            o = r.outputs[0]
            n = len(o.token_ids)
            out.append(Generation(o.text, n, n >= max_new_tokens, per))
        return out
