"""Chat backends. Every backend exposes
    chat(convs: list[list[{"role","content"}]], temperature, top_p, max_tokens) -> list[str]
and handles a whole batch at once (vLLM batches internally)."""
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor

# vLLM's FlashInfer top-p sampler JIT-compiles a CUDA kernel and needs nvcc (CUDA toolkit).
# Use the plain PyTorch sampler instead so no toolkit is required.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text: str) -> str:
    text = THINK_RE.sub("", text)
    if "</think>" in text:                       # opening tag was in the prompt
        text = text.split("</think>", 1)[1]
    return text.strip()


class VLLMBackend:
    def __init__(self, cfg, seed):
        from vllm import LLM
        self.llm = LLM(model=cfg["model"],
                       tensor_parallel_size=cfg.get("tensor_parallel_size", 1),
                       gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.85),
                       max_model_len=cfg.get("max_model_len", 8192),
                       seed=seed, trust_remote_code=True)
        self.tok = self.llm.get_tokenizer()
        self.tmpl_kwargs = {"enable_thinking": bool(cfg.get("enable_thinking", False))}

    def chat(self, convs, temperature, top_p, max_tokens):
        from vllm import SamplingParams
        prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True,
                                                **self.tmpl_kwargs) for c in convs]
        sp = SamplingParams(temperature=temperature, top_p=top_p if temperature > 0 else 1.0,
                            max_tokens=max_tokens)
        outs = self.llm.generate(prompts, sp, use_tqdm=True)
        return [strip_think(o.outputs[0].text) for o in outs]


class HFBackend:
    def __init__(self, cfg, seed):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(seed)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(cfg["model"], trust_remote_code=True)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg["model"], torch_dtype="auto", device_map="auto", trust_remote_code=True).eval()
        self.bs = int(cfg.get("batch_size", 16))
        self.tmpl_kwargs = {"enable_thinking": bool(cfg.get("enable_thinking", False))}

    def chat(self, convs, temperature, top_p, max_tokens):
        from tqdm import tqdm
        out = []
        for i in tqdm(range(0, len(convs), self.bs), desc="hf generate"):
            texts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True,
                                                  **self.tmpl_kwargs) for c in convs[i:i + self.bs]]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
            kw = dict(max_new_tokens=max_tokens, pad_token_id=self.tok.pad_token_id)
            kw.update(dict(do_sample=True, temperature=temperature, top_p=top_p) if temperature > 0
                      else dict(do_sample=False))
            with self.torch.no_grad():
                gen = self.model.generate(**enc, **kw)
            gen = gen[:, enc["input_ids"].shape[1]:]
            out += [strip_think(t) for t in self.tok.batch_decode(gen, skip_special_tokens=True)]
        return out


class OpenAIBackend:
    """Any OpenAI-compatible server, e.g.  vllm serve Qwen/Qwen3-4B --port 8000"""
    def __init__(self, cfg, seed):
        from openai import OpenAI
        self.client = OpenAI(base_url=cfg.get("base_url"), api_key=cfg.get("api_key", "EMPTY"))
        self.model = cfg["model"]
        self.conc = int(cfg.get("concurrency", 32))
        self.extra = {"chat_template_kwargs": {"enable_thinking": bool(cfg.get("enable_thinking", False))}} \
            if cfg.get("send_template_kwargs", True) else None

    def _one(self, conv, temperature, top_p, max_tokens):
        for attempt in range(5):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=conv, temperature=temperature, top_p=top_p,
                    max_tokens=max_tokens, extra_body=self.extra)
                return strip_think(r.choices[0].message.content or "")
            except Exception as e:  # noqa: BLE001
                if attempt == 4:
                    print(f"[openai] giving up: {e}")
                    return ""

    def chat(self, convs, temperature, top_p, max_tokens):
        with ThreadPoolExecutor(self.conc) as ex:
            return list(ex.map(lambda c: self._one(c, temperature, top_p, max_tokens), convs))


class MockBackend:
    """No model. Random but well-formed outputs, for testing the pipeline end to end.
    Agents follow the answer format; the annotator returns valid JSON."""
    def __init__(self, cfg, seed):
        self.rng = random.Random(seed)

    def chat(self, convs, temperature, top_p, max_tokens):
        out = []
        for c in convs:
            sys = c[0]["content"]
            user = c[-1]["content"]
            if "annotator" in sys:
                out.append(json.dumps({"label": self.rng.choice(["ARGUMENT", "MAJORITY", "SELF_CORRECTION",
                                                                "DEFERENCE", "UNEXPLAINED"]),
                                       "source_agent": "Agent 1", "evidence": "mock", "explanation": "mock"}))
            else:
                letters = re.findall(r"^\(([A-J])\) ", user, re.M) or ["A", "B", "C", "D"]
                a = self.rng.choice(letters)
                out.append(f"Some reasoning ... I am fairly confident.\nAnswer: {a}")
        return out


BACKENDS = {"vllm": VLLMBackend, "hf": HFBackend, "openai": OpenAIBackend, "mock": MockBackend}


def build_backends(models_cfg, seed):
    """Returns {role: (backend, role_cfg)}. A role with `same_as: other` reuses that backend instance."""
    built, out = {}, {}
    for role, cfg in models_cfg.items():
        if "same_as" in cfg:
            continue
        key = json.dumps({k: v for k, v in cfg.items()
                          if k not in ("temperature", "top_p", "max_tokens")}, sort_keys=True)
        if key not in built:
            print(f"[backend] loading {cfg['backend']}:{cfg.get('model')} for role '{role}'")
            built[key] = BACKENDS[cfg["backend"]](cfg, seed)
        out[role] = (built[key], cfg)
    for role, cfg in models_cfg.items():
        if "same_as" in cfg:
            base_backend, base_cfg = out[cfg["same_as"]]
            merged = {**base_cfg, **{k: v for k, v in cfg.items() if k != "same_as"}}
            out[role] = (base_backend, merged)
    return out
