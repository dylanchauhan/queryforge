"""Single Transformers path for all paired GPU comparisons."""
import argparse
import json
from pathlib import Path

from .evaluate import run
from .prompt import DEMO_IDS
from .preflight import check_predictions
from .validate import CLEAN, RAW, read


def load(cfg, cpu=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not cpu and (torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("Expected one BF16 CUDA GPU")
    kw = {"revision": cfg.get("revision")}
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], **kw)
    # TRL tokenizes internally too. Qwen2 does not accept segment IDs.
    tokenizer.model_input_names = ["input_ids", "attention_mask"]
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], torch_dtype=torch.float32 if cpu else torch.bfloat16,
        attn_implementation="sdpa", **kw).to("cpu" if cpu else "cuda")
    return model, tokenizer


def attach(model, path):
    from peft import PeftModel
    merged = PeftModel.from_pretrained(model, str(path), is_trainable=False).merge_and_unload()
    if any("lora_" in key for key, _ in merged.named_parameters()):
        raise RuntimeError("Incomplete adapter merge")
    # PEFT 0.17 can leave the old registry on an otherwise plain model.
    if "peft_config" in vars(merged):
        del merged.peft_config
    return merged


class TransformersWorker:
    def __init__(self, model, tokenizer):
        self.model = model.eval()
        self.tokenizer = tokenizer

    def request(self, text, limit=0):
        import torch
        from transformers import GenerationConfig
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not limit:
            return len(ids), 0, ""
        if len(ids) > 1024:
            raise ValueError("Oversize prompt")
        x = torch.tensor([ids], device=self.model.device)
        cfg = GenerationConfig(max_new_tokens=limit, do_sample=False, num_beams=1,
                               eos_token_id=self.tokenizer.eos_token_id,
                               pad_token_id=self.tokenizer.pad_token_id, use_cache=True)
        with torch.inference_mode():
            y = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                    generation_config=cfg)[0, len(ids):].tolist()
        return len(ids), len(y), self.tokenizer.decode(y, skip_special_tokens=True)


def compare(cfg, out, sft, grpo=None, cpu=False, limit=256):
    """Fresh base then merged deltas. No sampling or mixed inference backends."""
    import torch
    import transformers
    from safetensors import safe_open
    import hashlib
    out.mkdir(exist_ok=True, parents=True)
    stats = Path(sft).parent / "stats.json"
    if stats.exists():
        cfg = dict(cfg, revision=json.loads(stats.read_text())["revision"])
    model, tokenizer = load(cfg, cpu)
    train = {e.id: e for e in read(CLEAN / "sft.jsonl")}
    demos = [train[i] for i in DEMO_IDS]
    rows = read(CLEAN / "validation.jsonl")
    meta = dict(model=cfg["model"], revision=model.config._commit_hash,
                precision=str(model.dtype), engine=transformers.__version__,
                torch=torch.__version__, decoding="greedy", limit=limit, do_sample=False,
                num_beams=1, validation_rows=len(rows),
                validation_sha256=hashlib.sha256((CLEAN / "validation.jsonl").read_bytes()).hexdigest())
    for label, path, examples in [("base", None, []), ("few", None, demos),
                                  ("sft", sft, []), ("grpo", grpo, [])]:
        if label == "grpo" and path is None:
            break
        if path:
            weights = Path(path) / "adapter_model.safetensors"
            with safe_open(weights, framework="pt") as f:
                if not f.keys():
                    raise ValueError("Empty adapter")
            meta[label] = hashlib.sha256(weights.read_bytes()).hexdigest()
            model = attach(model, path)
        (out / "environment.json").write_text(json.dumps(meta, indent=2))
        run(TransformersWorker(model, tokenizer), rows, examples, RAW,
            out / f"{label}.jsonl", None, limit=limit, variant=label)
    count = check_predictions(out, rows, limit, include_grpo=grpo is not None)
    labels = "base/few/SFT" if grpo is None else "base/few/SFT/GRPO"
    print(f"Verified {count} paired {labels} predictions", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sft", type=Path, required=True)
    p.add_argument("--grpo", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/sft.json"))
    args = p.parse_args()
    compare(json.loads(args.config.read_text()), args.out, args.sft, args.grpo)
