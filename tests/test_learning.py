"""Runs in CPU CI using a tiny local Qwen2 config. No model downloads."""
import json
import sqlite3
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
from queryforge.objective import advantages, clipped_loss


def test_groups_and_clipping():
    rewards = torch.tensor([1., .1, 0., .1, .1, .1, .1, .1])
    a = advantages(rewards)
    assert a[4:].abs().sum() == 0 and abs(a[:4].sum()) < 1e-5
    with pytest.raises(ValueError):
        advantages(rewards[:3])
    lp = torch.log(torch.tensor([[2., 1.], [.5, 1.]])).requires_grad_()
    loss = clipped_loss(lp, torch.zeros_like(lp), torch.tensor([1., -1.]),
                        torch.tensor([[1., 0.], [1., 0.]]))
    assert loss.item() == pytest.approx(-.2)
    loss.backward()
    assert lp.grad.abs().sum() == 0


def test_tiny_pipeline(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import Qwen2Config, Qwen2ForCausalLM, PreTrainedTokenizerFast
    from queryforge import backend, grpo, train
    from queryforge.data import Example, save
    from queryforge.prompt import DEMO_IDS, prompt
    from queryforge.validate import RAW, CLEAN

    torch.set_num_threads(1)
    cfg = json.loads(Path("configs/sft.json").read_text())
    rl = json.loads(Path("configs/grpo.json").read_text())
    monkeypatch.chdir(tmp_path)
    vocab = {s: i for i, s in enumerate(["<pad>", "<unk>", "<|im_end|>", "<|im_start|>",
                                          "SELECT", "1", "FROM", "a", "COUNT", "id"])}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", unk_token="<unk>",
                                 eos_token="<|im_end|>", additional_special_tokens=["<|im_start|>"])
    tok.save_pretrained("tiny")
    torch.manual_seed(42)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=32,
        intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
        num_key_value_heads=2, eos_token_id=2, pad_token_id=0, bos_token_id=3))
    model.save_pretrained("tiny")
    cfg.update(model="tiny", completion=6, batch=1, accumulate=1, rank=2)
    RAW.mkdir(parents=True)
    sqlite3.connect(RAW / "db.sqlite").close()

    def row(uid):
        return Example(uid, "spider", "db", ("db.sqlite",), "a(id:number)", "Count a", "SELECT 1")

    rows = [row(uid) for uid in DEMO_IDS] + [row(str(i)) for i in range(10)]
    save(CLEAN, {"sft": rows, "validation": [row("v")]})
    out = Path("output")
    assert train.train(cfg, "combined", out, 1, time.time()+3000, cpu=True)
    assert json.loads((out/"stats.json").read_text())["steps"] == 12
    assert json.loads((out/"timing.json").read_text())["predictions"] == 3
    adapter = out/"adapter"
    model, tok = backend.load(cfg, cpu=True)
    assert "token_type_ids" not in tok("SELECT 1")
    model = backend.attach(model, adapter)
    assert "peft_config" not in vars(model)
    pool = [row("p")]
    chosen = grpo.select(model, tok, pool, cfg, rl, out)
    # Random generations rarely solve SQL. Exercise optimization independently.
    assert len(json.loads((out/"screen.jsonl").read_text())["raw"]) == 4
    example = dict(example_id="p", prompt=prompt(pool[0], len)[0])
    trainer = grpo.optimize(model, tok, pool, [example], cfg, rl, Path("pilot"), 10, cpu=True)
    assert len(Path("pilot/samples.jsonl").read_text().splitlines()) == 40
    assert any("kl" in x and "completions/mean_length" in x for x in trainer.state.log_history)
    backend.compare(cfg, Path("validation"), adapter, Path("pilot/adapter"), cpu=True, limit=6)
    assert len(list(Path("validation").glob("*.jsonl"))) == 4

    # Force a nonconstant group so a trivial all-zero gradient cannot pass parity.
    rewards = torch.tensor([1., 0., .1, .1])
    trainer.reward_funcs[0] = lambda **kwargs: rewards.tolist()
    trainer.model.train()
    batch = trainer._generate_and_score_completions([example]*4)
    a = advantages(rewards)
    torch.testing.assert_close(batch["advantages"], a)
    lp = torch.full((4, 3), -2., requires_grad=True)
    old = lp.detach() + torch.tensor([[-.5, .5, .1]])
    ref = lp.detach() + .2
    mask = torch.tensor([[1,1,0], [1,0,0], [1,1,1], [1,1,0]])
    batch.update(completion_ids=mask, completion_mask=mask, old_per_token_logps=old,
                 ref_per_token_logps=ref)
    trainer.current_gradient_accumulation_steps = 1
    monkeypatch.setattr(trainer, "_get_per_token_logps_and_entropies",
                        lambda *args, **kwargs: (lp, torch.zeros_like(lp)))
    actual = trainer._compute_loss(trainer.model, batch)
    ours = clipped_loss(lp, old, a, mask, ref, rl["beta"])
    torch.testing.assert_close(ours, actual)
    torch.testing.assert_close(torch.autograd.grad(ours, lp)[0], torch.autograd.grad(actual, lp)[0])
