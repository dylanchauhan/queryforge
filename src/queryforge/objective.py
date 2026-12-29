"""Reference GRPO math for TRL 0.22.2 with token ratios and sequence averaging."""
import torch


def advantages(rewards, group=4):
    if group < 2 or rewards.ndim != 1 or not rewards.numel() or rewards.numel() % group:
        raise ValueError("Expected complete groups of scalar rewards")
    scores = rewards.detach().float().reshape(-1, group)
    centered = scores - scores.mean(dim=1, keepdim=True)
    return (centered / (scores.std(dim=1, keepdim=True) + 1e-4)).flatten()


def clipped_loss(logp, old, advantage, mask, ref=None, beta=0., epsilon=.2):
    """One microbatch. The caller handles gradient accumulation."""
    if logp.ndim != 2 or logp.shape != old.shape or logp.shape != mask.shape:
        raise ValueError("Expected matching [batch, tokens] tensors")
    if advantage.shape != (logp.shape[0],):
        raise ValueError("One advantage per completion")
    ratio = (logp - old.detach()).exp()
    a = advantage.detach().unsqueeze(1)
    loss = -torch.minimum(ratio * a, ratio.clamp(1-epsilon, 1+epsilon) * a)
    if beta:
        if ref is None or ref.shape != logp.shape:
            raise ValueError("KL requires matching reference log probabilities")
        delta = ref.detach() - logp
        loss = loss + beta * (delta.exp() - delta - 1)
    return ((loss * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()
