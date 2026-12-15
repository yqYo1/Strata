"""Streaming full-vocabulary metrics at temperature one. All divergences are in nats."""
import math
import torch


def measures(teacher, logits, labels):
    if teacher.shape != logits.shape or labels.shape != logits.shape[:-1]:
        raise ValueError("unaligned predictions")
    p, q = (x.double().log_softmax(-1) for x in (teacher, logits))
    middle = torch.logaddexp(p, q) - math.log(2)
    ref = p.argmax(-1)
    top = q.topk(5).indices
    return torch.stack(((p.exp() * (p-q)).sum(-1),
                        0.5 * (p.exp()*(p-middle) + q.exp()*(q-middle)).sum(-1),
                        ref == top[..., 0], (ref[..., None] == top).any(-1),
                        -q.gather(-1, labels[..., None]).squeeze(-1)), dim=-1)


def summarize(data):
    if not torch.isfinite(data).all() or data[..., :2].min() < -1e-10:
        raise ValueError("invalid distribution")
    kl, js, top1, top5, nll = data.reshape(-1, 5).T
    return dict(count=len(kl), kl=kl.mean().item(), kl95=kl.quantile(.95).item(),
                js=js.mean().item(), top1=top1.mean().item(), top5=top5.mean().item(),
                nll=nll.mean().item(), ppl=math.exp(nll.mean().item()))


def gates(baseline, candidate):
    if baseline["count"] != candidate["count"]:
        raise ValueError("different counts")
    return {**{k: candidate[k] <= baseline[k] * factor
               for k, factor in (("kl", 1.05), ("kl95", 1.05), ("js", 1.05), ("ppl", 1.01))},
            **{k: candidate[k] >= baseline[k] - .01 for k in ("top1", "top5")}}
