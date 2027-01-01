"""FP32 expert reference for the short continuation comparison only."""

import torch
from torch.nn import functional as F

from full_model import Routed
from verify_full import verify


def bits(x):
    return x.contiguous().view(torch.int32) if x.dtype == torch.float32 else x


def delta(x, y):
    return int((bits(x) != bits(y)).sum()), (x - y).abs().max().item()


class FixedRows(Routed):
    """Use one M and one row position for each prefix, even at the tail."""

    def project(self, x, indices, routing, *, token_order, tile):
        out = torch.zeros_like(x)
        for e in indices.unique(sorted=True).tolist():
            if token_order:
                rows, slot = torch.where(indices == e)
            else:
                slot, rows = torch.where(indices.T == e)
            step = tile or len(rows)
            for start in range(0, len(rows), step):
                r = rows[start : start + step]
                choices = slot[start : start + step]
                a = x[r]
                if len(r) != step:
                    a = F.pad(a, (0, 0, 0, step - len(r)))
                gate = self.linear("gate", e, a)
                up = self.linear("up", e, a)
                y = self.linear("down", e, F.silu(gate) * up)
                # Each expert occurs at most once per token. Preserve the
                # original ascending expert order and exclude all padding.
                out.index_add_(0, r, y[:len(r)] * routing[r, choices, None])
        return out

    def forward(self, x, indices, routing):
        verify(self.arm in ("teacher", "gguf") and self.promotions is None, "reference arm")
        verify(x.dtype == torch.float32 and routing.dtype == x.dtype and
               indices.shape == routing.shape == (len(x), 8), "reference input")
        ordered = indices.sort(-1).values
        verify(ordered.min() >= 0 and ordered.max() < 256 and
               torch.all(ordered[:, 1:] > ordered[:, :-1]), "unique expert assignments")
        self.routes = indices.clone()
        return self.project(x, indices, routing, token_order=True, tile=32)


def shape_witness(layer, data, other, length):
    # Keep the activation row, weights, row index and neighbouring prefix
    # rows unchanged. Vary only M by appending zero rows to the smaller call.
    x, ids, _, _ = data
    more = other[1]
    a, b = (torch.bincount(i.flatten(), minlength=256) for i in (ids, more))
    n_changed = int((a != b).sum())
    print("expert sizes", layer.arm, layer.index, n_changed, flush=True)
    for e in torch.where(a != b)[0].tolist():
        m, n = sorted((int(a[e]), int(b[e])))
        r = torch.where(ids[:length] == e)[0]
        if not len(r):
            continue
        verify(len(r) <= m, "reference row count")
        u = F.pad(x[r], (0, 0, 0, n - len(r)))
        for part in ("gate", "up"):
            small = layer.linear(part, e, u[:m])[:len(r)]
            large = layer.linear(part, e, u)[:len(r)]
            if torch.equal(bits(small), bits(large)):
                continue
            i, j = (bits(small) != bits(large)).nonzero()[0].tolist()
            w = layer.source[part][int(layer.arm == "gguf")][e, j]
            oracle = torch.dot(u[i].double(), w.double()).item()
            print("fixed input", layer.arm, layer.index, e, part, m, n, len(r), i, j,
                  small[i, j].item(), large[i, j].item(), oracle, *delta(small, large), flush=True)
            return True
    return False


def explain(layer, left, right, length):
    # These controls only see the two already checked inputs to this MoE.
    # Do not feed a control result into the full-trunk reference.
    orig = layer.routes
    try:
        pair = (left, right)
        dynamic = [Routed.forward(layer, *v[:3])[:length] for v in pair]
        diff = delta(*dynamic)
        if not diff[0]:
            return False
        print("legacy prefix", layer.arm, layer.index, length, *diff, flush=True)
        for order, tile in ((False, 0), (True, 0), (False, 32), (True, 32)):
            values = [layer.project(*v[:3], token_order=order, tile=tile)[:length] for v in pair]
            if not order and not tile:
                verify(all(torch.equal(bits(x), bits(y)) for x, y in zip(values, dynamic, strict=True)),
                       "dynamic control")
            if order and tile:
                verify(all(torch.equal(bits(x), bits(y[3][:length])) for x, y in zip(values, pair, strict=True)),
                       "fixed control")
            print("expert prefix", layer.arm, layer.index, int(order), tile, *delta(*values), flush=True)
        print("isolated M", layer.arm, int(shape_witness(layer, left, right, length)), flush=True)
        return True
    finally:
        layer.routes = orig


class PrefixAudit:
    def __init__(self, cases, probes):
        self.cases = cases
        self.checks = {dst: (src, cases[src][1][j] + 1) for _, j, src, dst in probes}
        self.sources = {src for src, _ in self.checks.values()}
        self.seen = 0
        self.pairs = 0
        self.explained = set()
        self.base = {}
        verify(len(self.checks) == 12 and self.checks[30] == (1, cases[1][1][0] + 1), "probe order")

    def bind(self):
        audit = self

        class Checked(FixedRows):
            def forward(self, x, indices, routing):
                scan, i = divmod(audit.seen, len(audit.cases))
                verify(self.index == scan // 2 and self.arm == ("teacher", "gguf")[scan % 2]
                       and len(x) == audit.cases[i][0].numel(), "reference execution order")
                audit.seen += 1
                if i == 0:
                    audit.base.clear()
                y = super().forward(x, indices, routing)
                if i in audit.sources:
                    audit.base[i] = tuple(v.clone() for v in (x, indices, routing, y))
                if i in audit.checks:
                    src, stop = audit.checks[i]
                    before, after = audit.base[src], (x, indices, routing, y)
                    for name, a, b in zip(("x", "IDs", "router", "y"), before, after, strict=True):
                        if not torch.equal(bits(a[:stop]), bits(b[:stop])):
                            raise RuntimeError(("prefix differs", self.index, self.arm, i, stop,
                                                name, *delta(a[:stop], b[:stop])))
                    audit.pairs += 1
                    if i == 30 and self.arm not in audit.explained and explain(self, before, after, stop):
                        audit.explained.add(self.arm)
                return y

        return Checked

    def finish(self):
        self.base.clear()
        print("expert checks", self.seen, self.pairs, sorted(self.explained), flush=True)
        verify(self.seen == 40 * 2 * len(self.cases) and self.pairs == 40 * 2 * 12, "prefix accounting")
