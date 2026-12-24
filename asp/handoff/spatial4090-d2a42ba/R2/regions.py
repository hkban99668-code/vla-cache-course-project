"""OpenVLA visual selection only. No cache mutation or inference."""
import torch


def regions(device=None):
    """Index by 0-based patch id, or absolute visual token id minus 1."""
    pid = torch.arange(256, device=device)
    return (pid // 64) * 4 + (pid % 16) // 4


def legal_mask(token_ids, device=None):
    """Absolute visual token positions in the LLM (1..256), excluding BOS/text."""
    ids = torch.as_tensor(token_ids, device=device)
    if ids.ndim != 1 or (ids.numel() and ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Expected a vector of absolute integer ids")
    if (ids < 1).any() or (ids > 256).any() or ids.unique().numel() != ids.numel():
        raise ValueError("Duplicate or nonvisual token")
    mask = torch.zeros(256, dtype=torch.bool, device=ids.device)
    mask[ids.long()-1] = True
    return mask


def select_reuse(scores, legal, quotas):
    """Return [layers,256] bool. True = reuse. Budgets come from the baseline."""
    legal = torch.as_tensor(legal)
    q = torch.as_tensor(quotas, device=legal.device)
    s = torch.as_tensor(scores, device=legal.device, dtype=torch.float32)
    if q.ndim != 1 or not q.numel() or q.dtype not in (torch.int32, torch.int64):
        raise ValueError("Pass one integer reuse count per layer")
    if s.shape != (16,) or not torch.isfinite(s).all():
        raise ValueError("Expected 16 finite regional scores")
    if legal.shape == (256,):
        legal = legal.expand(q.numel(), -1)
    if legal.dtype != torch.bool or legal.shape != (q.numel(), 256):
        raise ValueError("Use a boolean mask per layer or one shared boolean mask")
    if (q < 0).any() or (q > legal.sum(dim=1)).any():
        raise ValueError("Original budget cannot be met by legal candidates")
    # Stable lexicographic order by risk, region, patch id.
    rid = regions(legal.device)
    group = torch.argsort(rid, stable=True)
    idx = group[torch.argsort(s[rid[group]], stable=True)]
    allowed = legal[:, idx]
    take = allowed & (allowed.long().cumsum(1) <= q[:, None])
    return torch.zeros_like(legal).scatter_(1, idx.expand_as(legal), take)


class WriteHistory:
    """Optional per-layer reference for pre-decision features, one episode.

    x is [256,D] or [layers,256,D]. Call commit only for the main branch.
    A position written at t has age 1 at t+1. No aggregation assumed.
    """
    last = None

    def _check(self, step, x):
        if not isinstance(step, int) or step < 0 or (self.last is not None and step <= self.last):
            raise ValueError("Expected increasing main-branch steps")
        if x.ndim not in (2,3) or x.shape[-2] != 256 or not x.shape[-1] or not torch.isfinite(x).all():
            raise ValueError("Bad visual feature tensor")
        if self.last is not None and (x.shape != self.ref.shape or x.device != self.ref.device):
            raise ValueError("Feature shape/device changed within episode")

    @torch.no_grad()
    def probe(self, step, x):
        self._check(step, x)
        if self.last is None:
            raise ValueError("First frame requires full refresh")
        return step-self.written, torch.linalg.vector_norm(x.float()-self.ref, dim=-1)

    @torch.no_grad()
    def commit(self, step, x, refreshed):
        self._check(step, x)
        mask = torch.as_tensor(refreshed, device=x.device)
        if mask.dtype != torch.bool or mask.shape != x.shape[:-1]:
            raise ValueError("Expected actual write mask")
        if self.last is None:
            if not mask.all():
                raise ValueError("Incomplete initial refresh")
            self.ref = x.float().clone()
            self.written = torch.full_like(mask, step, dtype=torch.long)
        else:
            self.ref = torch.where(mask[..., None], x.float(), self.ref)
            self.written.masked_fill_(mask, step)
        self.last = step
