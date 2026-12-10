"""Readout heads on frozen vision-language-model states.

VSR  (view-isolated state readout, class VSR below): the proposed head, called ViewLens in the paper, is VSR with
     pool=True (VSR_POOL in train_head.py). It reads the frozen model's question state under attention masks that
     show all cameras, one camera, or none, fuses deep layers and pools the per-camera evidence.
VFR  (view-factorized readout, the per-view operators baseline): the question state attends to each camera view separately,
     giving one evidence vector per view. Answer distributions are composed from the per-view evidence with
     operators that match how evidence combines across cameras:
       NOR  existence    P(yes) = 1 - prod_v (1 - p_v)                       (noisy-OR over views)
       SUM  counting     P(count) = conv(c_1, ..., c_K)                       (counts add over views)
       MIX  attribute    P(a) = sum_v alpha_v P_v(a), alpha = softmax(relevance)
       GLB  relational   P(a) = softmax(MLP[q, mean_v u_v, max_v u_v])
     A question-conditioned gate mixes the operators: P(a) = sum_o pi_o(q) P_o(a).
FLAT same projections and capacity, but one attention over the tokens of all views (no factorization).
PROBE linear or MLP classifier on the final prompt-token state only.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-9


def mlp(i, h, o, p=0.1):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, o))


class Projector(nn.Module):
    def __init__(self, d_in, h):
        super().__init__()
        self.v = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, h))
        self.q = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, h))


class VFR(nn.Module):
    def __init__(self, d_in, vocab, h=256, n_heads=4, k_max=8, c_max=10, ops=("NOR", "SUM", "MIX", "GLB"), dropout=0.1):
        super().__init__()
        self.vocab = list(vocab)
        V = len(vocab)
        self.ops = list(ops)
        self.proj = Projector(d_in, h)
        self.view_emb = nn.Embedding(k_max, h)
        self.attn = nn.MultiheadAttention(h, n_heads, batch_first=True, dropout=dropout)
        self.unit = mlp(3 * h, 2 * h, h, dropout)
        self.norm = nn.LayerNorm(h)
        self.c_max = c_max
        # answer index maps
        self.yes = vocab.index("yes") if "yes" in vocab else -1
        self.no = vocab.index("no") if "no" in vocab else -1
        cnt = torch.full((c_max + 1,), -1, dtype=torch.long)
        for c in range(c_max + 1):
            if str(c) in vocab:
                cnt[c] = vocab.index(str(c))
        self.register_buffer("cnt_idx", cnt)
        if self.yes < 0 and "NOR" in self.ops:
            self.ops.remove("NOR")
        if (cnt >= 0).sum() < 2 and "SUM" in self.ops:
            self.ops.remove("SUM")
        self.s_bin = nn.Linear(h, 1)
        self.c_cnt = nn.Linear(h, c_max + 1)
        self.z_cat = nn.Linear(h, V)
        self.r_rel = nn.Linear(h, 1)
        self.glob = mlp(3 * h, 2 * h, V, dropout)
        self.gate = nn.Linear(h, len(self.ops))
        self.V = V

    def evidence(self, vis_h, vmask, q):
        """vis_h [B, K, N, h] projected tokens, vmask [B, K, N] True for real tokens, q [B, h] -> u [B, K, h]."""
        B, K, N, h = vis_h.shape
        x = vis_h + self.view_emb.weight[:K][None, :, None, :]
        qq = q[:, None, None, :].expand(B, K, 1, h).reshape(B * K, 1, h)
        e, w = self.attn(qq, x.reshape(B * K, N, h), x.reshape(B * K, N, h), key_padding_mask=~vmask.reshape(B * K, N), need_weights=True)
        e = e.reshape(B, K, h)
        qk = q[:, None, :].expand(B, K, h)
        u = self.norm(self.unit(torch.cat([e, qk, e * qk], -1)))
        return u, w.reshape(B, K, N)

    def forward(self, vis_h, vmask, q, ans_mask=None, return_parts=False):
        """returns log-probabilities over the vocabulary [B, V]."""
        B, K, N, h = vis_h.shape
        kmask = vmask.any(-1)  # [B, K] views present
        vm = vmask.clone()
        vm[..., 0] |= ~kmask  # absent views attend to one dummy token (no NaN); kmask removes them from every operator
        u, attw = self.evidence(vis_h, vm, q)
        logps, parts = [], {}
        for op in self.ops:
            if op == "NOR":
                p_v = torch.sigmoid(self.s_bin(u).squeeze(-1)) * kmask
                log_none = torch.log1p(-p_v.clamp(max=1 - 1e-6)).sum(-1)
                lp = torch.full((B, self.V), math.log(EPS), device=u.device)
                lp[:, self.yes] = torch.log((-torch.expm1(log_none)).clamp(min=EPS))
                lp[:, self.no] = log_none
                parts["NOR"] = p_v
            elif op == "SUM":
                c_v = torch.softmax(self.c_cnt(u), -1)  # [B, K, C+1]
                tot = torch.zeros(B, self.c_max + 1, device=u.device)
                tot[:, 0] = 1.0
                for k in range(K):
                    ck = torch.where(kmask[:, k:k + 1], c_v[:, k], F.one_hot(torch.zeros(B, dtype=torch.long, device=u.device), self.c_max + 1).float())
                    tot = _conv_trunc(tot, ck)
                valid = self.cnt_idx >= 0
                tot = tot[:, valid]
                tot = tot / tot.sum(-1, keepdim=True).clamp(min=EPS)
                lp = torch.full((B, self.V), math.log(EPS), device=u.device)
                lp[:, self.cnt_idx[valid]] = torch.log(tot.clamp(min=EPS))
                parts["SUM"] = (c_v * torch.arange(self.c_max + 1, device=u.device)).sum(-1) * kmask
            elif op == "MIX":
                r = self.r_rel(u).squeeze(-1).masked_fill(~kmask, -1e4)
                alpha = torch.softmax(r, -1)
                lp = torch.logsumexp(torch.log(alpha.clamp(min=EPS))[..., None] + torch.log_softmax(self.z_cat(u), -1), 1)
                parts["MIX"] = alpha
            elif op == "GLB":
                um = (u * kmask[..., None]).sum(1) / kmask.sum(1, keepdim=True).clamp(min=1)
                ux = u.masked_fill(~kmask[..., None], -1e4).max(1).values
                lp = torch.log_softmax(self.glob(torch.cat([q, um, ux], -1)), -1)
            logps.append(lp)
        lps = torch.stack(logps, 1)  # [B, O, V]
        if ans_mask is not None:
            lps = lps.masked_fill(~ans_mask[:, None, :], -1e4)
            lps = lps - torch.logsumexp(lps, -1, keepdim=True)
        pi = torch.log_softmax(self.gate(q), -1)  # [B, O]
        out = torch.logsumexp(pi[..., None] + lps, 1)
        if return_parts:
            parts["gate"] = pi.exp()
            parts["attn"] = attw
            return out, parts
        return out


def _conv_trunc(tot, ck):
    """distribution of the sum of two independent counts, truncated (overflow mass kept in the last bin).
    tot [B, C+1], ck [B, C+1]"""
    B, C1 = tot.shape
    out = torch.zeros(B, 2 * C1 - 1, device=tot.device)
    for i in range(C1):
        out[:, i:i + C1] += tot[:, i:i + 1] * ck
    res = out[:, :C1].clone()
    res[:, -1] += out[:, C1:].sum(-1)
    return res


class FLAT(nn.Module):
    """Same projections and readout capacity as VFR without view factorization."""

    def __init__(self, d_in, vocab, h=256, n_heads=4, k_max=8, dropout=0.1, **kw):
        super().__init__()
        V = len(vocab)
        self.proj = Projector(d_in, h)
        self.view_emb = nn.Embedding(k_max, h)
        self.attn = nn.MultiheadAttention(h, n_heads, batch_first=True, dropout=dropout)
        self.unit = mlp(3 * h, 2 * h, h, dropout)
        self.norm = nn.LayerNorm(h)
        self.out = mlp(2 * h, 2 * h, V, dropout)

    def forward(self, vis_h, vmask, q, ans_mask=None, return_parts=False):
        B, K, N, h = vis_h.shape
        x = (vis_h + self.view_emb.weight[:K][None, :, None, :]).reshape(B, K * N, h)
        e, w = self.attn(q[:, None, :], x, x, key_padding_mask=~vmask.reshape(B, K * N), need_weights=True)
        e = e[:, 0]
        u = self.norm(self.unit(torch.cat([e, q, e * q], -1)))
        logit = self.out(torch.cat([u, q], -1))
        if ans_mask is not None:
            logit = logit.masked_fill(~ans_mask, -1e4)
        out = torch.log_softmax(logit, -1)
        if return_parts:
            return out, {"attn": w.reshape(B, K, N)}
        return out


class DepthFuse(nn.Module):
    """Fuses prompt-token states from several layers: sum_l W_l LN_l(x_l), then LayerNorm. x [..., nL, d] -> [..., h]."""

    def __init__(self, d, n_layers, h):
        super().__init__()
        self.proj = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h)) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(h)

    def forward(self, x):
        return self.norm(sum(p(x[..., i, :]) for i, p in enumerate(self.proj)))


class VSR(nn.Module):
    """View-isolated state readout. Input rows per question: 0 all views, 1..K one view each, K+1 no view.
    The per-view states are the frozen model's own reading of one camera for this question; the no-view state is
    its language prior in the same prompt layout. Evidence u_k = f(s_k, s_k - n) feeds the NOR, SUM, MIX operators,
    GLB reads the joint state and its contrast with the prior. use_views=False gives the joint-state readouts,
    pool=True feeds the same per-view evidence to one MLP instead of the operators."""

    def __init__(self, d, vocab, n_layers, h=256, k_max=8, ops=("NOR", "SUM", "MIX", "GLB"), use_views=True, use_null=True,
                 pool=False, c_max=10, dropout=0.1):
        super().__init__()
        self.V, self.use_views, self.use_null, self.pool = len(vocab), use_views, use_null, pool
        self.fuse = DepthFuse(d, n_layers, h)
        gi = 2 * h if use_null else h
        self.gproj = mlp(gi, 2 * h, h, dropout)
        self.ops = list(ops) if use_views and not pool else ["GLB"]
        self.yes = vocab.index("yes") if "yes" in vocab else -1
        self.no = vocab.index("no") if "no" in vocab else -1
        cnt = torch.full((c_max + 1,), -1, dtype=torch.long)
        for c in range(c_max + 1):
            if str(c) in vocab:
                cnt[c] = vocab.index(str(c))
        self.register_buffer("cnt_idx", cnt)
        self.c_max = c_max
        if self.yes < 0 and "NOR" in self.ops:
            self.ops.remove("NOR")
        if (cnt >= 0).sum() < 2 and "SUM" in self.ops:
            self.ops.remove("SUM")
        if use_views:
            self.view_emb = nn.Embedding(k_max, h)
            self.unit = mlp(gi + h, 2 * h, h, dropout)
            self.unorm = nn.LayerNorm(h)
            self.s_bin = nn.Linear(h, 1)
            self.c_cnt = nn.Linear(h, c_max + 1)
            self.z_cat = nn.Linear(h, self.V)
            self.r_rel = nn.Linear(h, 1)
        self.glob = mlp(3 * h if use_views else h, 2 * h, self.V, dropout)
        self.gate = nn.Linear(h, len(self.ops))

    def forward(self, x, kmask, ans_mask=None, return_parts=False):
        """x [B, K+2, nL, d], kmask [B, K] True for real views. returns log-probabilities [B, V]."""
        B = x.shape[0]
        K = x.shape[1] - 2
        z = self.fuse(x)
        g, s, n = z[:, 0], z[:, 1:K + 1], z[:, K + 1]
        gq = self.gproj(torch.cat([g, g - n], -1) if self.use_null else g)
        parts = {}
        if self.use_views:
            sv = torch.cat([s, s - n[:, None]], -1) if self.use_null else s
            u = self.unorm(self.unit(torch.cat([sv, self.view_emb.weight[:K][None].expand(B, K, -1)], -1)))
            km = kmask.float()[..., None]
            um = (u * km).sum(1) / km.sum(1).clamp(min=1)
            ux = u.masked_fill(~kmask[..., None], -1e4).max(1).values
            gin = torch.cat([gq, um, ux], -1)
        else:
            gin = gq
        logps = []
        for op in self.ops:
            if op == "NOR":
                p_v = torch.sigmoid(self.s_bin(u).squeeze(-1)) * kmask
                log_none = torch.log1p(-p_v.clamp(max=1 - 1e-6)).sum(-1)
                lp = torch.full((B, self.V), math.log(EPS), device=x.device)
                lp[:, self.yes] = torch.log((-torch.expm1(log_none)).clamp(min=EPS))
                lp[:, self.no] = log_none
                parts["NOR"] = p_v
            elif op == "SUM":
                c_v = torch.softmax(self.c_cnt(u), -1)
                tot = torch.zeros(B, self.c_max + 1, device=x.device)
                tot[:, 0] = 1.0
                zero = F.one_hot(torch.zeros(B, dtype=torch.long, device=x.device), self.c_max + 1).float()
                for k in range(K):
                    tot = _conv_trunc(tot, torch.where(kmask[:, k:k + 1], c_v[:, k], zero))
                valid = self.cnt_idx >= 0
                tot = tot[:, valid]
                tot = tot / tot.sum(-1, keepdim=True).clamp(min=EPS)
                lp = torch.full((B, self.V), math.log(EPS), device=x.device)
                lp[:, self.cnt_idx[valid]] = torch.log(tot.clamp(min=EPS))
                parts["SUM"] = (c_v * torch.arange(self.c_max + 1, device=x.device)).sum(-1) * kmask
            elif op == "MIX":
                r = self.r_rel(u).squeeze(-1).masked_fill(~kmask, -1e4)
                alpha = torch.softmax(r, -1)
                lp = torch.logsumexp(torch.log(alpha.clamp(min=EPS))[..., None] + torch.log_softmax(self.z_cat(u), -1), 1)
                parts["MIX"] = alpha
            else:  # GLB
                lp = torch.log_softmax(self.glob(gin), -1)
            logps.append(lp)
        lps = torch.stack(logps, 1)
        if ans_mask is not None:
            lps = lps.masked_fill(~ans_mask[:, None, :], -1e4)
            lps = lps - torch.logsumexp(lps, -1, keepdim=True)
        pi = torch.log_softmax(self.gate(gq), -1)
        out = torch.logsumexp(pi[..., None] + lps, 1)
        if return_parts:
            parts["gate"] = pi.exp()
            return out, parts
        return out


class PROBE(nn.Module):
    """Classifier on the final prompt-token state only (linear if hidden == 0)."""

    def __init__(self, d_in, vocab, hidden=0, dropout=0.1, **kw):
        super().__init__()
        V = len(vocab)
        self.norm = nn.LayerNorm(d_in)
        self.net = nn.Linear(d_in, V) if hidden == 0 else mlp(d_in, hidden, V, dropout)

    def forward(self, qraw, ans_mask=None):
        logit = self.net(self.norm(qraw))
        if ans_mask is not None:
            logit = logit.masked_fill(~ans_mask, -1e4)
        return torch.log_softmax(logit, -1)
