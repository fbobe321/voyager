"""Helpers to run worms and measure their body waves."""
from worm import *
RG = dict(RANGE, **EXTRA)

def live(C, dev, seed, T=60, wait=30, **kw):
    w = Worm(C, dev, seed, **{k: v for k, v in kw.items() if k == 'off'})
    [kw['cut'](w) for _ in (1,) if 'cut' in kw]
    V = torch.zeros(w.B, device=dev)
    K = torch.zeros(w.B, device=dev)
    F = V.clone()
    n = 0
    M = torch.zeros(w.B, device=dev)
    A = []
    for k in range(int((T + wait) / DT3)):
        p = w.body.pts().mean(1) if k % 10 == 0 else p
        w.tick(learn=False)
        if k % 10 == 9 and k * DT3 >= wait:
            q = w.body.pts()
            ax = q[:, 0] - q[:, -1]
            v = ((q.mean(1) - p) * ax / ax.norm(dim=-1, keepdim=True).clamp(min=0.1)).sum(-1) / (10 * DT3)
            V += v
            F += (v > 0.02).float()
            K += w.body.curv().abs().mean(1)
            M += w.mus.mean(1)
            n += 1
    return ((V / n).cpu().numpy(), (K / n).cpu().numpy(), (F / n).cpu().numpy(), (M / n).cpu().numpy())

def waves(K):
    K = K - K.mean(0)
    K = K / (K.std(0) + 0.3)
    F = torch.fft.rfft(K * torch.hann_window(len(K), device=K.device)[:, None, None], dim=0)
    f = torch.fft.rfftfreq(len(K), 0.1).to(K.device)
    m = (f > 0.1) & (f < 2)
    F = F[m]
    x = (F[..., 2:20] * F[..., 3:21].conj()).sum((0, 2))
    p = F[..., 2:21].abs() ** 2
    return (x.angle() * 24 / (2 * math.pi), x.abs() / (p[..., 1:].sum((0, 2)) * p[..., :-1].sum((0, 2))).sqrt().clamp(min=1e-09), (f[m][:, None] * p.sum(2)).sum(0) / p.sum((0, 2)).clamp(min=1e-09))
sc = lambda v, k: np.where(np.isfinite(v + k), np.minimum(v, 0.2) - 0.02 * np.maximum(k - 6, 0) + 0.002 * np.minimum(k, 3), -9)
if __name__ == '__main__':
    seed, B, G = [int(x) for x in sys.argv[1:4]]
    wide = 'wide' in sys.argv
    dev = 'cuda'
    os.makedirs(H + 'out', exist_ok=True)
    rg = np.random.default_rng(seed)
    C = draws(B, seed)
    C.update({k: np.ones((B, len(CLS)), 'f4') for k in WIDE})
    t0 = time.time()
    LOG = []
    if wide:
        for k in WIDE[:-1]:
            C[k] *= np.exp(0.3 * rg.standard_normal(C[k].shape)).astype('f4')
    for g in range(G):
        v, k, f, m = live(C, dev, seed * 1000 + g)
        s = sc(v, k)
        o = np.argsort(-s)
        LOG.append([np.median(v), np.sort(v)[-B // 20:].mean(), (v > 0.05).mean()])
        print('gen %d %d s | head-first mm/s: median %.4f, best 5%% %.4f, share above 0.05 %.3f | best by score: speed %.3f bend %.1f muscles %.2f' % (g, time.time() - t0, *LOG[-1], v[o[0]], k[o[0]], m[o[0]]), flush=True)
        np.savez(H + f'out/crawl_{seed}.npz', log=np.array(LOG), v=v, k=k, s=s, **C)
        n1 = B // 16
        par = np.r_[np.repeat(o[:n1], 10), o[n1:n1 * 4], rg.choice(o[n1 * 4:], B - 13 * n1)]
        big = rg.random(B) < 0.15
        m2 = par[rg.integers(0, B, B)]
        mix = rg.random(B) < 0.25
        N_ = {}
        for q, x in C.items():
            y = x[par]
            h = mix.reshape((B,) + (1,) * (x.ndim - 1)) & (rg.random(y.shape) < 0.5)
            y = np.where(h, x[m2], y)
            b = big.reshape((B,) + (1,) * (x.ndim - 1))
            if x.ndim == 1:
                y = np.clip(y * np.exp(np.where(big & (rg.random(B) < 0.3), 0.7, 0.1) * rg.standard_normal(B)), RG[q][0] / 3, RG[q][1] * 3)
            elif wide and q != 'w_eta':
                y = np.clip(y * np.exp((rg.random(y.shape) < np.where(b, 0.15, 0.05)) * np.where(b, 0.8, 0.3) * rg.standard_normal(y.shape)), 0.05, 20)
            N_[q] = y.astype('f4')
        C = N_
    print('CRAWL_DONE', flush=True)
