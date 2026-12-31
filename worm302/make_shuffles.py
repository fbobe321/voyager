"""make_shuffles.py : writes rb/shuf/: five shuffled wirings and one with all contacts of one size.
Shuffle: 20 swaps a connection. Every neuron keeps its number of partners in and out and the contact sizes it receives; each connection's sign travels with it. Electrical contacts are swapped the same way."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); RB = HERE + '/rb/'; sys.path.insert(0, RB); sys.argv = ['x']
import live0 as L


def chemical(chem, rng, swaps=20):
    post, pre = (list(map(int, x)) for x in np.nonzero(chem)); w = chem[post, pre]; n = len(post); have = set(zip(post, pre))
    for _ in range(swaps * n):
        i, j = int(rng.integers(n)), int(rng.integers(n))
        if i == j: continue
        a, b = (post[i], pre[j]), (post[j], pre[i])
        if a[0] == a[1] or b[0] == b[1] or a in have or b in have: continue
        have -= {(post[i], pre[i]), (post[j], pre[j])}; have |= {a, b}; pre[i], pre[j] = a[1], b[1]
    new = np.zeros_like(chem); new[post, pre] = w; edge = np.full(chem.shape, -1); edge[post, pre] = np.arange(n)
    return new, edge[np.nonzero(new)]


def electrical(gap, rng, swaps=20):
    a_, b_ = (list(map(int, x)) for x in np.nonzero(np.triu(gap, 1))); w = gap[a_, b_]; n = len(a_); key = lambda x, y: (x, y) if x < y else (y, x); have = {key(x, y) for x, y in zip(a_, b_)}
    for _ in range(swaps * n):
        i, j = int(rng.integers(n)), int(rng.integers(n))
        if i == j: continue
        a, b, c, d = a_[i], b_[i], a_[j], b_[j]
        if rng.random() < .5: c, d = d, c
        if rng.random() < .5: a, b = b, a
        if a == d or c == b: continue
        k, q = key(a, d), key(c, b)
        if k == q or k in have or q in have: continue
        have -= {key(a_[i], b_[i]), key(a_[j], b_[j])}; have |= {k, q}; (a_[i], b_[i]), (a_[j], b_[j]) = k, q
    new = np.zeros_like(gap); new[a_, b_] = w; new[b_, a_] = w; return new


if __name__ == '__main__':
    os.makedirs(RB + 'shuf', exist_ok=True); K = np.load(RB + 'conn_full.npz'); S = np.load(RB + 'signs.npz'); chem, gap, names = K['chem'].astype(float), K['gap'].astype(float), K['names']
    default = np.array([dict(zip(map(str, S['names']), S['signB'])).get(str(n)) for n in names], 'int8')
    for k in range(1, 6):
        rng = np.random.default_rng([302, 19, k]); c, edge = chemical(chem, rng); g = electrical(gap, rng); to, fr = np.nonzero(c)
        np.savez(RB + f'shuf/conn_s{k}.npz', chem=c, gap=g, names=names); np.savez(RB + f'shuf/signs_s{k}.npz', names=names, signB=default, pre=fr, post=to, sign=L.SG[edge].astype('int8'))
    np.savez(RB + 'shuf/conn_flat.npz', chem=np.where(chem > 0, chem[chem > 0].mean(), 0.), gap=np.where(gap > 0, gap[gap > 0].mean(), 0.).astype('f4'), names=names); print('written to rb/shuf')
