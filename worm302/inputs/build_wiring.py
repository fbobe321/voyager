"""build_wiring.py <SI 5 Connectome adjacency matrices.xlsx> : rb/conn_full.npz and rb/muscle.npz from Supplementary Information 5 of Cook et al. 2019 (Nature 571:63), corrected version, adult hermaphrodite.
conn_full: chem [receiver, sender] and gap (symmetric), contact numbers, in the order of cells.txt. muscle: W [muscle, neuron] contact numbers; body-wall muscles with row 0 to 23, dorsal +1 or ventral -1, side."""
import os, re, sys
import numpy as np, openpyxl
HERE = os.path.dirname(os.path.abspath(__file__)); RB = HERE + '/../rb/'; cells = open(HERE + '/cells.txt').read().split(); assert len(cells) == 302
z = lambda s: re.sub(r'(?<=[A-Z])0(\d)$', r'\1', str(s).strip().upper()); ix = {z(x): i for i, x in enumerate(cells)}; wb = openpyxl.load_workbook(sys.argv[1], read_only=True, data_only=True)


def sheet(name):
    R = [list(r) for r in wb[name].iter_rows(values_only=True)]
    return R, max(range(6), key=lambda i: sum(z(x) in ix for x in R[i] if x)), max(range(6), key=lambda j: sum(z(r[j]) in ix for r in R if len(r) > j and r[j]))


def matrix(name):
    R, hr, hc = sheet(name); M = np.zeros((302, 302)); C = [(j, ix[z(x)]) for j, x in enumerate(R[hr]) if x and z(x) in ix]
    for r in R[hr + 1:]:
        if len(r) > hc and r[hc] and z(r[hc]) in ix:
            for j, c in C:
                if isinstance(r[j], (int, float)): M[ix[z(r[hc])], c] += r[j]
    return M


chem = matrix('hermaphrodite chemical'); gname = [s for s in wb.sheetnames if 'herm' in s and 'gap' in s and 'asym' not in s][0]; gap = matrix(gname); gap = np.maximum(gap, gap.T); np.fill_diagonal(chem, 0); np.fill_diagonal(gap, 0)
np.savez(RB + 'conn_full.npz', chem=chem.T, gap=gap, names=np.array(cells))
R, hr, hc = sheet('hermaphrodite chemical'); M = [str(x).strip() for x in R[hr] if x and re.match(r'(dBWM|vBWM|pm|mc\d|vm\d|mu_|int$)', str(x).strip())]; mi = {m: i for i, m in enumerate(M)}; W = np.zeros((len(M), 302))
for r in R[hr + 1:]:
    if r[hc] and z(r[hc]) in ix:
        for j, x in enumerate(R[hr]):
            if x and str(x).strip() in mi and isinstance(r[j], (int, float)): W[mi[str(x).strip()], ix[z(r[hc])]] += r[j]
bw = [bool(re.match('[dv]BWM', m)) for m in M]
np.savez(RB + 'muscle.npz', W=W, names=np.array(M), row=np.array([int(re.search(r'\d+$', m)[0]) - 1 if b else -1 for m, b in zip(M, bw)]), dv=np.array([(1 if m[0] == 'd' else -1) if b else 0 for m, b in zip(M, bw)]), lr=np.array([(1 if 'L' in m[4:] else -1) if b else 0 for m, b in zip(M, bw)]))
print(int((chem > 0).sum()), 'chemical pairs,', int((gap > 0).sum() // 2), 'electrical pairs,', sum(bw), 'body-wall muscles')
