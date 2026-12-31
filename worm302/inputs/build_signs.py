"""build_signs.py : rb/signs.npz, exciting (+1) or calming (-1) for every chemical connection of rb/conn_full.npz. Run build_wiring.py first; needs `pip install wormneuroatlas`.
Rule of Fenyves et al. 2020 (transmitter and receptor), receptor expression from CeNGEN (Taylor et al. 2021, threshold 4), both as carried by the wormneuroatlas package. Where the rule gives nothing or both signs, the transmitter decides: calming for GABA neurons, else exciting.
Six groups are then set to calming by hand in rb/live0.py."""
import os, re
import numpy as np, wormneuroatlas as wa
HERE = os.path.dirname(os.path.abspath(__file__)); RB = HERE + '/../rb/'; K = np.load(RB + 'conn_full.npz'); names = [str(x) for x in K['names']]
GABA = re.compile(r'(DD|VD)\d+$|RME(D|V|L|R)$|AVL$|DVB$|RIS$'); plain = lambda n: re.sub(r'([A-Z])0+(\d)', r'\1\2', n); atlas = lambda n: {'AWCL': 'AWCOFF', 'AWCR': 'AWCON'}.get(plain(n), plain(n))
wa.NeuroAtlas.load_signal_propagation_atlas = lambda s: None; wa.WormBase.assert_db_version_consistency = lambda s: None      # no recordings are read
na = wa.NeuroAtlas(merge_bilateral=False, merge_dorsoventral=False, merge_numbered=False, verbose=False); ix = {str(n): i for i, n in enumerate(na.neuron_ids)}; S = na.get_chemical_synapse_sign(gene_exp_kwargs={'th': 4})      # transmitter, receiver, sender
default = np.array([-1 if GABA.match(plain(n)) else 1 for n in names], 'int8'); post, pre = np.nonzero(K['chem']); sign = np.empty(len(pre), 'int8')
for e, (p, q) in enumerate(zip(pre, post)):
    a, b = ix.get(atlas(names[p])), ix.get(atlas(names[q])); v = S[:, b, a] if a is not None and b is not None else np.array([np.nan]); v = set(v[~np.isnan(v)]); sign[e] = int(v.pop()) if v in ({1.}, {-1.}) else default[p]
np.savez(RB + 'signs.npz', names=np.array(names), signB=default, pre=pre, post=post, sign=sign); print(len(sign), 'connections, calming', int((sign < 0).sum()))
