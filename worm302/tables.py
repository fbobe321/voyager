"""tables.py : the tables of the paper, version 2 (16 abilities), from the per-seed results in results/. No card and no input data needed: python tables.py
A pass is strict: every condition of an ability reaches its mark on that seed. 'fair' reads the touch answers against worms never stimulated (fair_control.py), 'first' against the same worms 10 s after the stimulus, the control used before an outside review.
The turn after a back-up is not among the 16. 'turn (old comparison)' is the test of the paper's version 1, table 11 the fairer one of January 1, 2027."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); load = lambda n: json.load(open(f'{HERE}/results/{n}.json'))


def runs(name):
    """{arm: {seed: {part: result}}}, the two cue plates joined."""
    out = {}
    for key, r in load(name).items():
        arm, seed, part = key.split(); d = out.setdefault(arm, {}).setdefault(int(seed), {})
        if part in ('cueA', 'cueB'):
            for a in ('ALL', 'NOCUE', 'PLAIN'): d.setdefault('cue', {}).setdefault(a, {}).update(r.get(a, {}))
        else: d[part] = r
    return out


FAIR = load('fair_control'); band = lambda x: [x - .1, .3 - x]


def touch(d, kind, fair):      # share of windows that count as a back-up; over the control; over the network without lines
    w, p = d['touch']['WIRED'][kind], d['touch']['PLAIN'][kind]; x = w['stim']['backs']; control = fair[kind][2] if fair else w['sham']['backs']
    return [x - (.5 if kind == 'nose' else .6), x - control - .4, x - p['stim']['backs'] - .4]


def tail(d, fair):
    w, p = d['touch']['WIRED']['tail'], d['touch']['PLAIN']['tail']; up = lambda q: q['stim']['speeds_up'] - q['sham']['speeds_up']
    return [(w['stim']['speeds_up'] - fair['tail'][2] if fair else up(w)) - .2, up(w) - up(p), .1 - w['stim']['backs']]


def cue(d, part, key, sign):      # change at the nose with the sense lines against without them, more than two standard errors
    a, b = d[part]['ALL'][key], d[part]['NOCUE'][key]; return [sign * (a['change'] - b['change']) - 2 * (a['se'] ** 2 + b['se'] ** 2) ** .5]


def speed(d):
    free, food = d['free']['ALL'], d['food']['ALL']; b = free['hold_speed']; return band(food['speed_off']) + band(free['speed']) + ([-b - .08, .3 + b] if b is not None else [-1.])


ABILITIES = {      # margins to the marks; all must be 0 or more
    'straight course': lambda d, f: [d['free']['ALL']['straightness'] - .09, .34 - d['free']['ALL']['straightness'], d['free']['ALL']['straightness'] - d['free']['PLAIN']['straightness']],
    'back-up': lambda d, f: [d['free']['ALL']['revbody']['waved_per_min'] - .5, (d['free']['ALL']['revbody']['back_wave'] or 0) - .6],
    'food by smell': lambda d, f: [d['food']['ALL']['far_reached'] - d['food'][k]['far_reached'] - .15 for k in ('PLAIN', 'ALLFLAT')],
    'salt': lambda d, f: cue(d, 'grad', 'salt', 1),
    'slowing on food': lambda d, f: [.7 * d['food']['ALL']['speed_off'] - d['food']['ALL']['speed_on'], d['food']['ALL']['speed_on']],
    'eating': lambda d, f: [d['food']['ALL']['pump_on'] - 1.5 * d['food']['ALL']['pump_off']],
    'search after food': lambda d, f: [d['food']['ALL']['waved_after_leaving'] - 1.5 * d['food']['ALL']['waved_never_met']],
    'nose touch': lambda d, f: touch(d, 'nose', f), 'harmful chemical': lambda d, f: touch(d, 'repel', f),
    'CO2': lambda d, f: cue(d, 'cue', 'co2', -1), 'temperature': lambda d, f: cue(d, 'grad', 'temp', -1),
    'light': lambda d, f: touch(d, 'light', f), 'scent of other worms': lambda d, f: cue(d, 'cue', 'scent', -1),
    'defecation': lambda d, f: [d['free']['ALL']['defec_rear_bend'] - 1.2 * d['free']['ALL']['defec_rear_bend_5s_later']],
    'tap': lambda d, f: touch(d, 'tap', f), 'speed': lambda d, f: speed(d)}
NOT_CLAIMED = {'turn (old comparison)': lambda d, f: [d['free']['ALL']['turn_deg'] - 1.5 * d['free']['ALL']['turn_sham_deg']], 'front touch': lambda d, f: touch(d, 'front', f), 'body touch (front and tail)': lambda d, f: touch(d, 'front', f) + tail(d, f)}


def margins(d, name, fair=None):
    return tail(d, fair) if name == 'tail touch' else {**ABILITIES, **NOT_CLAIMED}[name](d, fair)


def passes(d, name, fair=None):
    """True or False; None when the runs it needs were not made."""
    try: return all(m >= 0 for m in margins(d, name, fair))
    except KeyError: return None
    except TypeError: return False      # nothing to measure, e.g. no back-up


def table(title, head, rows):
    print(f'\n{title}\n' + ' | '.join(head)); [print(' | '.join(str(c) for c in r)) for r in rows]


def main():
    full = runs('fresh_seeds')['rg']; seeds = sorted(full); P = {n: [passes(full[s], n, FAIR['full'][str(s)]) for s in seeds] for n in {**ABILITIES, **NOT_CLAIMED}}
    table('1. Fresh seeds 7101 to 7120: seeds passed of 20', ['ability', 'fair', 'first'], [(n + ('' if n in ABILITIES else ' (not in the 16)'), sum(P[n]), sum(passes(full[s], n) for s in seeds)) for n in P])
    k = [sum(P[n][i] for n in ABILITIES) for i in range(20)]; table('2. Abilities passed per seed, of 16', ['seed', 'passed', 'missed'], [(s, k[i], ', '.join(n for n in ABILITIES if not P[n][i]) or 'none') for i, s in enumerate(seeds)]); print('all 16 at once:', k.count(16), 'of 20, mean', np.mean(k))
    R = [(m, FAIR['full']) for m in ('front', 'harsh', 'tap', 'repel', 'light', 'nose', 'tail')]; rows = []
    for m, F in R: x = np.array([F[str(s)][m] for s in seeds]); d = x[:, 0] - x[:, 2]; h = 2.093 * d.std(ddof=1) / 20 ** .5; rows.append((m, *(f'{v:.3f}' for v in x.mean(0)), f'{d.mean():+.3f} [{d.mean() - h:+.3f}, {d.mean() + h:+.3f}]'))
    table('3. Touch control, means over 20 seeds', ['stimulus', 'with stimulus', '10 s later', 'never stimulated', 'margin over never stimulated [95%]'], rows)
    z = runs('no_connections')['z1']; Z = sorted(z); word = lambda n, m: 'without any connection' if n >= 4 else 'needs the connections' if n <= 1 and m >= 4 else 'mixed'; rows = []
    for n in ABILITIES: a = sum(passes(z[s], n, FAIR['no_connections'][str(s)]) for s in Z); b = sum(passes(full[s], n, FAIR['full'][str(s)]) for s in Z); rows.append((n, a, b, word(a, b)))
    table('4. All connections at zero, seeds 7101 to 7105: seeds passed of 5', ['ability', 'no connections', 'full', 'reading'], rows); print('per seed, of 16:', {s: sum(passes(z[s], n, FAIR['no_connections'][str(s)]) for n in ABILITIES) for s in Z})
    L = runs('lines_out'); rows = []; names = dict(saall='all 42 lines', sapush='forward push and hold (17, 31)', sasteer='steering (5 to 8, 10 to 14)', samem='food memory (30, 32, 33, 40)', sahold='back-up hold and brake (16, 20, 21)', sadb='pulse at the end of a back-up, made for the turn (41, 42)', salua='tail lines (22 to 24, 38, 39)')
    for a, label in names.items():
        both = {s: {n: (passes(L[a][s], n), passes(L['saintact'][s], n)) for n in ABILITIES} for s in sorted(L[a])}; run = {s: [n for n, (x, y) in v.items() if x is not None and y is not None] for s, v in both.items()}
        rows.append((label, max(len(v) for v in run.values()), ' '.join(f'{sum(both[s][n][0] for n in run[s])}/{sum(both[s][n][1] for n in run[s])}' for s in both), ', '.join(n for n in ABILITIES if sum(both[s][n] == (False, True) for s in both) >= 2) or 'none'))
    table('5. Hand-made lines taken out, seeds 7101 to 7103, touch against the first control: passed / full worm on the same tests', ['taken out', 'abilities tested', 'per seed', 'lost on 2 or 3 seeds'], rows)
    C = runs('cells_removed'); rows = []; back = ['food by smell', 'salt', 'search after food', 'nose touch', 'harmful chemical', 'CO2', 'temperature', 'light', 'scent of other worms', 'tap', 'speed', 'front touch', 'tail touch']      # abilities that need a back-up
    for a, (label, expected, allowed) in dict(skcALM=('ALM, AVM', ['front touch'], ['tap']), skcPLM=('PLM', ['tail touch'], []), skcPLMPVM=('PLM, PVM', ['tail touch'], []), skcASH=('ASH', ['nose touch', 'harmful chemical'], []), skcAVA=('AVA', ['back-up'], back),
            skcAVB=('AVB', ['speed'], back + ['back-up', 'slowing on food']), skcASE=('ASE', ['salt'], []), skcAWAC=('AWA, AWC', ['food by smell'], ['search after food']), skcAFD=('AFD', ['temperature'], []), skcBAG=('BAG', ['CO2'], []), skcDA=('CEP, ADE, PDE', ['slowing on food', 'search after food'], []),
            skcSCENT=('ADL, ASK, ASI', ['scent of other worms'], []), skcEGG=('HSN, VC (control)', [], [])).items():
        S5 = sorted(C[a]); text = []; ok = True
        for n in expected:
            m = np.array([np.subtract(margins(C['skintact'][s], n), margins(C[a][s], n)) for s in S5]); lo = m.mean(0) - 2.776 * m.std(0, ddof=1) / 5 ** .5; k = next((i for i, x in enumerate(lo) if x > 0), int(np.argmax(lo))); text.append(f'{n} by {m.mean(0)[k]:.2f} [{lo[k]:.2f}, {2 * m.mean(0)[k] - lo[k]:.2f}]'); ok &= bool(lo[k] > 0)
        other = [f'{n} {v}' for n in {**ABILITIES, **NOT_CLAIMED} if n not in expected + allowed + ['body touch (front and tail)', 'turn (old comparison)'] and (v := sum(passes(C[a][s], n) is False and passes(C['skintact'][s], n) for s in S5)) >= 3]
        rows.append((label, '; '.join(text) or 'nothing expected', ', '.join(other) or 'none', 'yes' if ok and not other else 'no'))
    table('6. Neurons removed, seeds 7101 to 7105, touch against the first control. Agrees: every expected ability falls (95% interval above 0) and no other is lost on 3 or more seeds, except those named beforehand', ['removed', 'expected to fall, and by how much', 'others lost on 3 or more seeds', 'agrees'], rows)
    W = runs('shuffled_wiring'); rows = []; pair = lambda n: sum(passes(full[s], n, FAIR['full'][str(s)]) for s in (7101, 7102))
    for n in ABILITIES:
        t = n in ('nose touch', 'harmful chemical', 'light', 'tap'); v = [passes(W[f'swshuf{k}'][s], n, FAIR[f'shuffle:{k}'][str(s)] if t else None) for k in range(1, 6) for s in (7101, 7102)]; f = [passes(W['swflat'][s], n) for s in (7101, 7102)]
        rows.append((n, f'{sum(bool(x) for x in v)} of {sum(x is not None for x in v)}', pair(n), 'not run' if None in f else sum(f)))
    table('7. Five shuffled wirings (10 runs) and contacts of one size (2 runs), seeds 7101 and 7102', ['ability', 'shuffled', 'real wiring of 2', 'one size of 2 (first control)'], rows)
    O = runs('one_set')['one']; S = sorted(O); table('8. One parameter set, no differences between worms, seeds 7116 to 7120, touch against the first control: seeds passed of 5', ['ability', 'one set', 'full'], [(n, sum(passes(O[s], n) for s in S), sum(passes(full[s], n) for s in S)) for n in ABILITIES]); print('mean of 16:', np.mean([sum(passes(O[s], n) for n in ABILITIES) for s in S]), 'against', np.mean([sum(passes(full[s], n) for n in ABILITIES) for s in S]))
    q = lambda f: '%.3f (%.3f to %.3f)' % ((lambda x: (np.mean(x), min(x), max(x)))([f(full[s]) for s in seeds])); table('9. Speed over 20 seeds, mm/s', ['measure', 'mean (range)'], [('the mark, food plate, off food', q(lambda d: d['food']['ALL']['speed_off'])), ('the mark, whole run on the bare plate', q(lambda d: d['free']['ALL']['speed'])), ('bare plate, outside back-ups', q(lambda d: d['free']['ALL']['revbody']['speed_forward']))])

    b = load('body_sense'); table('10. Body sense, middle of the body held (not claimed: both marks must be met on both seeds)', ['seed', 'bending behind a straight hold, of free (mark: at most 0.6)', 'slope behind a bent hold (mark: 0.31 to 0.93)', 'slope with the feeling cut'], [(k.split()[1], f"{r['intact']['ratio_straight']:.2f}", f"{r['intact']['slope']:.2f}", f"{r['cut']['slope']:.2f}") for k, r in b.items()])
    T = load('turn_test'); rows = []
    for s, r in T.items(): a, b = np.median(r['after_backup']), np.median(r['without']); rows.append((s, f'{a:.0f}', f'{b:.0f}', f'{a / b:.2f}', 'yes' if a >= 1.5 * b else 'no'))
    table('11. Turn after a back-up, tested again on the moving body, January 1, 2027, seeds 7101 to 7105 (not claimed): degrees of heading change over 10.8 s, each worm its median, then the median over the worms', ['seed', 'across a back-up', 'without one', 'ratio', 'at the mark of 1.5'], rows)
    E = runs('eight_sets'); mix = {7101: C['skintact'][7101], 7102: full[7102]}; count = lambda d: sum(bool(passes(d, n)) for n in ABILITIES)      # the mix on the same kind of card as the sets
    rows = [(k[3:], count(E[k][7101]), count(E[k][7102]), (count(E[k][7101]) + count(E[k][7102])) / 2, '; '.join(f'{s}: ' + (', '.join(n for n in ABILITIES if not passes(E[k][s], n)) or 'none') for s in (7101, 7102))) for k in sorted(E)]
    rows.append(('all eight mixed (version 16)', count(mix[7101]), count(mix[7102]), (count(mix[7101]) + count(mix[7102])) / 2, '; '.join(f'{s}: ' + (', '.join(n for n in ABILITIES if not passes(mix[s], n)) or 'none') for s in mix)))
    table('12. The eight parameter sets, each run alone with the differences between worms kept, touch against the first control: abilities passed of 16', ['set', 'seed 7101', 'seed 7102', 'mean', 'missed'], rows)

if __name__ == '__main__': main()
