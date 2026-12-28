"""innate/errscore.py : main's count the old way and within measurement error (rule: SCORING_ERROR.md, the owner 2026-12-26). Reads only; changes nothing.
Error E of a condition = standard deviation (n-1) of its number over the four repeat runs of main v11: b22 (7001), b17, b20, b21s7002."""
import sys, glob, json, os, statistics
H = os.path.dirname(os.path.abspath(__file__)); RUNS = ['main_v11_b22', 'main_v11_b17', 'main_v11_b20', 'main_v11_b21s7002']; JUDGE = sys.argv[1:] or ['main_v12_b22', 'main_v12_b21s7002']
def load(name):
    D = {}
    for f in sorted(glob.glob(f'{H}/../out/gq/*_mt_{name}_*/log')):
        L = [l for l in open(f) if l.startswith('RESULT ')]
        if not L: continue
        r = json.loads(L[-1][7:]); k = r['part']
        if k == 'cue' and k in D:
            for arm in ('ALL', 'NOCUE', 'PLAIN'): r.setdefault(arm, {}).update({c: v for c, v in D[k].get(arm, {}).items() if c not in r[arm]})
        D[k] = r
    return D
def touch(D, k):      # conditions: (text, number, bar, margin, baseline for the flag or None)
    w, p = D['touch']['WIRED'][k], D['touch']['PLAIN'][k]; x, s, q = w['stim']['backs'], w['sham']['backs'], p['stim']['backs']
    return [('backs', x, .6, x - .6, q), ('backs minus sham', x - s, .4, x - s - .4, 0.), ('backs minus plain', x - q, .4, x - q - .4, 0.)]
def speedup(D, k):
    w, p = D['touch']['WIRED'][k], D['touch']['PLAIN'][k]; m = w['stim']['speeds_up'] - w['sham']['speeds_up']; pm = p['stim']['speeds_up'] - p['sham']['speeds_up']
    return [('speeds up over sham', m, .2, m - .2, None), ('more than plain', m - pm, 0., m - pm, None), ('backs at most .1', w['stim']['backs'], .1, .1 - w['stim']['backs'], None)]
def se2(r, k, sign):
    d = r['ALL'][k]['change'] - r['NOCUE'][k]['change']; se = (r['ALL'][k]['se'] ** 2 + r['NOCUE'][k]['se'] ** 2) ** .5
    return [('change with minus without the rule, against 2 se', sign * d, 2 * se, sign * d - 2 * se, 0.)]
def band(txt, x): return [(txt + ' at least .1', x, .1, x - .1, None), (txt + ' at most .3', x, .3, .3 - x, None)]
ROWS = {
 '1 straight course': lambda D: (lambda a, p: [('straightness in the real band .09 to .34', a, .09, min(a - .09, .34 - a), p), ('over plain', a - p, 0., a - p, 0.)])(D['free']['ALL']['straightness'], D['free']['PLAIN']['straightness']),
 '2 back-up': lambda D: (lambda a: [('back-ups per min on the body', a['waved_per_min'], .5, a['waved_per_min'] - .5, 0.), ('reversed wave', a['back_wave'] or 0, .6, (a['back_wave'] or 0) - .6, None)])(D['free']['ALL']['revbody']),
 '3 turn': lambda D: (lambda a: [('degrees across a back-up against 1.5 x without', a['turn_deg'], 1.5 * a['turn_sham_deg'], a['turn_deg'] - 1.5 * a['turn_sham_deg'], a['turn_sham_deg'])])(D['free']['ALL']),
 '4 food by smell': lambda D: (lambda r: [('reaching food over plain + .15', r['ALL']['far_reached'], r['PLAIN']['far_reached'] + .15, r['ALL']['far_reached'] - r['PLAIN']['far_reached'] - .15, r['PLAIN']['far_reached']), ('reaching food over no-smell plate + .15', r['ALL']['far_reached'], r['ALLFLAT']['far_reached'] + .15, r['ALL']['far_reached'] - r['ALLFLAT']['far_reached'] - .15, r['ALLFLAT']['far_reached'])])(D['food']),
 '5 salt': lambda D: se2(D['grad'], 'salt', 1),
 '6 slowing': lambda D: (lambda a: [('speed on food against .7 x off food', a['speed_on'], .7 * a['speed_off'], .7 * a['speed_off'] - a['speed_on'], a['speed_off']), ('moves on food', a['speed_on'], 0., a['speed_on'], None)])(D['food']['ALL']),
 '7 eating': lambda D: (lambda a: [('pumping on food against 1.5 x off', a['pump_on'], 1.5 * a['pump_off'], a['pump_on'] - 1.5 * a['pump_off'], a['pump_off'])])(D['food']['ALL']),
 '8 search': lambda D: (lambda a: [('body back-ups after leaving against 1.5 x never met', a['waved_after_leaving'], 1.5 * a['waved_never_met'], a['waved_after_leaving'] - 1.5 * a['waved_never_met'], a['waved_never_met'])])(D['food']['ALL']),
 '9 touch, front': lambda D: touch(D, 'front'), '9 touch, tail': lambda D: speedup(D, 'tail'), '10 nose touch': lambda D: touch(D, 'nose'), '11 harmful chemical': lambda D: touch(D, 'repel'),
 '12b CO2': lambda D: se2(D['cue'], 'co2', -1), '13 temperature': lambda D: se2(D['grad'], 'temp', -1), '14 light': lambda D: touch(D, 'light'), '15b scent': lambda D: se2(D['cue'], 'scent', -1),
 '16b rest when full': lambda D: (lambda a, h: [('rests on food', a.get('rest_on_food') or 0, .5, (a.get('rest_on_food') or 0) - .5, None), ('speed there against half the hungry speed off food', abs(a['speed_on']), .5 * abs(h['speed_off']), .5 * abs(h['speed_off']) - abs(a['speed_on']), abs(h['speed_off']))])(D['sated']['ALL'], D['food']['ALL']),
 '17 defecation': lambda D: (lambda a: [('rear bend against 1.2 x five s later', a['defec_rear_bend'], 1.2 * a['defec_rear_bend_5s_later'], a['defec_rear_bend'] - 1.2 * a['defec_rear_bend_5s_later'], a['defec_rear_bend_5s_later'])])(D['free']['ALL']),
 '18 tap': lambda D: touch(D, 'tap'),
 '19a speed forward': lambda D: band('forward speed off food', D['food']['ALL']['speed_off']), '19b speed whole run': lambda D: band('speed whole run', D['free']['ALL']['speed']), '19c speed backing': lambda D: band('backing speed', -D['free']['ALL']['hold_speed'])}
ABIL = [('straight course', ['1 straight course']), ('back-up', ['2 back-up']), ('turn', ['3 turn']), ('food by smell', ['4 food by smell']), ('salt', ['5 salt']), ('slowing', ['6 slowing']), ('eating', ['7 eating']), ('search', ['8 search']), ('body touch', ['9 touch, front', '9 touch, tail']), ('nose touch', ['10 nose touch']), ('harmful chemical', ['11 harmful chemical']), ('CO2', ['12b CO2']), ('temperature', ['13 temperature']), ('light', ['14 light']), ('scent', ['15b scent']), ('rest when full', ['16b rest when full']), ('defecation', ['17 defecation']), ('tap', ['18 tap']), ('speed', ['19a speed forward', '19b speed whole run', '19c speed backing'])]
PYTHON = {'back-up', 'body touch', 'scent', 'search'} if os.environ.get('OLD_MAIN') == '1' else set()      # main is cells-only from version 12 (27 Dec); OLD_MAIN=1 counts version 11 as before      # still done by a Python rule on main: open whatever the score
ALLD = {n: load(n) for n in set(RUNS) | set(JUDGE)}
def row(r, f, D):      # 27 Dec: a turn row with no quiet moments to compare against (turn_sham_deg null: the worm backs too often) is unreadable, and unreadable is counted as short, never as a pass
    if r == '3 turn' and None in (D['free']['ALL'].get('turn_deg'), D['free']['ALL'].get('turn_sham_deg')): return [('turn unreadable (no quiet moments to compare)', float('nan'), float('nan'), -999., None)]
    if (r == '2 back-up' and not D['free']['ALL'].get('revbody')) or (r == '8 search' and None in (D['food']['ALL'].get('waved_after_leaving'), D['food']['ALL'].get('waved_never_met'))): return [('body not measured in this run', float('nan'), float('nan'), -999., None)] * (2 if r[0] == '2' else 1)
    return f(D)      # rows 2 and 8 are read from the moving body since 2026-12-27 18:32 , marks unchanged
C = {n: {r: row(r, f, ALLD[n]) for r, f in ROWS.items()} for n in ALLD}
B4 = ['main_v12_b22', 'main_v12_b17', 'main_v12_b20', 'main_v12_b21s7002']      # the version 11 repeats never measured the body, so the error of rows 2 and 8 comes from the four version 12 repeats
def part(n, p):
    fs = sorted(glob.glob(f'{H}/../out/gq/*_mt_{n}_{p}/log')); return next(json.loads(l[7:]) for l in open(fs[-1]) if l.startswith('RESULT ')) if fs else {}
CB = {n: {r: row(r, ROWS[r], {p: part(n, p)}) for r, p in (('2 back-up', 'free'), ('8 search', 'food'))} for n in B4}
E = {r: [statistics.stdev([(CB if r in ('2 back-up', '8 search') else C)[n][r][i][3] for n in (B4 if r in ('2 back-up', '8 search') else RUNS)]) for i in range(len(C[RUNS[0]][r]))] for r in ROWS}
print('Error E per condition = sd of the margin over', ', '.join(RUNS))
ST = {}
for n in JUDGE:
    old = new = 0; print(f'\n== {n}\n| ability | old way | within error | conditions that are short: number, bar, short by, E |\n|---|---|---|---|')
    for ab, rows in ABIL:
        o = True; w = True; notes = []; flag = []
        for r in rows:
            for i, (txt, x, bar, m, base) in enumerate(C[n][r]):
                e = E[r][i]
                if m < 0:
                    o = False; ok = m >= -e; w = w and ok; allshort = all((CB[k] if r in ('2 back-up', '8 search') else C[k])[r][i][3] < 0 for k in (B4 if r in ('2 back-up', '8 search') else RUNS))
                    notes.append(f"{r}: {txt}: {x:.3f}, bar {bar:.3f}, short by {-m:.3f}, E {e:.3f} ({'within' if ok else 'outside'})")
                    if ok and base is not None and e > abs(bar - base) / 3: flag.append(f'FLAG {r}: E {e:.3f} is over a third of the bar-to-baseline distance {abs(bar - base):.3f}')
                    if ok and -m > e / 2 and allshort: flag.append(f'FLAG {r}: short in all four repeats and by more than half of E')
        py = ab in PYTHON; old += o and not py; cnt = w and not py and not flag; new += cnt
        ST.setdefault(n, {})[ab] = 'open' if py else 'yes' if cnt else 'held' if (w and flag) else 'no'
        print(f"| {ab} | {'open (Python rule)' if py else 'YES' if o else 'no'} | {'open (Python rule)' if py else 'YES' if cnt else ('held: ' + '; '.join(flag)) if (w and flag) else 'no'} | {' / '.join(notes)} |")
    print(f'count old way {old} of 20, within error {new} of 20 (body sense, ability 20, has no row here: NO)')
print('JSON ' + json.dumps(ST))
