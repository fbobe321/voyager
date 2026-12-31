"""Runs another script with no fixed differences between worms."""
import sys, os, runpy
H = os.path.dirname(os.path.abspath(__file__))
K = os.path.dirname(H)
sys.path[:0] = [H, K + '/rb', K]
A = sys.argv[1:]
sys.argv = ['x']
import live0 as L
I0 = L.Live.__init__

class T:

    def __init__(s, t):
        s.t = t

    def __getattr__(s, k):
        return (lambda *a, **q: 0 * s.t.randn(*a, **q)) if k == 'randn' else getattr(s.t, k)

def init(s, *a, **k):
    t = L.torch
    L.torch = T(t)
    try:
        I0(s, *a, **k)
    finally:
        L.torch = t
    assert bool((s.jg == 1).all() and (s.jj == 1).all() and (s.jt == 1).all())
    print('NOJIT factors all 1, worms', s.B, flush=True)
L.Live.__init__ = init
sys.argv = A
runpy.run_path(A[0], run_name='__main__')
