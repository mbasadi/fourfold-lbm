"""Numerical check of the general form of Proposition 2(b): a flat interface with a rational normal that is not along a
lattice axis cannot be at rest, for any Lambda > 0 and any force law (D2Q9 and D3Q19).

Rest conditions (Eq. rest of the paper) for fields that depend on the integer line index n = N.x only, in Fourier space
along n (wavenumber k), after multiplying each link by cos^2(k s/2), s = e.N:
  momentum  sum_i w_i e_i (3 c^2 e_i.F - 2 i sn c rho) / D = 0
  mass      sum_i w_i (3 i sn c e_i.F + 2 sn^2 rho) / D = 0,     c = cos(ks/2), sn = sin(ks/2), D = c^2 + 4 Lambda sn^2.
Unknowns: rho and the force vector F (dim components). A non-uniform rest state needs a nonzero null vector with
rho != 0. Claim: this happens only if ks is a multiple of 2pi for all but at most one of the components of N
(D2Q9: k a or k b in 2piZ; D3Q19: at least two of k a, k b, k c in 2piZ). For a non-axis normal these are isolated
wavenumbers, so rho is periodic in n and cannot connect two bulk phases.
Here: the smallest singular value of the (dim+1)x(dim+1) symbol restricted to rho != 0 (Schur complement) is scanned
over k in (0, 2pi) and compared with the predicted degenerate set."""
import itertools

import numpy as np

D2Q9 = [(np.array(e), w) for e, w in [((0, 0), 4 / 9)] + [(e, 1 / 9) for e in [(1, 0), (-1, 0), (0, 1), (0, -1)]]
        + [(e, 1 / 36) for e in [(1, 1), (-1, -1), (1, -1), (-1, 1)]]]
D3Q19 = [(np.zeros(3, int), 1 / 3)]
for ax in range(3):
    for sg in (1, -1):
        e = np.zeros(3, int); e[ax] = sg; D3Q19.append((e, 1 / 18))
for a, b in itertools.combinations(range(3), 2):
    for sa, sb in itertools.product((1, -1), repeat=2):
        e = np.zeros(3, int); e[a] = sa; e[b] = sb; D3Q19.append((e, 1 / 36))


def schur(lat, N, k, lam, rel=True):
    """rho-coefficient left after eliminating F: S' - v'^T M'^+ v' (>= 0; zero iff a rest mode with rho != 0)."""
    dim = len(N)
    M = np.zeros((dim, dim)); v = np.zeros(dim); S = 0.0
    for e, w in lat:
        s = float(e @ N); c, sn = np.cos(k * s / 2), np.sin(k * s / 2); h = w / (c * c + 4 * lam * sn * sn)
        M += h * c * c * np.outer(e, e); v += h * c * sn * e; S += h * sn * sn
    G = np.linalg.lstsq(M, v, rcond=None)[0]
    return (S - v @ G) / S if rel else S - v @ G


def predicted(N, k, tol=1e-9):
    """Degenerate iff cos(k N_i/2) != 0 for every i and sin(k N_i/2) != 0 for at most one i."""
    A = k * np.asarray(N) / 2
    return all(abs(np.cos(a)) > tol for a in A) and sum(abs(np.sin(a)) > tol for a in A) <= 1


if __name__ == "__main__":
    ks = np.linspace(0.05, 2 * np.pi - 0.05, 20001)  # k -> 0 is the uniform state
    cases = [(D2Q9, (1, 0)), (D2Q9, (1, 1)), (D2Q9, (2, 1)), (D2Q9, (3, 1)), (D2Q9, (3, 2)), (D2Q9, (5, 4)),
             (D3Q19, (1, 0, 0)), (D3Q19, (1, 1, 0)), (D3Q19, (1, 1, 1)), (D3Q19, (2, 1, 0)), (D3Q19, (2, 1, 1)), (D3Q19, (3, 2, 1))]
    ok_all = True
    for lat, N in cases:
        N = np.array(N)
        for lam in (0.01, 1 / 6, 0.25, 1.0, 10.0):
            vals = np.array([schur(lat, N, k, lam) for k in ks])
            # predicted degenerate wavenumbers (exact), checked separately
            kd = sorted({2 * np.pi * j / n for n in N if n for j in range(1, n)} | {np.pi * j / n for n in N if n for j in range(1, 2 * n)})
            deg = [k for k in kd if predicted(N, k)]
            if np.count_nonzero(N) <= 1:   # axis: degenerate at every k except where cos(k N_i/2) = 0 (k = pi)
                deg = [k for k in ks if predicted(N, k)]
                near = np.array([predicted(N, k) for k in ks])
                good = vals[near].max() < 1e-12 and vals[~near].min() > 0
                msg = f"axis: max on degenerate set {vals[near].max():.1e}; non-degenerate k/pi {np.round(ks[~near] / np.pi, 3).tolist()[:3]}"
            else:
                at_deg = max([abs(schur(lat, N, k, lam)) for k in deg], default=0.0)
                far = np.array([min([abs(k - d) for d in deg], default=9) > 5e-3 for k in ks])
                good = (vals[far].min() > 0) and at_deg < 1e-12
                msg = f"min away {vals[far].min():.2e}; at predicted k {at_deg:.1e}; predicted k/pi {np.round(np.array(deg) / np.pi, 3).tolist()}"
            ok_all &= good
            if lam == 0.25:
                print(f"{'D2Q9' if lat is D2Q9 else 'D3Q19'} N={tuple(N)}  {msg}  {'OK' if good else 'FAIL'}")
    print("all cases consistent with the theorem:", ok_all)
