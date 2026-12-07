"""
sbox_generator.py
Dua pendekatan konstruksi S-box berbasis optimasi:

A. Simulated Annealing (SA) pada representasi PERMUTASI 0..255
   - Individu = permutasi -> bijektif & balance otomatis terjamin.
   - Langkah = tukar (swap) dua posisi.
   - Fungsi penilai (cost, makin kecil makin baik) berbasis spektrum Walsh
     dan tabel DDT, sehingga memaksa NL/BIC-NL naik dan LAP/DAP turun.

B. Genetic Algorithm (GA) HIBRID pada parameter konstruksi gaya AES
   S(x) = A * x^{-1} (mod p(x)) XOR c
   - Gen = (polinomial irreducible p, matriks affine 8x8 A, konstanta c).
   - NL = 112, LAP = 0.0625, DAP = 0.015625 dijamin oleh invers GF(2^8).
   - GA mengoptimalkan SAC & BIC-SAC (fitness = |0.5-SAC| + |0.5-BIC-SAC|,
     mengikuti nilai S pada paper Alamsyah dkk.).
"""
import time
import numpy as np

from sbox_metrics import PARITY, HADAMARD, sac, bic_sac, evaluate
from gf_affine import build_sbox, is_invertible, irreducible_polys

# =====================================================================
# A. SIMULATED ANNEALING PADA PERMUTASI
# =====================================================================
_B = np.arange(1, 256)
# 36 fungsi yang diukur NL & BIC-NL: 8 bit output + 28 pasangan XOR bit output
_KEY_MASKS = [1 << i for i in range(8)] + [(1 << i) | (1 << j) for i in range(8) for j in range(i + 1, 8)]
_KEY = np.array(_KEY_MASKS) - 1
_OTHER = np.setdiff1d(np.arange(255), _KEY)
_X = np.arange(256)


def walsh_all_components(s):
    """Spektrum Walsh dari 255 kombinasi linear bit output (baris b = 1..255)."""
    comps = PARITY[np.bitwise_and.outer(_B, s)].astype(np.float32)
    return (1.0 - 2.0 * comps) @ HADAMARD.T


def ddt_nonzero(s):
    idx = (_X[:, None] * 256 + (s[None, :] ^ s[_X[None, :] ^ _X[:, None]])).ravel()
    return np.bincount(idx, minlength=65536).reshape(256, 256)[1:]


class PermutationCost:
    """
    cost(S) = sum_{f in NL/BIC-NL}  max(0, |W_f| - thr)^R
            + w_other * sum_{f lain} max(0, |W_f| - thr)^R      (mengontrol LAP)
            + w_ddt   * sum_{dx!=0}   max(0, DDT - 4)^2         (mengontrol DAP)
    |W| maksimum yang kecil <=> NL besar (NL = 128 - max|W|/2) dan LAP kecil.
    """

    def __init__(self, thr=20, R=3, w_other=0.3, w_ddt=20.0):
        self.thr, self.R, self.w_other, self.w_ddt = thr, R, w_other, w_ddt

    def __call__(self, s):
        A = np.abs(walsh_all_components(s))
        c = (np.maximum(A[_KEY] - self.thr, 0) ** self.R).sum()
        c += self.w_other * (np.maximum(A[_OTHER] - self.thr, 0) ** self.R).sum()
        if self.w_ddt:
            c += self.w_ddt * (np.maximum(ddt_nonzero(s) - 4, 0) ** 2).sum()
        return float(c)


def simulated_annealing(iterations=200_000, seed=0, cost=None, t_end_ratio=1e-4,
                        log_every=1000, verbose=True):
    """
    SA dengan pendinginan geometrik T_k = T0 * alpha^k.
    T0 dikalibrasi dari rata-rata selisih cost pada 100 langkah acak.
    Mengembalikan (S-box terbaik, riwayat [(iterasi, cost_sekarang, cost_terbaik)]).
    """
    rng = np.random.default_rng(seed)
    cost = cost or PermutationCost()
    s = rng.permutation(256)
    c = cost(s)

    deltas = []
    for _ in range(100):
        i, j = rng.integers(0, 256, 2)
        t = s.copy()
        t[i], t[j] = t[j], t[i]
        deltas.append(abs(cost(t) - c))
    T = 0.3 * float(np.mean(deltas)) + 1e-9
    alpha = t_end_ratio ** (1.0 / iterations)

    best, best_c = s.copy(), c
    history = [(0, c, best_c)]
    t0 = time.time()
    for k in range(1, iterations + 1):
        i, j = rng.integers(0, 256, 2)
        if i == j:
            continue
        s[i], s[j] = s[j], s[i]
        cn = cost(s)
        if cn <= c or rng.random() < np.exp((c - cn) / T):
            c = cn
            if c < best_c:
                best_c, best = c, s.copy()
        else:
            s[i], s[j] = s[j], s[i]          # tolak -> kembalikan
        T *= alpha
        if k % log_every == 0:
            history.append((k, c, best_c))
            if verbose and k % (log_every * 20) == 0:
                print(f"  [SA seed {seed}] iter {k:>7d}  cost {c:12.1f}  best {best_c:12.1f}  "
                      f"T {T:9.3f}  ({time.time() - t0:.0f}s)", flush=True)
    return best, history


# =====================================================================
# B. GENETIC ALGORITHM HIBRID (affine + invers GF(2^8))
# =====================================================================
POLYS = irreducible_polys()          # 30 polinomial irreducible derajat 8


def random_invertible_matrix(rng):
    while True:
        rows = [int(v) for v in rng.integers(1, 256, 8)]
        if is_invertible(rows):
            return rows


class Individual:
    __slots__ = ("poly", "rows", "const", "fitness", "sbox", "sac", "bic_sac")

    def __init__(self, poly, rows, const):
        self.poly, self.rows, self.const = poly, list(rows), int(const)
        self.fitness = None

    def evaluate(self):
        self.sbox = build_sbox(self.rows, self.const, self.poly)
        self.sac = sac(self.sbox)
        self.bic_sac = bic_sac(self.sbox)
        fixed = int(np.sum(self.sbox == np.arange(256)) + np.sum(self.sbox == (255 - np.arange(256))))
        # fitness = nilai S paper (+ penalti kecil jika ada fixed point / opposite fixed point)
        self.fitness = abs(0.5 - self.sac) + abs(0.5 - self.bic_sac) + 0.001 * fixed
        return self.fitness


def _crossover(a, b, rng):
    """Uniform crossover per baris matriks; poly dan konstanta diambil dari salah satu induk."""
    for _ in range(20):
        rows = [a.rows[i] if rng.random() < 0.5 else b.rows[i] for i in range(8)]
        if is_invertible(rows):
            break
    else:
        rows = list(a.rows)
    poly = a.poly if rng.random() < 0.5 else b.poly
    const = a.const if rng.random() < 0.5 else b.const
    return Individual(poly, rows, const)


def _mutate(ind, rng, p_bit=0.03, p_poly=0.1, p_const=0.2):
    rows = list(ind.rows)
    for _ in range(20):
        trial = [r ^ int(sum(1 << k for k in range(8) if rng.random() < p_bit)) for r in rows]
        if is_invertible(trial):
            rows = trial
            break
    poly = int(rng.choice(POLYS)) if rng.random() < p_poly else ind.poly
    const = int(rng.integers(0, 256)) if rng.random() < p_const else ind.const
    return Individual(poly, rows, const)


def genetic_algorithm(pop_size=60, generations=120, elite=4, tournament=3, seed=0, verbose=True):
    rng = np.random.default_rng(seed)
    pop = [Individual(int(rng.choice(POLYS)), random_invertible_matrix(rng), int(rng.integers(0, 256)))
           for _ in range(pop_size)]
    for ind in pop:
        ind.evaluate()
    history = []
    t0 = time.time()
    for g in range(generations):
        pop.sort(key=lambda z: z.fitness)
        history.append((g, pop[0].fitness, float(np.mean([z.fitness for z in pop]))))
        if verbose and g % 10 == 0:
            print(f"  [GA] gen {g:>4d}  best {pop[0].fitness:.5f}  "
                  f"(SAC {pop[0].sac:.5f}, BIC-SAC {pop[0].bic_sac:.5f})  ({time.time() - t0:.0f}s)", flush=True)
        new = pop[:elite]
        while len(new) < pop_size:
            pa = min(rng.choice(pop, tournament, replace=False), key=lambda z: z.fitness)
            pb = min(rng.choice(pop, tournament, replace=False), key=lambda z: z.fitness)
            child = _mutate(_crossover(pa, pb, rng), rng)
            child.evaluate()
            new.append(child)
        pop = new
    pop.sort(key=lambda z: z.fitness)
    history.append((generations, pop[0].fitness, float(np.mean([z.fitness for z in pop]))))
    return pop[0], history
