"""
sbox_metrics.py
Fungsi penguji S-box 8-bit: Balance, Bijektif, NL, SAC, BIC-NL, BIC-SAC, LAP, DAP.
Definisi mengikuti Alamsyah dkk. (Nonlinear Dyn, 2024) sehingga hasil untuk
S-box AES cocok dengan Tabel 19 paper (NL 112, SAC 0.50488, BIC-NL 112,
BIC-SAC 0.50460, LAP 0.0625, DAP 0.01563).
"""
import numpy as np

N = 256
X = np.arange(N, dtype=np.uint8)

# Matriks Hadamard 256x256 (untuk Walsh-Hadamard Transform)
_bits_dot = np.array([[bin(a & x).count("1") & 1 for x in range(N)] for a in range(N)], dtype=np.int8)
HADAMARD = (1 - 2 * _bits_dot).astype(np.float32)          # H[a,x] = (-1)^(a.x)
PARITY = np.array([bin(v).count("1") & 1 for v in range(N)], dtype=np.uint8)


def to_array(sbox):
    s = np.asarray(sbox, dtype=np.int64).ravel()
    if s.size != 256:
        raise ValueError("S-box harus berisi 256 nilai")
    return s


def output_bits(sbox):
    """Matriks 8x256: baris i = fungsi Boolean f_i(x) = bit ke-i dari S(x)."""
    s = to_array(sbox)
    return np.array([(s >> i) & 1 for i in range(8)], dtype=np.uint8)


# ------------------------------------------------------------------ syarat wajib
def is_bijective(sbox):
    s = to_array(sbox)
    return bool(np.array_equal(np.sort(s), np.arange(256)))


def balance(sbox):
    """Jumlah (nol, satu) untuk setiap bit output. Balance jika semua (128,128)."""
    f = output_bits(sbox)
    ones = f.sum(axis=1)
    counts = [(int(256 - o), int(o)) for o in ones]
    return all(c == (128, 128) for c in counts), counts


# ------------------------------------------------------------------ Walsh / NL
def walsh(f):
    """Spektrum Walsh fungsi Boolean f (array 0/1 panjang 256 atau matriks k x 256)."""
    signs = 1.0 - 2.0 * np.asarray(f, dtype=np.float32)
    return signs @ HADAMARD.T


def nonlinearity_bool(f):
    w = walsh(f)
    return (256 - np.abs(w).max(axis=-1)) / 2


def nonlinearity(sbox):
    """NL setiap bit output f0..f7. NL S-box = minimum (juga dilaporkan rata-rata)."""
    nl = nonlinearity_bool(output_bits(sbox))
    return nl.astype(int)


def nonlinearity_all_components(sbox):
    """NL terkecil dari seluruh 255 kombinasi linear bit output (definisi paling ketat)."""
    s = to_array(sbox)
    comps = PARITY[np.bitwise_and.outer(np.arange(1, 256), s)]   # 255 x 256
    return int(nonlinearity_bool(comps).min())


# ------------------------------------------------------------------ SAC
def sac_matrix(sbox):
    """M[i,j] = peluang bit output j berubah ketika bit input i dibalik."""
    s = to_array(sbox)
    M = np.zeros((8, 8))
    for i in range(8):
        diff = s ^ s[X ^ (1 << i)]
        for j in range(8):
            M[i, j] = ((diff >> j) & 1).mean()
    return M


def sac(sbox):
    return float(sac_matrix(sbox).mean())


# ------------------------------------------------------------------ BIC
def bic_nl_matrix(sbox):
    f = output_bits(sbox)
    M = np.full((8, 8), np.nan)
    for j in range(8):
        for k in range(8):
            if j != k:
                M[j, k] = nonlinearity_bool(f[j] ^ f[k])
    return M


def bic_nl(sbox):
    M = bic_nl_matrix(sbox)
    return int(np.nanmin(M))


def bic_sac_matrix(sbox):
    """M[j,k] = rata-rata SAC dari f_j XOR f_k terhadap 8 bit input."""
    s = to_array(sbox)
    f = output_bits(sbox)
    M = np.full((8, 8), np.nan)
    for j in range(8):
        for k in range(8):
            if j == k:
                continue
            g = f[j] ^ f[k]
            vals = [(g ^ g[X ^ (1 << i)]).mean() for i in range(8)]
            M[j, k] = np.mean(vals)
    return M


def bic_sac(sbox):
    return float(np.nanmean(bic_sac_matrix(sbox)))


# ------------------------------------------------------------------ LAP / DAP
def lat(sbox):
    """Linear Approximation Table: LAT[a,b] = #{x : a.x = b.S(x)} - 128."""
    s = to_array(sbox)
    comps = PARITY[np.bitwise_and.outer(np.arange(256), s)]      # b x 256
    W = walsh(comps)                                              # W[b,a]
    return (W.T / 2).astype(int)                                  # [a,b]


def lap(sbox):
    L = np.abs(lat(sbox))
    L[0, 0] = 0
    return float(L[1:, 1:].max() / 256)


def ddt(sbox):
    """Difference Distribution Table: DDT[dx,dy] = #{x : S(x) ^ S(x^dx) = dy}."""
    s = to_array(sbox)
    D = np.zeros((256, 256), dtype=int)
    for dx in range(256):
        D[dx] = np.bincount(s ^ s[X ^ dx], minlength=256)
    return D


def dap(sbox):
    D = ddt(sbox)
    return float(D[1:].max() / 256)


# ------------------------------------------------------------------ ringkasan
def s_value(sac_v, bic_sac_v):
    """S-value (Pers. 9 paper): rata-rata jarak SAC dan BIC-SAC ke 0.5 (makin kecil makin baik)."""
    return (abs(sac_v - 0.5) + abs(bic_sac_v - 0.5)) / 2.0


def sv_value(nl_min, sac_v, bic_nl_min, bic_sac_v):
    """SV (Pers. 20 paper): gabungan 4 kriteria (makin kecil makin baik)."""
    return (120 - nl_min) + abs(0.5 - sac_v) + (120 - bic_nl_min) + abs(0.5 - bic_sac_v)


def evaluate(sbox):
    bal_ok, _ = balance(sbox)
    nl = nonlinearity(sbox)
    bnl = bic_nl_matrix(sbox)
    sac_v, bic_sac_v = sac(sbox), bic_sac(sbox)
    return {
        "Bijektif": is_bijective(sbox),
        "Balance": bal_ok,
        "NL (min)": int(nl.min()),
        "NL (rata-rata)": float(nl.mean()),
        "SAC": sac_v,
        "BIC-NL (min)": int(np.nanmin(bnl)),
        "BIC-NL (rata-rata)": float(np.nanmean(bnl)),
        "BIC-SAC": bic_sac_v,
        "LAP": lap(sbox),
        "DAP": dap(sbox),
        "S-value": s_value(sac_v, bic_sac_v),
        "SV": sv_value(int(nl.min()), sac_v, int(np.nanmin(bnl)), bic_sac_v),
    }


def print_table(results: dict):
    names = list(results)
    keys = list(results[names[0]])
    w = max(14, *(len(n) + 2 for n in names))
    print("Kriteria".ljust(20) + "".join(n.rjust(w) for n in names))
    for k in keys:
        row = k.ljust(20)
        for n in names:
            v = results[n][k]
            if isinstance(v, bool):
                txt = "Ya" if v else "Tidak"
            elif isinstance(v, float):
                txt = f"{v:.5f}"
            else:
                txt = str(v)
            row += txt.rjust(w)
        print(row)


def format_sbox(sbox):
    s = to_array(sbox).reshape(16, 16)
    lines = ["     " + " ".join(f"{c:>3X}" for c in range(16))]
    for r in range(16):
        lines.append(f"{r:>3X}  " + " ".join(f"{v:>3d}" for v in s[r]))
    return "\n".join(lines)
