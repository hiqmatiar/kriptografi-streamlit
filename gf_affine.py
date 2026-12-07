"""
gf_affine.py
Aritmetika GF(2^8) dan konstruksi S-box gaya AES: S(x) = A * x^-1 XOR c.
Representasi matriks: list 8 integer, baris ke-i = bitmask 8 bit (MSB = kolom 0),
mengikuti penulisan matriks di paper / slide (baris atas = bit output b0).
"""
import numpy as np

AES_POLY = 0x11B           # x^8 + x^4 + x^3 + x + 1
AES_CONST = 0x63
# Matriks affine AES (slide hal. 10): baris i menghasilkan bit output b_i
AES_MATRIX = [0b10001111, 0b11000111, 0b11100011, 0b11110001,
              0b11111000, 0b01111100, 0b00111110, 0b00011111]


def gf_mul(a, b, poly):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a & 0x100:
            a ^= poly
        b >>= 1
    return r


def gf_inverse_table(poly):
    inv = [0] * 256
    for a in range(1, 256):
        for b in range(1, 256):
            if gf_mul(a, b, poly) == 1:
                inv[a] = b
                break
    return inv


def irreducible_polys():
    """Semua polinomial irreducible derajat 8 (ada 30)."""
    def mod(a, m):
        dm = m.bit_length() - 1
        while a and a.bit_length() - 1 >= dm:
            a ^= m << (a.bit_length() - 1 - dm)
        return a
    res = []
    for p in range(0x100, 0x200):
        if not p & 1:
            continue
        if all(mod(p, d) for d in range(2, 32)):   # tidak punya faktor derajat 1..4
            res.append(p)
    return res


_INV_CACHE = {}


def inverse(poly):
    if poly not in _INV_CACHE:
        _INV_CACHE[poly] = np.array(gf_inverse_table(poly), dtype=np.int64)
    return _INV_CACHE[poly]


def matrix_to_np(rows):
    """8 baris bitmask -> matriks biner 8x8, M[i, j] (j=0 adalah MSB baris)."""
    return np.array([[(r >> (7 - j)) & 1 for j in range(8)] for r in rows], dtype=np.uint8)


def gf2_rank(M):
    M = M.copy() % 2
    r = 0
    for c in range(M.shape[1]):
        piv = next((i for i in range(r, M.shape[0]) if M[i, c]), None)
        if piv is None:
            continue
        M[[r, piv]] = M[[piv, r]]
        for i in range(M.shape[0]):
            if i != r and M[i, c]:
                M[i] ^= M[r]
        r += 1
    return r


def is_invertible(rows):
    return gf2_rank(matrix_to_np(rows)) == 8


def affine(rows, c, values):
    """Terapkan b = A*x XOR c. Vektor x ditulis (x0..x7) dengan x0 = LSB,
    bit output ke-i = parity(baris_i AND x_vec) seperti slide AES."""
    M = matrix_to_np(rows)                 # M[i, j]
    # kolom j pada matriks paper bersesuaian dengan bit input x_j (x0 = LSB)
    xbits = np.array([(values >> j) & 1 for j in range(8)], dtype=np.uint8)  # 8 x n
    out = (M @ xbits) % 2
    res = np.zeros_like(values)
    for i in range(8):
        res |= out[i].astype(np.int64) << i
    return res ^ c


def build_sbox(rows, c, poly=AES_POLY):
    inv = inverse(poly)
    return affine(rows, c, inv)
