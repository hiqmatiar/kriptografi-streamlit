import numpy as np


def check_bijective_and_balance(sbox):
    """
    Memeriksa syarat wajib S-box 8-bit:
    1. Bijektif: elemen 0-255 unik, panjang 256.
    2. Balance: setiap bit output (0..7) memiliki tepat 128 bit '0' dan 128 bit '1'.
    """
    sbox = np.asarray(sbox, dtype=np.int32)
    if sbox.shape != (256,):
        return False, False

    # Cek Bijektif
    is_bijective = (
        len(np.unique(sbox)) == 256 and np.min(sbox) == 0 and np.max(sbox) == 255
    )

    # Cek Balance per bit output
    is_balanced = True
    for bit in range(8):
        ones = np.sum((sbox >> bit) & 1)
        if ones != 128:
            is_balanced = False
            break

    return is_bijective, is_balanced


def _fwht(a):
    """Fast Walsh-Hadamard Transform untuk mempercepat kalkulasi NL dan LAP."""
    h = 1
    a = a.astype(np.int32).copy()
    n = len(a)
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                x = a[j]
                y = a[j + h]
                a[j] = x + y
                a[j + h] = x - y
        h *= 2
    return a


def _boolean_nonlinearity(f_bits):
    """Menghitung Nonlinearity dari sebuah fungsi Boolean 8-variabel."""
    # Ubah bit {0, 1} menjadi {1, -1}
    seq = 1 - 2 * f_bits
    walsh = _fwht(seq)
    max_abs_walsh = np.max(np.abs(walsh))
    return int(128 - (max_abs_walsh // 2))


def compute_nl(sbox):
    """Menghitung Nonlinearity (NL) minimum dari 8 fungsi Boolean komponen S-box."""
    sbox = np.asarray(sbox, dtype=np.int32)
    nls = []
    for bit in range(8):
        f_bits = (sbox >> bit) & 1
        nls.append(_boolean_nonlinearity(f_bits))
    return min(nls), np.mean(nls)


def compute_sac(sbox):
    """Menghitung Strict Avalanche Criterion (SAC) rata-rata dan matriks 8x8-nya."""
    sbox = np.asarray(sbox, dtype=np.int32)
    x = np.arange(256, dtype=np.int32)
    sac_matrix = np.zeros((8, 8), dtype=np.float64)

    for i in range(8):  # Bit input yang dibalik (flipped)
        diff = sbox[x] ^ sbox[x ^ (1 << i)]
        for j in range(8):  # Bit output yang diamati
            sac_matrix[i, j] = np.mean((diff >> j) & 1)

    return float(np.mean(sac_matrix)), sac_matrix


def compute_bic(sbox):
    """
    Menghitung Bit Independence Criterion:
    - BIC-NL: Nonlinearity minimum dari XOR setiap pasangan bit output (f_j ^ f_k)
    - BIC-SAC: SAC rata-rata dari XOR setiap pasangan bit output (f_j ^ f_k)
    """
    sbox = np.asarray(sbox, dtype=np.int32)
    x = np.arange(256, dtype=np.int32)
    bic_nl_values = []
    bic_sac_values = []

    for j in range(8):
        for k in range(j + 1, 8):
            f_jk = ((sbox >> j) & 1) ^ ((sbox >> k) & 1)
            # BIC-NL
            bic_nl_values.append(_boolean_nonlinearity(f_jk))

            # BIC-SAC
            pair_sac = []
            for i in range(8):
                avalanche = f_jk[x] ^ f_jk[x ^ (1 << i)]
                pair_sac.append(np.mean(avalanche))
            bic_sac_values.append(np.mean(pair_sac))

    return min(bic_nl_values), float(np.mean(bic_sac_values))


def compute_lap(sbox):
    """
    Menghitung Linear Approximation Probability (LAP) maksimum.
    Menggunakan Persamaan (7) pada artikel: max |#{x | x.Gx = S(x).Gy}/256 - 0.5|
    """
    sbox = np.asarray(sbox, dtype=np.int32)
    x = np.arange(256, dtype=np.int32)
    max_bias = 0

    for mask_y in range(1, 256):
        # Paritas bit dari (sbox[x] & mask_y)
        parity_y = np.zeros(256, dtype=np.int32)
        for bit in range(8):
            if (mask_y >> bit) & 1:
                parity_y ^= (sbox[x] >> bit) & 1

        seq = 1 - 2 * parity_y
        walsh = _fwht(seq)
        # Abaikan mask_x = 0, ambil nilai absolut Walsh terbesar
        # Karena |Walsh| = |2 * count - 256|, maka |count/256 - 0.5| = |Walsh| / 512
        current_max = np.max(np.abs(walsh[1:]))
        if current_max > max_bias:
            max_bias = current_max

    return float(max_bias / 512.0)


def compute_dap(sbox):
    """
    Menghitung Differential Approximation Probability (DAP) maksimum.
    Menggunakan Persamaan (8) pada artikel: max_{dx!=0, dy} #{x | S(x)^S(x^dx)=dy} / 256
    """
    sbox = np.asarray(sbox, dtype=np.int32)
    x = np.arange(256, dtype=np.int32)
    max_count = 0

    for dx in range(1, 256):
        dy = sbox[x] ^ sbox[x ^ dx]
        counts = np.bincount(dy, minlength=256)
        current_max = np.max(counts)
        if current_max > max_count:
            max_count = current_max

    return float(max_count / 256.0)


def evaluate_sbox(sbox, name="Custom S-box"):
    """Fungsi utama untuk mengevaluasi seluruh kriteria S-box."""
    is_bij, is_bal = check_bijective_and_balance(sbox)
    if not (is_bij and is_bal):
        return {
            "Name": name,
            "Valid": False,
            "Bijective": is_bij,
            "Balance": is_bal,
        }

    nl_min, nl_avg = compute_nl(sbox)
    sac_avg, _ = compute_sac(sbox)
    bic_nl, bic_sac = compute_bic(sbox)
    lap = compute_lap(sbox)
    dap = compute_dap(sbox)

    # Metrik gabungan dari artikel (Persamaan 9 dan Persamaan 20)
    s_metric = (abs(sac_avg - 0.5) + abs(bic_sac - 0.5)) / 2.0
    sv_metric = (
        (120 - nl_min) + abs(0.5 - sac_avg) + (120 - bic_nl) + abs(0.5 - bic_sac)
    )

    return {
        "Name": name,
        "Valid": True,
        "Bijective": is_bij,
        "Balance": is_bal,
        "NL": nl_min,
        "NL_Avg": round(nl_avg, 4),
        "SAC": round(sac_avg, 5),
        "BIC-NL": bic_nl,
        "BIC-SAC": round(bic_sac, 5),
        "LAP": round(lap, 5),
        "DAP": round(dap, 6),
        "S_value": round(s_metric, 5),
        "SV": round(sv_metric, 6),
    }


# =====================================================================
# VALIDASI AKURASI DENGAN S-BOX AES STANDAR & S-BOX_44 ARTIKEL DOSEN
# =====================================================================
if __name__ == "__main__":
    # Tabel 2 dari Artikel: AES S-box Standar
    AES_SBOX = [
        99,
        124,
        119,
        123,
        242,
        107,
        111,
        197,
        48,
        1,
        103,
        43,
        254,
        215,
        171,
        118,
        202,
        130,
        201,
        125,
        250,
        89,
        71,
        240,
        173,
        212,
        162,
        175,
        156,
        164,
        114,
        192,
        183,
        253,
        147,
        38,
        54,
        63,
        247,
        204,
        52,
        165,
        229,
        241,
        113,
        216,
        49,
        21,
        4,
        199,
        35,
        195,
        24,
        150,
        5,
        154,
        7,
        18,
        128,
        226,
        235,
        39,
        178,
        117,
        9,
        131,
        44,
        26,
        27,
        110,
        90,
        160,
        82,
        59,
        214,
        179,
        41,
        227,
        47,
        132,
        83,
        209,
        0,
        237,
        32,
        252,
        177,
        91,
        106,
        203,
        190,
        57,
        74,
        76,
        88,
        207,
        208,
        239,
        170,
        251,
        67,
        77,
        51,
        133,
        69,
        249,
        2,
        127,
        80,
        60,
        159,
        168,
        81,
        163,
        64,
        143,
        146,
        157,
        56,
        245,
        188,
        182,
        218,
        33,
        16,
        255,
        243,
        210,
        205,
        12,
        19,
        236,
        95,
        151,
        68,
        23,
        196,
        167,
        126,
        61,
        100,
        93,
        25,
        115,
        96,
        129,
        79,
        220,
        34,
        42,
        144,
        136,
        70,
        238,
        184,
        20,
        222,
        94,
        11,
        219,
        224,
        50,
        58,
        10,
        73,
        6,
        36,
        92,
        194,
        211,
        172,
        98,
        145,
        149,
        228,
        121,
        231,
        200,
        55,
        109,
        141,
        213,
        78,
        169,
        108,
        86,
        244,
        234,
        101,
        122,
        174,
        8,
        186,
        120,
        37,
        46,
        28,
        166,
        180,
        198,
        232,
        221,
        116,
        31,
        75,
        189,
        139,
        138,
        112,
        62,
        181,
        102,
        72,
        3,
        246,
        14,
        97,
        53,
        87,
        185,
        134,
        193,
        29,
        158,
        225,
        248,
        152,
        17,
        105,
        217,
        142,
        148,
        155,
        30,
        135,
        233,
        206,
        85,
        40,
        223,
        140,
        161,
        137,
        13,
        191,
        230,
        66,
        104,
        65,
        153,
        45,
        15,
        176,
        84,
        187,
        22,
    ]

    # Tabel 16 dari Artikel: S-box44 dibangun dari matriks afin K44 (identik dengan tabel paper).
    # Dibangun ulang (bukan diketik manual) agar bebas salah ketik.
    from reference_sboxes import SBOX44
    SBOX_44 = [int(v) for v in SBOX44]

    for sb, label in [(AES_SBOX, "AES Standard"), (SBOX_44, "Article S-box_44")]:
        res = evaluate_sbox(sb, label)
        print(f"=== {res['Name']} ===")
        for k, v in res.items():
            if k != "Name":
                print(f"  {k:10}: {v}")
        print()