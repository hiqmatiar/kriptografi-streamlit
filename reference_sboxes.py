"""S-box pembanding: AES asli dan S-box44 (Alamsyah dkk., 2024)."""
from gf_affine import build_sbox, AES_MATRIX, AES_CONST, AES_POLY

AES_SBOX = build_sbox(AES_MATRIX, AES_CONST, AES_POLY)

# Matriks affine K44 dari paper (baris 0..7)
K44 = [0b01010111, 0b10101011, 0b11010101, 0b11101010,
       0b01110101, 0b10111010, 0b01011101, 0b10101110]
SBOX44 = build_sbox(K44, 0x63, AES_POLY)

# Tabel 16 paper, untuk verifikasi bahwa SBOX44 dibangun dengan benar
SBOX44_PAPER_ROW0 = [99, 205, 85, 71, 25, 127, 113, 219, 63, 244, 109, 159, 11, 228, 94, 214]
