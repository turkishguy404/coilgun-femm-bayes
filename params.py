"""Proje v2 - tum sabitler ve arama uzayi (2204/A simulasyon projesi)."""
import math
import os

# ---------- Paths ----------
BASE = os.path.dirname(os.path.abspath(__file__))
TABLE_DIR = os.path.join(BASE, "tablolar")
OUT_DIR = os.path.join(BASE, "sonuclar")

# ---------- Geometry (mm) ----------
RI_MM, RO_MM = 5.0, 15.0          # bobin ic / dis yaricap
RP_MM, LP_MM = 4.0, 30.0          # mermi yaricap / boy (8 x 30 mm)
D_WIRE, INS = 1.0e-3, 0.08e-3     # tel capi ve yalitim (m)
FILL = 0.90                       # sarim doluluk carpani
RHO_CU = 2.0e-8                   # ohm*m
R_EXTRA = 0.08                    # ohm: kablo + anahtar + ESR
C_FARAD = 2200e-6
VOLTS = (30.0, 40.0, 50.0)
F_AC = 50.0                       # Hz, zaman-harmonik cozum frekansi

# ---------- Projectile types ----------
TYPES = ("solid", "slot", "wire", "ferrite")
TYPE_NAMES = {"solid": "Masif çelik", "slot": "Yarıklı çelik",
              "wire": "Tel demeti", "ferrite": "Ferrit"}
RHO = {"solid": 7850.0, "slot": 7850.0 * 0.92, "wire": 7850.0 * 0.80, "ferrite": 4800.0}
SIGMA_STEEL = 5.8                 # MS/m (FEMM 1010 celik)
SLOT_SIGMA_FACTOR = 0.2           # yarikli mermide etkin iletkenlik carpani (varsayim)
WIRE_FILL = 0.80                  # tel demeti doluluk orani (varsayim)
FERRITE_MUR, FERRITE_BS = 2000.0, 0.45

# ---------- FEMM table grid ----------
LC_GRID = (20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0)   # bobin boyu (mm)
X_HALF_N = 9                      # yarim eksende konum sayisi (simetri ile aynalanir)
U_N = 6                           # amper-sarim duzeyi (0 dahil)
U_MAX = 30000.0
MESH = {"kaba": (2.0, 3.0), "orta": (1.0, 2.0), "ince": (0.5, 1.0)}   # (mermi, bobin) mm
PROD_MESH = "orta"

SETS = {   # ad: (malzeme, sigma MS/m, frekans Hz)
    "dc_steel": ("steel", 0.0, 0.0),
    "dc_wire": ("wire", 0.0, 0.0),
    "dc_ferrite": ("ferrite", 0.0, 0.0),
    "ac_ref": ("steel", 0.0, F_AC),
    "ac_solid": ("steel", SIGMA_STEEL, F_AC),
    "ac_slot": ("steel", SIGMA_STEEL * SLOT_SIGMA_FACTOR, F_AC),
}

# ---------- Circuit simulation ----------
J_MAX = 60e6                      # A/m2, darbe icin tel akim yogunlugu siniri
DT, N_STEPS = 25e-6, 1200         # 30 ms
TAU_GATE = 5e-5                   # s, anahtar gecis genisligi

# ---------- Search space ----------
N_FRAC = (0.3, 1.0)               # sarim sayisi / N_max(lc)
D0_MIN_MM = -10.0                 # mermi ucu baslangicta bobin girisinin ne kadar gerisinde
TCUT_MS = (1.0, 16.0)             # akim kesme suresi
GRID_SHAPE = (7, 8, 8, 10)        # lc, sarim, baslangic, kesme


def n_max(lc_mm):
    d_ins = D_WIRE + INS
    return FILL * (lc_mm * 1e-3) * ((RO_MM - RI_MM) * 1e-3) / d_ins ** 2


def coil_resistance(n_turns):
    r_mean = 0.5 * (RI_MM + RO_MM) * 1e-3
    return RHO_CU * n_turns * 2 * math.pi * r_mean / (math.pi * D_WIRE ** 2 / 4) + R_EXTRA


def table_path(setname, lc, mock=False):
    d = TABLE_DIR + ("_mock" if mock else "")
    return os.path.join(d, f"{setname}_{lc:.1f}.npz")
