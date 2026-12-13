"""Reference Vectorized NumPy CPU Kernel for TCLG v3.0.

Implements all 3 toggleable physical pillars of spec/physics_v3.md:
  1. enable_bio_tags (0/1): Combinatorial biogenic substrates S(L, tag) (58 uint8 matter states)
  2. enable_k12 (0/1): Hierarchical 12-bit D4-invariant folding K12 = (K_core << 4) | K_fine (4,096 keys)
  3. enable_stokes_mem (0/1): Stokes viscosity, amphiphilic curvature, and semipermeable H-membranes

Strictly preserves all 5 No-Cheating Axioms, Zero Verbs, zero abiotic monomer creation,
zero background monomer inflow, ALL DECAY=1.0, uint8 x 4 lattice state (+ optional strictly
passive iso_tag), and strict Lyapunov monotonicity Phi(t+1) <= Phi(t) at photo_inflow = 0.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

# ---------------------------------------------------------------------------
# Matter encoding (58 states, uint8)
# ---------------------------------------------------------------------------
VACUUM = 0
SUB_ASH = 1        # S0: L=0, tag=0
SUB_MIN = 1
SUB_MAX = 49       # S(L, tag) for L in 1..6, tag in 0..7: id = 2 + (L-1)*8 + tag
MON_MIN = 50       # R0..R7: matter = 50..57
MON_MAX = 57
NUM_RESIDUES = 8
NUM_BIO_TAGS = 8

# Bond bitmasks (4-bit symmetric)
BOND_N = 1
BOND_E = 2
BOND_S = 4
BOND_W = 8

# Meta bit layout
META_LOW_MASK = np.uint8(0x0F)
META_NASCENT_BIT = np.uint8(0x10)

# Energetics
E_MAX = 10
E_BOND = 3

# Margolus 2x2 offsets
MARGOLUS_OFFSETS = ((0, 0), (1, 1), (0, 1), (1, 0))

# Lookup tables (length 64 for fast uint8 indexing)
POPCOUNT4 = np.array([bin(i).count("1") for i in range(16)], dtype=np.uint8)
POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

SUB_LEVEL = np.zeros(64, dtype=np.uint8)
SUB_TAG = np.zeros(64, dtype=np.uint8)
for _m in range(2, SUB_MAX + 1):
    SUB_LEVEL[_m] = 1 + (_m - 2) // 8
    SUB_TAG[_m] = (_m - 2) % 8

IS_HYDRO = np.zeros(64, dtype=np.uint8)
V_MAX = np.zeros(64, dtype=np.uint8)
DECAY_MULT = np.zeros(64, dtype=np.float32)
for _r in range(NUM_RESIDUES):
    _mid = MON_MIN + _r
    IS_HYDRO[_mid] = 1 if (_r & 1) else 0
    V_MAX[_mid] = 3 if (_r & 3) == 3 else 2
    DECAY_MULT[_mid] = 1.0  # ALL DECAY = 1.0 strictly

# Semipermeability lookup P_CROSS[m] for Pillar 3 (enable_stokes_mem=1)
P_CROSS_SUB0 = np.float32(0.25)
P_CROSS_BIO = np.float32(0.04)
P_CROSS_POLY = np.float32(0.02)

P_CROSS = np.ones(64, dtype=np.float32)
P_CROSS[VACUUM] = np.float32(1.0)
P_CROSS[SUB_ASH] = P_CROSS_SUB0
for _m in range(2, SUB_MAX + 1):
    P_CROSS[_m] = P_CROSS_SUB0 if SUB_TAG[_m] == 0 else P_CROSS_BIO
for _m in range(MON_MIN, MON_MAX + 1):
    P_CROSS[_m] = P_CROSS_POLY

# 15 Abiotic catabolism channels (hi, lo) with hi - lo >= 2
CAT_CHANNELS: list[tuple[int, int]] = [
    (hi, lo) for hi in range(2, 7) for lo in range(0, hi - 1)
]
assert len(CAT_CHANNELS) == 15

# Unordered residue pair index map (0..35)
PAIR_IDX = np.zeros((8, 8), dtype=np.uint8)
_pi = 0
for _a in range(8):
    for _b in range(_a, 8):
        PAIR_IDX[_a, _b] = _pi
        PAIR_IDX[_b, _a] = _pi
        _pi += 1

CHEM_SEED_V3 = 20260300


def encode_sub(level: int, tag: int = 0) -> int:
    """Encode substrate S(L, tag) into uint8 matter ID in 1..49."""
    if level <= 0:
        return SUB_ASH
    return 2 + (level - 1) * 8 + (tag & 7)


def build_chemistry_v3(seed: int = CHEM_SEED_V3) -> dict:
    """Deterministically generate v2.1-compatible 8-bit K_core tables + 12-bit CHEM12[4096] tables."""
    rng = np.random.default_rng(seed)
    perm8 = rng.permutation(256).astype(np.uint8)
    k_mono = np.array([perm8[(r << 5) | (r << 2) | 0] for r in range(8)], dtype=np.uint8)

    # 1. Prebiotic ignition guarantees (identical to v2.1):
    #    R0, R2 at d==1 to LOCK_LIG; R1 at d==1 to LOCK_CAT[6,3]; R3 at d==1 to LOCK_CAT[6,2]
    lock_lig = int(k_mono[0]) ^ 1
    target_k2 = lock_lig ^ 2
    idx_k2 = (2 << 5) | (2 << 2) | 0
    if int(perm8[idx_k2]) != target_k2:
        pos_t = int(np.where(perm8 == target_k2)[0][0])
        perm8[idx_k2], perm8[pos_t] = perm8[pos_t], perm8[idx_k2]
    k_mono = np.array([perm8[(r << 5) | (r << 2) | 0] for r in range(8)], dtype=np.uint8)

    lock_cat_63 = -1
    for bit in range(8):
        cand = int(k_mono[1]) ^ (1 << bit)
        if int(POPCOUNT8[cand ^ lock_lig]) >= 3:
            lock_cat_63 = cand
            break
    if lock_cat_63 < 0:
        for r in (1, 3, 4, 5, 6, 7):
            for bit in range(8):
                cand = int(k_mono[r]) ^ (1 << bit)
                if int(POPCOUNT8[cand ^ lock_lig]) >= 3:
                    lock_cat_63 = cand
                    break
            if lock_cat_63 >= 0:
                break
    assert lock_cat_63 >= 0

    lock_cat_62 = -1
    for bit in range(8):
        cand = int(k_mono[3]) ^ (1 << bit)
        if int(POPCOUNT8[cand ^ lock_lig]) >= 3 and int(POPCOUNT8[cand ^ lock_cat_63]) >= 3:
            lock_cat_62 = cand
            break
    if lock_cat_62 < 0:
        for cand in range(256):
            if int(POPCOUNT8[cand ^ lock_lig]) >= 3 and int(POPCOUNT8[cand ^ lock_cat_63]) >= 3:
                target_k3 = cand ^ 1
                idx_k3 = (3 << 5) | (3 << 2) | 0
                pos_t3 = int(np.where(perm8 == target_k3)[0][0])
                if pos_t3 not in ((0 << 5) | (0 << 2), (1 << 5) | (1 << 2), (2 << 5) | (2 << 2)):
                    perm8[idx_k3], perm8[pos_t3] = perm8[pos_t3], perm8[idx_k3]
                    lock_cat_62 = cand
                    break
    assert lock_cat_62 >= 0

    chosen = [lock_lig, lock_cat_63, lock_cat_62]
    for _ in range(300):
        order = rng.permutation(256)
        cur = list(chosen)
        for c in order:
            ci = int(c)
            if all(int(POPCOUNT8[ci ^ x]) >= 3 for x in cur):
                cur.append(ci)
                if len(cur) == 17:
                    break
        if len(cur) == 17:
            chosen = cur
            break
    assert len(chosen) == 17

    lock_poly = chosen[3]
    lock_cat = np.full((7, 7), -1, dtype=np.int16)
    lock_cat[6, 3] = lock_cat_63
    lock_cat[6, 2] = lock_cat_62
    rem_idx = 4
    for hi, lo in CAT_CHANNELS:
        if (hi, lo) in ((6, 3), (6, 2)):
            continue
        lock_cat[hi, lo] = chosen[rem_idx]
        rem_idx += 1

    # 8-bit fallback predation locks (used when enable_k12 == 0)
    lock_lyse8: list[int] = []
    for _ in range(100):
        order = rng.permutation(256)
        cur = []
        for c in order:
            ci = int(c)
            if int(POPCOUNT8[ci ^ lock_poly]) < 2 or int(POPCOUNT8[ci ^ lock_lig]) < 2:
                continue
            if all(int(POPCOUNT8[ci ^ x]) >= 3 for x in cur):
                cur.append(ci)
                if len(cur) == 8:
                    break
        if len(cur) == 8:
            lock_lyse8 = cur
            break
    assert len(lock_lyse8) == 8

    lock_bond8 = np.zeros((8, 8), dtype=np.uint8)
    bpool = [int(c) for c in rng.permutation(256) if int(POPCOUNT8[int(c) ^ lock_poly]) >= 2 and int(POPCOUNT8[int(c) ^ lock_lig]) >= 2]
    bi = 0
    for r1 in range(8):
        for r2 in range(r1, 8):
            lock_bond8[r1, r2] = bpool[bi]
            lock_bond8[r2, r1] = bpool[bi]
            bi += 1

    # 2. 12-bit K_fine bonuses for POLY and LIG
    lock_fine_poly = int(rng.integers(4, 16))  # favors folded L/U tertiary pocket
    lock_fine_lig = int(rng.integers(4, 16))

    # 3. CHEM12[4096] Biogenic chemistry tables (~25% = 1,024 keys, disjoint from d==0 POLY/LIG)
    bio12_lhi = np.zeros(4096, dtype=np.uint8)
    bio12_tin = np.zeros(4096, dtype=np.uint8)
    bio12_llo = np.zeros(4096, dtype=np.uint8)
    bio12_tout = np.zeros(4096, dtype=np.uint8)

    elig12 = [k for k in range(4096) if (k >> 4) != lock_poly and (k >> 4) != lock_lig]
    perm12 = rng.permutation(elig12)

    # 128 primary biogenic generators: tag_in=0 -> tag_out in 1..7, L_hi in {5,6}, L_lo in {2,3,4} (hi - lo >= 2)
    gen_ch = [(6, 4), (6, 3), (6, 2), (5, 3), (5, 2)]
    for i in range(128):
        k = int(perm12[i])
        hi, lo = gen_ch[i % len(gen_ch)]
        bio12_lhi[k] = hi
        bio12_tin[k] = 0
        bio12_llo[k] = lo
        bio12_tout[k] = 1 + (i % 7)

    # 896 secondary/tertiary biogenic consumers: tag_in in 1..7 -> tag_out in 0..7 (0 if L_lo==0)
    for i in range(896):
        k = int(perm12[128 + i])
        hi, lo = CAT_CHANNELS[i % len(CAT_CHANNELS)]
        tin = 1 + (i % 7)
        tout = 0 if lo == 0 else ((tin + 1 + (i // 7) % 6) % 8)
        bio12_lhi[k] = hi
        bio12_tin[k] = tin
        bio12_llo[k] = lo
        bio12_tout[k] = tout

    # 8-bit biogenic fallback (64 keys out of 256, used when enable_bio_tags=1 and enable_k12=0)
    bio8_lhi = np.zeros(256, dtype=np.uint8)
    bio8_tin = np.zeros(256, dtype=np.uint8)
    bio8_llo = np.zeros(256, dtype=np.uint8)
    bio8_tout = np.zeros(256, dtype=np.uint8)
    elig8 = [k for k in range(256) if k != lock_poly and k != lock_lig]
    p8_bio = rng.permutation(elig8)
    for i in range(14):
        k = int(p8_bio[i])
        hi, lo = gen_ch[i % len(gen_ch)]
        bio8_lhi[k] = hi; bio8_tin[k] = 0; bio8_llo[k] = lo; bio8_tout[k] = 1 + (i % 7)
    for i in range(50):
        k = int(p8_bio[14 + i])
        hi, lo = CAT_CHANNELS[i % len(CAT_CHANNELS)]
        tin = 1 + (i % 7)
        tout = 0 if lo == 0 else ((tin + 1 + (i // 7) % 6) % 8)
        bio8_lhi[k] = hi; bio8_tin[k] = tin; bio8_llo[k] = lo; bio8_tout[k] = tout

    # 4. High-dimensional 12-bit Predation tables (~3.1% LYSE12, ~3.5% BOND12, disjoint from d==0 POLY/LIG)
    lyse12_target = np.full(4096, -1, dtype=np.int8)
    bond12_target = np.full(4096, -1, dtype=np.int8)
    pred_pool = rng.permutation(elig12)
    for i in range(128):
        lyse12_target[int(pred_pool[i])] = i % 8
    for i in range(144):
        bond12_target[int(pred_pool[128 + i])] = i % 36

    return {
        "PERM8": perm8,
        "LOCK_LIG": np.uint8(lock_lig),
        "LOCK_POLY": np.uint8(lock_poly),
        "LOCK_CAT": lock_cat,
        "LOCK_LYSE8": np.array(lock_lyse8, dtype=np.uint8),
        "LOCK_BOND8": lock_bond8,
        "LOCK_FINE_POLY": np.uint8(lock_fine_poly),
        "LOCK_FINE_LIG": np.uint8(lock_fine_lig),
        "BIO12_LHI": bio12_lhi,
        "BIO12_TIN": bio12_tin,
        "BIO12_LLO": bio12_llo,
        "BIO12_TOUT": bio12_tout,
        "BIO8_LHI": bio8_lhi,
        "BIO8_TIN": bio8_tin,
        "BIO8_LLO": bio8_llo,
        "BIO8_TOUT": bio8_tout,
        "LYSE12_TARGET": lyse12_target,
        "BOND12_TARGET": bond12_target,
    }


DEFAULT_CHEM_V3 = build_chemistry_v3(CHEM_SEED_V3)


@dataclass(frozen=True)
class PhysicsParamsV3:
    """Physical parameters for TCLG v3.0 with 3 independent pillar ablation flags."""

    temperature: float = 0.0003
    photo_inflow: float = 0.20
    p_diss: float = 0.03
    p_diff: float = 0.5
    p_poly_move_scale: float = 8.0
    hydro_barrier: float = 0.15
    affinity_bias: float = 0.6
    p_unzip: float = 0.01
    p_lig_gen_mult: float = 0.15
    p_copy_err: float = 0.01
    day_period: int = 0
    light_width_frac: float = 0.35
    n_light_bands: int = 2
    light_drift_period: int = 0
    disable_predation: bool = False
    # 3 Toggleable Pillars (v3.0) + v3.1 Kinetic Balance
    enable_bio_tags: int = 1
    enable_k12: int = 1
    enable_stokes_mem: int = 1
    stokes_alpha: float = 2.0
    p_photolyse_eff: float = 0.001
    p_bio_gen: float = 0.20


@dataclass
class LatticeStateV3:
    """Batch of B independent (H, W) toroidal lattices (strict uint8 x 4 + optional passive iso_tag)."""

    matter: np.ndarray   # (B, H, W) uint8 in 0..57
    bonds: np.ndarray    # (B, H, W) uint8 in 0..15
    energy: np.ndarray   # (B, H, W) uint8 in 0..10 (0 for matter < 50)
    meta: np.ndarray     # (B, H, W) uint8 in 0..127
    e_field: np.ndarray  # (H, W) or (B, H, W) float32 in [0, 1]
    step: int = 0
    iso_tag: np.ndarray | None = None


def make_photic_bands_v3(
    height: int, width: int, light_width_frac: float = 0.35, n_light_bands: int = 2,
) -> np.ndarray:
    n_bands = max(1, int(n_light_bands))
    period_x = max(2, width // n_bands)
    band_w = max(2, min(period_x, int(round(width * light_width_frac / n_bands))))
    field = np.zeros((height, width), dtype=np.float32)
    xs = np.arange(width)
    field[:, (xs % period_x) < band_w] = 1.0
    return field


def init_lattice_v3(
    batch: int,
    height: int,
    width: int,
    seed: int = 42,
    substrate_density: float = 0.35,
    monomer_density: float = 0.20,
    init_sub_level: int = 0,
    e_field: np.ndarray | None = None,
) -> LatticeStateV3:
    """Initialize B random v3.0 lattices with ZERO bonds and ZERO biogenic tags."""
    if height < 4 or width < 4 or (height % 2) != 0 or (width % 2) != 0:
        raise ValueError("height and width must be even integers >= 4")
    rng = np.random.default_rng(seed)
    u = rng.random((batch, height, width), dtype=np.float32)
    matter = np.zeros((batch, height, width), dtype=np.uint8)
    matter[u < substrate_density] = np.uint8(encode_sub(init_sub_level, 0))
    mm = (u >= substrate_density) & (u < substrate_density + monomer_density)
    matter[mm] = rng.integers(MON_MIN, MON_MAX + 1, size=int(mm.sum()), dtype=np.uint8)
    ef = make_photic_bands_v3(height, width) if e_field is None else np.asarray(e_field, dtype=np.float32)
    return LatticeStateV3(
        matter=matter,
        bonds=np.zeros((batch, height, width), dtype=np.uint8),
        energy=np.zeros((batch, height, width), dtype=np.uint8),
        meta=np.zeros((batch, height, width), dtype=np.uint8),
        e_field=ef,
        step=0,
    )


def compute_lyapunov_v3(state: LatticeStateV3) -> np.ndarray:
    """Strict Lyapunov potential Phi = sum(E) + 2*N_bonds + 4*N_mon + sum(L(S))."""
    e_sum = np.sum(state.energy, axis=(1, 2), dtype=np.int64)
    n_bonds = np.sum(POPCOUNT4[state.bonds], axis=(1, 2), dtype=np.int64) // 2
    n_mon = np.sum(state.matter >= MON_MIN, axis=(1, 2), dtype=np.int64)
    sub_pot = np.sum(SUB_LEVEL[state.matter], axis=(1, 2), dtype=np.int64)
    return e_sum + 2 * n_bonds + 4 * n_mon + sub_pot


def compute_k12_scalar(
    r_c: int, r_n: int, b_c: int, b_n: int, d_cn: int,
    has_mc: bool, has_mn: bool, r_mc: int, r_mn: int,
    perm8: np.ndarray | None = None,
) -> int:
    """Scalar D4-invariant 12-bit fold key K12 = (K_core << 4) | K_fine."""
    p8 = DEFAULT_CHEM_V3["PERM8"] if perm8 is None else perm8
    other = b_c & (~(1 << d_cn)) & 0x0F
    pc = int(POPCOUNT4[other])
    if pc == 0:
        geo = 0
    elif pc >= 2:
        geo = 3
    else:
        opp = 1 << ((d_cn + 2) & 3)
        geo = 1 if other == opp else 2
    k_core = int(p8[((r_c & 7) << 5) | ((r_n & 7) << 2) | geo])

    if not has_mc and not has_mn:
        dc = min(int(POPCOUNT4[b_c]), 2) - 1
        dn = min(int(POPCOUNT4[b_n]), 2) - 1
        k_fine = (max(0, dc) << 1) | max(0, dn)
    elif has_mc and not has_mn:
        k_fine = 4 + (((r_mc & 7) * 3 + 1) & 3)
    elif not has_mc and has_mn:
        k_fine = 8 + (((r_mn & 7) * 3 + 2) & 3)
    else:
        k_fine = 12 + ((((r_mc & 7) * 5) ^ ((r_mn & 7) * 3)) & 3)
    return (k_core << 4) | k_fine


# ---------------------------------------------------------------------------
# Stateless counter-based PRNG & Margolus packing (exact match with GPU)
# ---------------------------------------------------------------------------
def _hash32(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32, copy=False)
    x = x ^ (x >> np.uint32(16))
    x = (x * np.uint32(0x7FEB352D)) & np.uint32(0xFFFFFFFF)
    x = x ^ (x >> np.uint32(15))
    x = (x * np.uint32(0x846CA68B)) & np.uint32(0xFFFFFFFF)
    x = x ^ (x >> np.uint32(16))
    return x


class _BlockPRNG:
    def __init__(self, seed: int, batch: int, bh: int, bw: int, step: int) -> None:
        b_idx = np.arange(batch, dtype=np.uint32)[:, None, None]
        y_idx = np.arange(bh, dtype=np.uint32)[None, :, None]
        x_idx = np.arange(bw, dtype=np.uint32)[None, None, :]
        s = np.uint32(seed & 0xFFFFFFFF)
        s = _hash32(s ^ (b_idx * np.uint32(0x9E3779B1)))
        s = _hash32(s ^ np.uint32(((step & 0xFFFFFFFF) * 0x85EBCA77) & 0xFFFFFFFF))
        s = _hash32(s ^ (y_idx * np.uint32(0xC2B2AE3D)))
        s = _hash32(s ^ (x_idx * np.uint32(0x27D4EB2F)))
        self.state = s

    def next_u32(self) -> np.ndarray:
        self.state = (self.state + np.uint32(0x9E3779B9)) & np.uint32(0xFFFFFFFF)
        return _hash32(self.state)

    def next_f32(self) -> np.ndarray:
        u = self.next_u32() & np.uint32(0xFFFFFF)
        return u.astype(np.float32) * np.float32(1.0 / 16777216.0)


def _pack_blocks(arr: np.ndarray, oy: int, ox: int) -> np.ndarray:
    rolled = np.roll(arr, shift=(-oy, -ox), axis=(1, 2))
    b, h, w = rolled.shape
    v = rolled.reshape(b, h // 2, 2, w // 2, 2)
    out = np.empty((4, b, h // 2, w // 2), dtype=arr.dtype)
    out[0] = v[:, :, 0, :, 0]; out[1] = v[:, :, 0, :, 1]
    out[2] = v[:, :, 1, :, 1]; out[3] = v[:, :, 1, :, 0]
    return out


def _unpack_blocks(blocks: np.ndarray, oy: int, ox: int) -> np.ndarray:
    _, b, bh, bw = blocks.shape
    v = np.empty((b, bh, 2, bw, 2), dtype=blocks.dtype)
    v[:, :, 0, :, 0] = blocks[0]; v[:, :, 0, :, 1] = blocks[1]
    v[:, :, 1, :, 1] = blocks[2]; v[:, :, 1, :, 0] = blocks[3]
    return np.roll(v.reshape(b, bh * 2, bw * 2), shift=(oy, ox), axis=(1, 2))


def _pack_field_blocks(field: np.ndarray, oy: int, ox: int) -> np.ndarray:
    rolled = np.roll(field, shift=(-oy, -ox), axis=(0, 1))
    h, w = rolled.shape
    v = rolled.reshape(h // 2, 2, w // 2, 2)
    out = np.empty((4, 1, h // 2, w // 2), dtype=np.float32)
    out[0, 0] = v[:, 0, :, 0]; out[1, 0] = v[:, 0, :, 1]
    out[2, 0] = v[:, 1, :, 1]; out[3, 0] = v[:, 1, :, 0]
    return out


def _gather(arr: np.ndarray, slot: np.ndarray) -> np.ndarray:
    return np.take_along_axis(arr, slot[None, ...], axis=0)[0]


def _scatter(arr: np.ndarray, slot: np.ndarray, val: np.ndarray) -> None:
    np.put_along_axis(arr, slot[None, ...], val[None, ...], axis=0)


def _cat_prob(d: np.ndarray, is_bonded: np.ndarray, allow_d2: bool = False) -> np.ndarray:
    if allow_d2:
        p_b = np.where(d == 0, np.float32(1.0), np.where(d == 1, np.float32(0.25), np.where(d == 2, np.float32(0.04), np.float32(0.0))))
    else:
        p_b = np.where(d == 0, np.float32(1.0), np.where(d == 1, np.float32(0.25), np.float32(0.0)))
    p_u = np.where(d <= 1, np.float32(0.05), np.float32(0.0))
    return np.where(is_bonded, p_b, p_u)


def step_lattice_v3(
    state: LatticeStateV3,
    params: PhysicsParamsV3,
    seed: int = 0,
    stats: dict[str, int] | None = None,
    chem: dict | None = None,
) -> LatticeStateV3:
    """Advance TCLG v3.0 lattice state by 1 Margolus 2x2 step (in-place)."""
    ch = DEFAULT_CHEM_V3 if chem is None else chem
    perm8_t = ch["PERM8"]
    lock_lig_t = ch["LOCK_LIG"]
    lock_poly_t = ch["LOCK_POLY"]
    lock_cat_t = ch["LOCK_CAT"]
    lock_lyse8_t = ch["LOCK_LYSE8"]
    lock_bond8_t = ch["LOCK_BOND8"]
    lock_fine_poly_t = ch["LOCK_FINE_POLY"]
    lock_fine_lig_t = ch["LOCK_FINE_LIG"]
    bio12_lhi_t = ch["BIO12_LHI"]; bio12_tin_t = ch["BIO12_TIN"]
    bio12_llo_t = ch["BIO12_LLO"]; bio12_tout_t = ch["BIO12_TOUT"]
    bio8_lhi_t = ch["BIO8_LHI"]; bio8_tin_t = ch["BIO8_TIN"]
    bio8_llo_t = ch["BIO8_LLO"]; bio8_tout_t = ch["BIO8_TOUT"]
    lyse12_t = ch["LYSE12_TARGET"]
    bond12_t = ch["BOND12_TARGET"]

    use_bio = bool(params.enable_bio_tags)
    use_k12 = bool(params.enable_k12)
    use_stokes = bool(params.enable_stokes_mem)
    stokes_a = np.float32(params.stokes_alpha)

    t = state.step
    oy, ox = MARGOLUS_OFFSETS[t & 3]
    b_size, h, w = state.matter.shape
    bh, bw = h // 2, w // 2

    m = _pack_blocks(state.matter, oy, ox)
    bo = _pack_blocks(state.bonds, oy, ox)
    en = _pack_blocks(state.energy, oy, ox)
    me = _pack_blocks(state.meta, oy, ox)
    has_iso = state.iso_tag is not None
    iso = _pack_blocks(state.iso_tag, oy, ox) if has_iso else None

    ef_src = state.e_field
    if params.light_drift_period > 0:
        drift = (t // params.light_drift_period) % w
        if drift != 0:
            ef_src = np.roll(ef_src, shift=drift, axis=-1)
    if ef_src.ndim == 2:
        ef = np.broadcast_to(_pack_field_blocks(ef_src, oy, ox), (4, b_size, bh, bw))
    else:
        ef = _pack_blocks(ef_src, oy, ox)

    rng = _BlockPRNG(seed=seed, batch=b_size, bh=bh, bw=bw, step=t)
    rot = (rng.next_u32() & np.uint32(3)).astype(np.int64)

    temp = np.float32(params.temperature)
    p_sub_dec = np.float32(min(1.0, 0.5 * params.temperature))
    p_copy_err_base = np.float32(params.p_copy_err)
    is_day = (params.day_period == 0) or ((t % params.day_period) < (params.day_period // 2))
    photo_eff = np.float32(params.photo_inflow if is_day else 0.0)
    p_photolyse = np.float32(params.p_photolyse_eff)
    p_bio_gen = np.float32(params.p_bio_gen)
    p_diss = np.float32(params.p_diss)
    hydro_bar = np.float32(params.hydro_barrier)

    # ------------------------------------------------------------------
    # Sub-phase 1: Abiotic Photochemistry (tag=0 ONLY), Dissipation & Tag-Preserving Relaxation
    # ------------------------------------------------------------------
    for k in range(4):
        s = (rot + k) & 3
        ms = _gather(m, s); es = _gather(en, s); efs = _gather(ef, s)
        u_photo = rng.next_f32()
        u_diss = rng.next_f32()
        u_sdec = rng.next_f32()

        if photo_eff > 0.0:
            # Strictly tag=0: S0(1)->S(1,0)(2), S(L,0)(2+(L-1)*8)->S(L+1,0)(+8) for L in 1..5
            is_abio_pumpable = (ms == SUB_ASH) | ((ms >= 2) & (ms <= SUB_MAX) & (SUB_TAG[ms] == 0) & (SUB_LEVEL[ms] < 6))
            can_pump = is_abio_pumpable & (u_photo < np.minimum(np.float32(1.0), photo_eff * efs))
            next_abio = np.where(ms == SUB_ASH, np.uint8(2), ms + np.uint8(8))
            ms = np.where(can_pump, next_abio, ms)
            # v3.1 UV Photolysis of biogenic tag in lit cells: S(L, tag!=0) -> S(L, 0) (Delta Phi == 0)
            if p_photolyse > 0.0:
                is_bio_lit = (ms >= 2) & (ms <= SUB_MAX) & (SUB_TAG[ms] != 0) & (efs > 0.0)
                do_pl = is_bio_lit & (u_photo < p_photolyse)
                ms = np.where(do_pl, (ms - SUB_TAG[ms]).astype(np.uint8), ms)
                if stats is not None:
                    stats["flux_photolyse"] = stats.get("flux_photolyse", 0) + int(np.sum(do_pl))

        lose_e = (es > 0) & (u_diss < p_diss)
        es = np.where(lose_e, es - np.uint8(1), es)

        if p_sub_dec > 0.0:
            # Tag-preserving relaxation: S(L, tag) -> S(L-1, tag) for L>=2; S(1, tag) -> S0(1)
            rel_s = (ms >= 2) & (ms <= SUB_MAX) & (u_sdec < p_sub_dec)
            dec_m = np.where(SUB_LEVEL[ms] <= 1, np.uint8(SUB_ASH), ms - np.uint8(8))
            ms = np.where(rel_s, dec_m, ms)
            if stats is not None:
                stats["flux_sub_decay"] = stats.get("flux_sub_decay", 0) + int(np.sum(rel_s))

        _scatter(m, s, ms); _scatter(en, s, es)

    # ------------------------------------------------------------------
    # Sub-phase 2: Hierarchical 12-bit D4 Folding & Lock-and-Key Catalysis
    # ------------------------------------------------------------------
    for k in range(4):
        s = (rot + k) & 3
        cw = (s + 1) & 3
        ccw = (s + 3) & 3
        diag = (s + 2) & 3

        cw_dir = ((s + 1) & 3).astype(np.uint8)
        ccw_dir = ((s + 2) & 3).astype(np.uint8)
        cw_self_bit = (np.uint8(1) << cw_dir).astype(np.uint8)
        cw_nbr_bit = (np.uint8(1) << ((s + 3) & 3)).astype(np.uint8)
        ccw_self_bit = (np.uint8(1) << ccw_dir).astype(np.uint8)
        ccw_nbr_bit = (np.uint8(1) << (s & 3)).astype(np.uint8)
        cw_diag_bit_cw = ccw_self_bit; cw_diag_bit_diag = ccw_nbr_bit
        ccw_diag_bit_ccw = cw_self_bit; ccw_diag_bit_diag = cw_nbr_bit

        ms = _gather(m, s); bs = _gather(bo, s); es = _gather(en, s); mes = _gather(me, s)
        mcw = _gather(m, cw); bcw = _gather(bo, cw); ecw = _gather(en, cw); mecw = _gather(me, cw)
        mccw = _gather(m, ccw); bccw = _gather(bo, ccw); eccw = _gather(en, ccw); meccw = _gather(me, ccw)
        mdiag = _gather(m, diag); bdiag = _gather(bo, diag); ediag = _gather(en, diag); mediag = _gather(me, diag)
        if has_iso:
            isos = _gather(iso, s); isocw = _gather(iso, cw); isoccw = _gather(iso, ccw); isodiag = _gather(iso, diag)

        # Fixed-schedule PRNG draws (exact match with GPU)
        r_partner = rng.next_u32()
        u_cat = rng.next_f32()
        u_poly = rng.next_f32()
        u_err = rng.next_f32()
        r_err_type = rng.next_u32()
        u_lig = rng.next_f32()
        u_prot = rng.next_f32()
        u_lyse = rng.next_f32()

        is_mon_s = ms >= MON_MIN
        bonded_cw = (bs & cw_self_bit) != 0
        bonded_ccw = (bs & ccw_self_bit) != 0
        has_int_bond = bonded_cw | bonded_ccw
        is_unbonded_s = bs == 0

        can_act = is_mon_s & (has_int_bond | is_unbonded_s)
        is_bonded_cat = is_mon_s & has_int_bond

        # Compute 8-bit K_core
        use_cw_p = bonded_cw & ((~bonded_ccw) | ((r_partner & np.uint32(1)) == 0))
        d_cp = np.where(use_cw_p, cw_dir, ccw_dir)
        r_c = np.where(is_mon_s, ms - np.uint8(MON_MIN), np.uint8(0))
        r_cw_v = np.where(mcw >= MON_MIN, mcw - np.uint8(MON_MIN), np.uint8(0))
        r_ccw_v = np.where(mccw >= MON_MIN, mccw - np.uint8(MON_MIN), np.uint8(0))
        r_dg_v = np.where(mdiag >= MON_MIN, mdiag - np.uint8(MON_MIN), np.uint8(0))
        r_p = np.where(is_bonded_cat, np.where(use_cw_p, r_cw_v, r_ccw_v), r_c)

        other_b = bs & (~(np.uint8(1) << d_cp)) & np.uint8(0x0F)
        pc_other = POPCOUNT4[other_b]
        opp_bit = (np.uint8(1) << ((d_cp + np.uint8(2)) & np.uint8(3))).astype(np.uint8)
        geo_b = np.where(pc_other == 0, np.uint8(0), np.where(pc_other >= 2, np.uint8(3), np.where(other_b == opp_bit, np.uint8(1), np.uint8(2))))
        geo = np.where(is_bonded_cat, geo_b, np.uint8(0))
        key_core = perm8_t[(r_c.astype(np.int32) << 5) | (r_p.astype(np.int32) << 2) | geo.astype(np.int32)]

        # Compute 4-bit D4-invariant K_fine -> 12-bit key_k12
        # If N==cw: M_C=ccw, M_N=diag; if N==ccw: M_C=cw, M_N=diag
        has_mc = np.where(use_cw_p, bonded_ccw, bonded_cw)
        has_mn = np.where(use_cw_p, (bcw & cw_diag_bit_cw) != 0, (bccw & ccw_diag_bit_ccw) != 0)
        r_mc = np.where(use_cw_p, r_ccw_v, r_cw_v)
        r_mn = r_dg_v
        bn_val = np.where(use_cw_p, bcw, bccw)
        dc_cl = np.maximum(np.uint8(0), np.minimum(POPCOUNT4[bs], np.uint8(2)) - np.uint8(1))
        dn_cl = np.maximum(np.uint8(0), np.minimum(POPCOUNT4[bn_val], np.uint8(2)) - np.uint8(1))
        kf_0 = ((dc_cl << np.uint8(1)) | dn_cl).astype(np.uint8)
        kf_1 = (np.uint8(4) + ((r_mc * np.uint8(3) + np.uint8(1)) & np.uint8(3))).astype(np.uint8)
        kf_2 = (np.uint8(8) + ((r_mn * np.uint8(3) + np.uint8(2)) & np.uint8(3))).astype(np.uint8)
        kf_3 = (np.uint8(12) + (((r_mc * np.uint8(5)) ^ (r_mn * np.uint8(3))) & np.uint8(3))).astype(np.uint8)
        key_fine = np.where(
            is_bonded_cat,
            np.where(has_mc, np.where(has_mn, kf_3, kf_1), np.where(has_mn, kf_2, kf_0)),
            np.uint8(0),
        )
        key_k12 = (key_core.astype(np.int32) << 4) | key_fine.astype(np.int32)

        acted = np.zeros_like(is_mon_s)

        # ---- Reaction 1: Catabolism (Biogenic K12/K8 + Abiotic K_core on tag=0) ----
        # Candidate substrates with L >= 2 in (cw, ccw, diag)
        l_cw = SUB_LEVEL[mcw]; t_cw = SUB_TAG[mcw]
        l_ccw = SUB_LEVEL[mccw]; t_ccw = SUB_TAG[mccw]
        l_dg = SUB_LEVEL[mdiag]; t_dg = SUB_TAG[mdiag]

        # Biogenic match check (only if enable_bio_tags == 1 and bonded)
        bio_ready = np.zeros_like(is_mon_s)
        bio_pick_cw = np.zeros_like(is_mon_s)
        bio_pick_ccw = np.zeros_like(is_mon_s)
        bio_pick_dg = np.zeros_like(is_mon_s)
        bio_hi = np.zeros_like(ms); bio_lo = np.zeros_like(ms)
        bio_tin = np.zeros_like(ms); bio_tout = np.zeros_like(ms)

        if use_bio:
            if use_k12:
                b_lhi = bio12_lhi_t[key_k12]; b_tin = bio12_tin_t[key_k12]
                b_llo = bio12_llo_t[key_k12]; b_tout = bio12_tout_t[key_k12]
            else:
                b_lhi = bio8_lhi_t[key_core]; b_tin = bio8_tin_t[key_core]
                b_llo = bio8_llo_t[key_core]; b_tout = bio8_tout_t[key_core]
            has_bio_enz = is_bonded_cat & (b_lhi >= 2)
            bm_cw = has_bio_enz & (l_cw == b_lhi) & (t_cw == b_tin)
            bm_ccw = has_bio_enz & (~bm_cw) & (l_ccw == b_lhi) & (t_ccw == b_tin)
            bm_dg = has_bio_enz & (~bm_cw) & (~bm_ccw) & (l_dg == b_lhi) & (t_dg == b_tin)
            bio_pick_cw = bm_cw; bio_pick_ccw = bm_ccw; bio_pick_dg = bm_dg
            is_bio_gen_enz = (b_tin == 0) & (b_tout != 0)
            bio_rate_ok = (~is_bio_gen_enz) | (u_cat < p_bio_gen)
            bio_ready = (bm_cw | bm_ccw | bm_dg) & (es < E_MAX) & bio_rate_ok
            bio_hi = b_lhi; bio_lo = b_llo; bio_tin = b_tin; bio_tout = b_tout

        # Abiotic catabolism (tag == 0, highest L >= 2)
        hi_cw = np.where((l_cw >= 2) & (t_cw == 0), l_cw, np.uint8(0))
        hi_ccw = np.where((l_ccw >= 2) & (t_ccw == 0), l_ccw, np.uint8(0))
        hi_dg = np.where((l_dg >= 2) & (t_dg == 0), l_dg, np.uint8(0))
        ab_pick_cw = (hi_cw >= 2) & (hi_cw >= hi_ccw) & (hi_cw >= hi_dg)
        ab_pick_ccw = (~ab_pick_cw) & (hi_ccw >= 2) & (hi_ccw >= hi_dg)
        ab_pick_dg = (~ab_pick_cw) & (~ab_pick_ccw) & (hi_dg >= 2)
        has_ab_hi = ab_pick_cw | ab_pick_ccw | ab_pick_dg
        ab_hi = np.where(ab_pick_cw, hi_cw, np.where(ab_pick_ccw, hi_ccw, hi_dg))

        best_d_cat = np.full_like(ms, 8)
        best_lo_cat = np.zeros_like(ms)
        for hi_v, lo_v in CAT_CHANNELS:
            m_hi = ab_hi == hi_v
            if np.any(m_hi):
                d_ch = POPCOUNT8[key_core ^ np.uint8(lock_cat_t[hi_v, lo_v])]
                better = m_hi & (d_ch < best_d_cat)
                best_d_cat = np.where(better, d_ch, best_d_cat)
                best_lo_cat = np.where(better, np.uint8(lo_v), best_lo_cat)
        p_ab_cat = _cat_prob(best_d_cat, is_bonded_cat, allow_d2=False)
        ab_ready = can_act & has_ab_hi & (es < E_MAX) & (u_cat < p_ab_cat)

        def _apply_cat(mask_gate: np.ndarray):
            nonlocal es, mcw, mccw, mdiag, acted
            # Priority to biogenic enzyme match (exact 1.0), else abiotic K_core match
            f_bio = mask_gate & (~acted) & bio_ready
            if np.any(f_bio):
                de = np.where(f_bio, bio_hi - bio_lo - np.uint8(1), np.uint8(0))
                es = np.where(f_bio, np.minimum(E_MAX, es.astype(np.int16) + de).astype(np.uint8), es)
                out_m = np.where(bio_lo == 0, np.uint8(SUB_ASH), (np.uint8(2) + (bio_lo - np.uint8(1)) * np.uint8(8) + bio_tout).astype(np.uint8))
                mcw = np.where(f_bio & bio_pick_cw, out_m, mcw)
                mccw = np.where(f_bio & bio_pick_ccw, out_m, mccw)
                mdiag = np.where(f_bio & bio_pick_dg, out_m, mdiag)
                acted = acted | f_bio
                if stats is not None:
                    is_gen = f_bio & (bio_tin == 0) & (bio_tout != 0)
                    is_cons = f_bio & (bio_tin != 0)
                    stats["flux_cat_bio_gen"] = stats.get("flux_cat_bio_gen", 0) + int(np.sum(is_gen))
                    stats["flux_cat_bio_cons"] = stats.get("flux_cat_bio_cons", 0) + int(np.sum(is_cons))
            f_ab = mask_gate & (~acted) & ab_ready
            if np.any(f_ab):
                de = np.where(f_ab, ab_hi - best_lo_cat - np.uint8(1), np.uint8(0))
                es = np.where(f_ab, np.minimum(E_MAX, es.astype(np.int16) + de).astype(np.uint8), es)
                out_m = np.where(best_lo_cat == 0, np.uint8(SUB_ASH), (np.uint8(2) + (best_lo_cat - np.uint8(1)) * np.uint8(8)).astype(np.uint8))
                mcw = np.where(f_ab & ab_pick_cw, out_m, mcw)
                mccw = np.where(f_ab & ab_pick_ccw, out_m, mccw)
                mdiag = np.where(f_ab & ab_pick_dg, out_m, mdiag)
                acted = acted | f_ab
                if stats is not None:
                    stats["flux_cat_abio"] = stats.get("flux_cat_abio", 0) + int(np.sum(f_ab))

        # Anti-shadowing: es < 4 prioritizes CAT before POLY/LIG
        _apply_cat(es < np.uint8(4))

        # ---- Reaction 2: Template Synthesis (LOCK_POLY on K_core, K_fine bonus when enable_k12=1) ----
        d_poly = POPCOUNT8[key_core ^ lock_poly_t]
        fine_poly_hit = (key_fine == lock_fine_poly_t) if use_k12 else np.zeros_like(is_mon_s)
        p_poly_d1 = np.where(fine_poly_hit, np.float32(0.50), np.float32(0.25))
        p_poly = np.where(d_poly == 0, np.float32(1.0), np.where(d_poly == 1, p_poly_d1, np.where(d_poly == 2, np.float32(0.04), np.float32(0.0))))

        s_mat = is_mon_s & ((mes & META_NASCENT_BIT) == 0)
        cw_mat = (mcw >= MON_MIN) & ((mecw & META_NASCENT_BIT) == 0)
        ccw_mat = (mccw >= MON_MIN) & ((meccw & META_NASCENT_BIT) == 0)
        dg_mat = (mdiag >= MON_MIN) & ((mediag & META_NASCENT_BIT) == 0)
        cw_bmat = cw_mat & (bcw != 0); ccw_bmat = ccw_mat & (bccw != 0); dg_bmat = dg_mat & (bdiag != 0)

        is_sub_cw = (mcw >= SUB_MIN) & (mcw <= SUB_MAX)
        is_sub_ccw = (mccw >= SUB_MIN) & (mccw <= SUB_MAX)
        is_sub_dg = (mdiag >= SUB_MIN) & (mdiag <= SUB_MAX)

        sel_dg1 = is_sub_dg & (cw_bmat | ccw_bmat)
        sel_cw1 = (~sel_dg1) & is_sub_cw & dg_bmat
        sel_ccw1 = (~sel_dg1) & (~sel_cw1) & is_sub_ccw & dg_bmat
        sel_cw2 = (~sel_dg1) & (~sel_cw1) & (~sel_ccw1) & is_sub_cw & s_mat
        sel_ccw2 = (~sel_dg1) & (~sel_cw1) & (~sel_ccw1) & (~sel_cw2) & is_sub_ccw & s_mat
        sel_dg3 = (~sel_dg1) & (~sel_cw1) & (~sel_ccw1) & (~sel_cw2) & (~sel_ccw2) & is_sub_dg & (cw_mat | ccw_mat)
        sel_cw3 = (~sel_dg1) & (~sel_cw1) & (~sel_ccw1) & (~sel_cw2) & (~sel_ccw2) & (~sel_dg3) & is_sub_cw & dg_mat
        sel_ccw3 = (~sel_dg1) & (~sel_cw1) & (~sel_ccw1) & (~sel_cw2) & (~sel_ccw2) & (~sel_dg3) & (~sel_cw3) & is_sub_ccw & dg_mat

        sel_dg = sel_dg1 | sel_dg3
        sel_cw = sel_cw1 | sel_cw2 | sel_cw3
        sel_ccw = sel_ccw1 | sel_ccw2 | sel_ccw3
        has_poly_pair = sel_dg | sel_cw | sel_ccw

        sub_l = np.where(sel_dg, SUB_LEVEL[mdiag], np.where(sel_cw, SUB_LEVEL[mcw], np.where(sel_ccw, SUB_LEVEL[mccw], np.uint8(0))))
        cost_poly = np.maximum(np.uint8(1), np.where(sub_l < 5, np.uint8(5) - sub_l, np.uint8(1)))

        fire_poly = is_bonded_cat & (~acted) & has_poly_pair & (es >= cost_poly) & (u_poly < p_poly)
        if np.any(fire_poly):
            dg_use_cw = np.where(
                sel_dg1,
                cw_bmat & ((~ccw_bmat) | ((r_partner & np.uint32(2)) == 0)),
                cw_mat & ((~ccw_mat) | ((r_partner & np.uint32(2)) == 0)),
            )
            tmpl_m = np.where(
                sel_dg, np.where(dg_use_cw, mcw, mccw),
                np.where(sel_cw1 | sel_cw3, mdiag, np.where(sel_ccw1 | sel_ccw3, mdiag, ms)),
            )
            pdir_val = np.where(
                sel_dg, np.where(dg_use_cw, (s & 3).astype(np.uint8), ((s + 3) & 3).astype(np.uint8)),
                np.where(sel_cw1 | sel_cw3, ccw_dir, np.where(sel_ccw1 | sel_ccw3, cw_dir, np.where(sel_cw2, ((s + 3) & 3).astype(np.uint8), (s & 3).astype(np.uint8)))),
            )
            err_eff = np.where(fine_poly_hit & (d_poly <= 1), p_copy_err_base * np.float32(0.5), p_copy_err_base)
            err_m = ((r_err_type % np.uint32(8)) + np.uint32(MON_MIN)).astype(np.uint8)
            prod_m = np.where(u_err < err_eff, err_m, tmpl_m)
            nasc_me = (META_NASCENT_BIT | (pdir_val << np.uint8(5))).astype(np.uint8)

            es = np.where(fire_poly, es - cost_poly, es)
            mcw = np.where(fire_poly & sel_cw, prod_m, mcw); ecw = np.where(fire_poly & sel_cw, np.uint8(0), ecw); mecw = np.where(fire_poly & sel_cw, nasc_me, mecw)
            mccw = np.where(fire_poly & sel_ccw, prod_m, mccw); eccw = np.where(fire_poly & sel_ccw, np.uint8(0), eccw); meccw = np.where(fire_poly & sel_ccw, nasc_me, meccw)
            mdiag = np.where(fire_poly & sel_dg, prod_m, mdiag); ediag = np.where(fire_poly & sel_dg, np.uint8(0), ediag); mediag = np.where(fire_poly & sel_dg, nasc_me, mediag)
            if has_iso:
                tmpl_iso = np.where(
                    sel_dg, np.where(dg_use_cw, isocw, isoccw),
                    np.where(sel_cw1 | sel_cw3, isodiag, np.where(sel_ccw1 | sel_ccw3, isodiag, isos)),
                )
                isocw = np.where(fire_poly & sel_cw, tmpl_iso, isocw)
                isoccw = np.where(fire_poly & sel_ccw, tmpl_iso, isoccw)
                isodiag = np.where(fire_poly & sel_dg, tmpl_iso, isodiag)
            acted = acted | fire_poly
            if stats is not None:
                stats["flux_poly"] = stats.get("flux_poly", 0) + int(np.sum(fire_poly))
                stats["flux_poly_d0"] = stats.get("flux_poly_d0", 0) + int(np.sum(fire_poly & (d_poly == 0)))
                stats["flux_poly_d1"] = stats.get("flux_poly_d1", 0) + int(np.sum(fire_poly & (d_poly == 1)))
                stats["flux_poly_d2"] = stats.get("flux_poly_d2", 0) + int(np.sum(fire_poly & (d_poly == 2)))
                stats["flux_poly_fine_hit"] = stats.get("flux_poly_fine_hit", 0) + int(np.sum(fire_poly & fine_poly_hit & (d_poly <= 1)))

        # ---- Reaction 3: Strictly Segregated Ligation (LOCK_LIG, K_fine bonus on Priority 1) ----
        d_lig = POPCOUNT8[key_core ^ lock_lig_t]
        p_lig = _cat_prob(d_lig, is_bonded_cat, allow_d2=True)
        fine_lig_hit = (is_bonded_cat & (key_fine == lock_fine_lig_t) & (d_lig == 1)) if use_k12 else np.zeros_like(is_mon_s)
        p_lig_p1 = np.where(fine_lig_hit, np.float32(0.50), p_lig)

        n_int_bonds = (
            bonded_cw.astype(np.uint8) + bonded_ccw.astype(np.uint8)
            + ((bcw & cw_diag_bit_cw) != 0).astype(np.uint8) + ((bccw & ccw_diag_bit_ccw) != 0).astype(np.uint8)
        )
        act_lig = can_act & (~acted) & (es >= E_BOND) & (n_int_bonds < 3) & (u_lig < p_lig_p1)
        if np.any(act_lig):
            val_s = POPCOUNT4[bs] < V_MAX[ms]; val_cw = POPCOUNT4[bcw] < V_MAX[mcw]
            val_ccw = POPCOUNT4[bccw] < V_MAX[mccw]; val_dg = POPCOUNT4[bdiag] < V_MAX[mdiag]
            n_s = (mes & META_NASCENT_BIT) != 0; p_s = (mes >> np.uint8(5)) & np.uint8(3)
            n_cw = (mecw & META_NASCENT_BIT) != 0; p_cw = (mecw >> np.uint8(5)) & np.uint8(3)
            n_ccw = (meccw & META_NASCENT_BIT) != 0; p_ccw = (meccw >> np.uint8(5)) & np.uint8(3)
            n_dg = (mediag & META_NASCENT_BIT) != 0; p_dg = (mediag >> np.uint8(5)) & np.uint8(3)

            d_cd = ccw_dir; d_dc = (s & 3).astype(np.uint8)
            d_kd = cw_dir; d_dk = ((s + 3) & 3).astype(np.uint8)
            d_sc = cw_dir; d_cs = ((s + 3) & 3).astype(np.uint8)
            d_sk = ccw_dir; d_ks = (s & 3).astype(np.uint8)

            ok_cd = act_lig & (mcw >= MON_MIN) & (mdiag >= MON_MIN) & ((bcw & cw_diag_bit_cw) == 0) & val_cw & val_dg & (~((n_cw & (p_cw == d_cd)) | (n_dg & (p_dg == d_dc))))
            ok_kd = act_lig & (mccw >= MON_MIN) & (mdiag >= MON_MIN) & ((bccw & ccw_diag_bit_ccw) == 0) & val_ccw & val_dg & (~((n_ccw & (p_ccw == d_kd)) | (n_dg & (p_dg == d_dk))))
            ok_sc = act_lig & (mcw >= MON_MIN) & (~bonded_cw) & val_s & val_cw & (~((n_s & (p_s == d_sc)) | (n_cw & (p_cw == d_cs))))
            ok_sk = act_lig & (mccw >= MON_MIN) & (~bonded_ccw) & val_s & val_ccw & (~((n_s & (p_s == d_sk)) | (n_ccw & (p_ccw == d_ks))))

            def _is_tpair(na, pa, ba, nb, pb, bb, dab):
                perp_a = (pa & np.uint8(1)) != (dab & np.uint8(1))
                perp_b = (pb & np.uint8(1)) != (dab & np.uint8(1))
                return (na & nb & (pa == pb) & perp_a) | (na & (~nb) & perp_a & (bb != 0)) | (nb & (~na) & perp_b & (ba != 0))

            t_cd = ok_cd & _is_tpair(n_cw, p_cw, bcw, n_dg, p_dg, bdiag, d_cd)
            t_kd = ok_kd & _is_tpair(n_ccw, p_ccw, bccw, n_dg, p_dg, bdiag, d_kd)
            t_sc = ok_sc & _is_tpair(n_s, p_s, bs, n_cw, p_cw, bcw, d_sc)
            t_sk = ok_sk & _is_tpair(n_s, p_s, bs, n_ccw, p_ccw, bccw, d_sk)
            p1_cd = t_cd; p1_kd = (~p1_cd) & t_kd; p1_sc = (~p1_cd) & (~p1_kd) & t_sc; p1_sk = (~p1_cd) & (~p1_kd) & (~p1_sc) & t_sk
            has_p1 = p1_cd | p1_kd | p1_sc | p1_sk

            gen_mult = np.where(is_bonded_cat, np.float32(params.p_lig_gen_mult), np.float32(1.0))
            gen_ok = u_lig < (p_lig * gen_mult)
            g_cd = ok_cd & gen_ok & (~n_cw) & (~n_dg)
            g_kd = ok_kd & gen_ok & (~n_ccw) & (~n_dg)
            g_sc = ok_sc & gen_ok & (~n_s) & (~n_cw)
            g_sk = ok_sk & gen_ok & (~n_s) & (~n_ccw)
            p2_cd = (~has_p1) & g_cd; p2_kd = (~has_p1) & (~p2_cd) & g_kd
            p2_sc = (~has_p1) & (~p2_cd) & (~p2_kd) & g_sc; p2_sk = (~has_p1) & (~p2_cd) & (~p2_kd) & (~p2_sc) & g_sk

            can_cd = p1_cd | p2_cd; can_kd = p1_kd | p2_kd; can_sc = p1_sc | p2_sc; can_sk = p1_sk | p2_sk
            fire_lig = can_cd | can_kd | can_sc | can_sk

            es = np.where(fire_lig, es - np.uint8(E_BOND), es)
            bcw = np.where(can_cd, bcw | cw_diag_bit_cw, bcw); bdiag = np.where(can_cd, bdiag | cw_diag_bit_diag, bdiag)
            bccw = np.where(can_kd, bccw | ccw_diag_bit_ccw, bccw); bdiag = np.where(can_kd, bdiag | ccw_diag_bit_diag, bdiag)
            bs = np.where(can_sc, bs | cw_self_bit, bs); bcw = np.where(can_sc, bcw | cw_nbr_bit, bcw)
            bs = np.where(can_sk, bs | ccw_self_bit, bs); bccw = np.where(can_sk, bccw | ccw_nbr_bit, bccw)
            acted = acted | fire_lig
            if stats is not None:
                has_p2 = p2_cd | p2_kd | p2_sc | p2_sk
                stats["flux_lig_tmpl"] = stats.get("flux_lig_tmpl", 0) + int(np.sum(has_p1))
                stats["flux_lig_gen"] = stats.get("flux_lig_gen", 0) + int(np.sum(has_p2))
                stats["flux_lig_gen_prebio"] = stats.get("flux_lig_gen_prebio", 0) + int(np.sum(has_p2 & (~is_bonded_cat)))
                stats["flux_lig_gen_bonded"] = stats.get("flux_lig_gen_bonded", 0) + int(np.sum(has_p2 & is_bonded_cat))

        # Anti-shadowing late CAT for charged catalysts (es >= 4)
        _apply_cat(es >= np.uint8(4))

        # ---- Reaction 4a: Lock-and-Key Foreign Bond Proteolysis (12-bit when enable_k12=1 else 8-bit) ----
        can_prot = (not params.disable_predation) & is_bonded_cat & (~acted) & (es >= 1)
        has_e_cd = (bcw & cw_diag_bit_cw) != 0
        has_e_kd = (bccw & ccw_diag_bit_ccw) != 0
        if (not params.disable_predation) and np.any(can_prot & (has_e_cd | has_e_kd)):
            if use_k12:
                b_tgt = bond12_t[key_k12]
                m_cd = (b_tgt >= 0) & (b_tgt == PAIR_IDX[r_cw_v, r_dg_v])
                m_kd = (b_tgt >= 0) & (b_tgt == PAIR_IDX[r_ccw_v, r_dg_v])
            else:
                m_cd = key_core == lock_bond8_t[r_cw_v, r_dg_v]
                m_kd = key_core == lock_bond8_t[r_ccw_v, r_dg_v]
            hh_cd = (IS_HYDRO[mcw] != 0) & (IS_HYDRO[mdiag] != 0)
            hh_kd = (IS_HYDRO[mccw] != 0) & (IS_HYDRO[mdiag] != 0)
            p_bcd = np.where(m_cd, np.where(hh_cd, np.float32(0.3), np.float32(1.0)), np.float32(0.0))
            p_bkd = np.where(m_kd, np.where(hh_kd, np.float32(0.3), np.float32(1.0)), np.float32(0.0))
            cl_cd = can_prot & has_e_cd & (u_prot < p_bcd)
            cl_kd = can_prot & (~cl_cd) & has_e_kd & (u_prot < p_bkd)
            fire_prot = cl_cd | cl_kd
            es = np.where(fire_prot, es - np.uint8(1), es)
            bcw = np.where(cl_cd, bcw & (~cw_diag_bit_cw), bcw); bdiag = np.where(cl_cd, bdiag & (~cw_diag_bit_diag), bdiag)
            bccw = np.where(cl_kd, bccw & (~ccw_diag_bit_ccw), bccw); bdiag = np.where(cl_kd, bdiag & (~ccw_diag_bit_diag), bdiag)
            acted = acted | fire_prot
            if stats is not None:
                stats["flux_bond_break"] = stats.get("flux_bond_break", 0) + int(np.sum(fire_prot))

        # ---- Reaction 4b: Lock-and-Key Unbonded Monomer Lysis (+3 E, 12-bit when enable_k12=1 else 8-bit) ----
        can_lyse = (not params.disable_predation) & is_bonded_cat & (~acted)
        ub_cw = (mcw >= MON_MIN) & (bcw == 0)
        ub_ccw = (mccw >= MON_MIN) & (bccw == 0)
        if (not params.disable_predation) and np.any(can_lyse & (ub_cw | ub_ccw)):
            if use_k12:
                l_tgt = lyse12_t[key_k12]
                m_lcw = (l_tgt >= 0) & (l_tgt == r_cw_v)
                m_lccw = (l_tgt >= 0) & (l_tgt == r_ccw_v)
            else:
                m_lcw = key_core == lock_lyse8_t[r_cw_v]
                m_lccw = key_core == lock_lyse8_t[r_ccw_v]
            p_lcw = np.where(m_lcw, np.where(IS_HYDRO[mcw] != 0, np.float32(0.3), np.float32(1.0)), np.float32(0.0))
            p_lccw = np.where(m_lccw, np.where(IS_HYDRO[mccw] != 0, np.float32(0.3), np.float32(1.0)), np.float32(0.0))
            ly_cw = can_lyse & ub_cw & (u_lyse < p_lcw)
            ly_ccw = can_lyse & (~ly_cw) & ub_ccw & (u_lyse < p_lccw)
            fire_lyse = ly_cw | ly_ccw
            es = np.where(fire_lyse, np.minimum(E_MAX, es.astype(np.int16) + 3).astype(np.uint8), es)
            mcw = np.where(ly_cw, np.uint8(SUB_ASH), mcw); ecw = np.where(ly_cw, np.uint8(0), ecw); mecw = np.where(ly_cw, np.uint8(0), mecw)
            mccw = np.where(ly_ccw, np.uint8(SUB_ASH), mccw); eccw = np.where(ly_ccw, np.uint8(0), eccw); meccw = np.where(ly_ccw, np.uint8(0), meccw)
            if has_iso:
                isocw = np.where(ly_cw, np.uint8(0), isocw); isoccw = np.where(ly_ccw, np.uint8(0), isoccw)
            acted = acted | fire_lyse
            if stats is not None:
                stats["flux_lyse"] = stats.get("flux_lyse", 0) + int(np.sum(fire_lyse))

        _scatter(m, s, ms); _scatter(bo, s, bs); _scatter(en, s, es); _scatter(me, s, mes)
        _scatter(m, cw, mcw); _scatter(bo, cw, bcw); _scatter(en, cw, ecw); _scatter(me, cw, mecw)
        _scatter(m, ccw, mccw); _scatter(bo, ccw, bccw); _scatter(en, ccw, eccw); _scatter(me, ccw, meccw)
        _scatter(m, diag, mdiag); _scatter(bo, diag, bdiag); _scatter(en, diag, ediag); _scatter(me, diag, mediag)
        if has_iso:
            _scatter(iso, s, isos); _scatter(iso, cw, isocw); _scatter(iso, ccw, isoccw); _scatter(iso, diag, isodiag)

    # ------------------------------------------------------------------
    # Sub-phase 3: Thermal Bond Breaking, Unbonded Monomer Decay & H-Bond Unzipping
    # ------------------------------------------------------------------
    if params.temperature > 0.0:
        for k in range(4):
            u_slot = (rot + k) & 3; v_slot = (u_slot + 1) & 3
            u_bit = (np.uint8(1) << ((u_slot + 1) & 3)).astype(np.uint8)
            v_bit = (np.uint8(1) << ((u_slot + 3) & 3)).astype(np.uint8)
            bu = _gather(bo, u_slot); bv = _gather(bo, v_slot)
            u_brk = rng.next_f32()
            do_brk = ((bu & u_bit) != 0) & (u_brk < temp)
            _scatter(bo, u_slot, np.where(do_brk, bu & (~u_bit), bu))
            _scatter(bo, v_slot, np.where(do_brk, bv & (~v_bit), bv))

        for k in range(4):
            s = (rot + k) & 3
            ms = _gather(m, s); bs = _gather(bo, s); es = _gather(en, s); mes = _gather(me, s)
            u_dec = rng.next_f32()
            do_dec = (ms >= MON_MIN) & (bs == 0) & (u_dec < temp)
            _scatter(m, s, np.where(do_dec, np.uint8(SUB_ASH), ms))
            _scatter(en, s, np.where(do_dec, np.uint8(0), es))
            _scatter(me, s, np.where(do_dec, np.uint8(0), mes))
            if has_iso:
                isos = _gather(iso, s)
                _scatter(iso, s, np.where(do_dec, np.uint8(0), isos))

    p_uz = np.float32(params.p_unzip)
    for k in range(4):
        s = (rot + k) & 3; cw = (s + 1) & 3; ccw = (s + 3) & 3
        cw_dir = ((s + 1) & 3).astype(np.uint8); ccw_dir = ((s + 2) & 3).astype(np.uint8)
        u_uz = rng.next_f32()
        mes = _gather(me, s)
        is_nasc = (mes & META_NASCENT_BIT) != 0
        pdir = (mes >> np.uint8(5)) & np.uint8(3)
        mcw = _gather(m, cw); mccw = _gather(m, ccw)
        tmpl_gone = ((pdir == cw_dir) & (mcw < MON_MIN)) | ((pdir == ccw_dir) & (mccw < MON_MIN))
        do_uz = is_nasc & (tmpl_gone | (u_uz < p_uz))
        _scatter(me, s, np.where(do_uz, mes & META_LOW_MASK, mes))

    # ------------------------------------------------------------------
    # Sub-phase 4a: Fickian Covalent Energy Conduction & Prebiotic Collisional Cap (dPhi = 0)
    # ------------------------------------------------------------------
    has_bonded_h = np.any((IS_HYDRO[m] != 0) & (bo != 0), axis=0)
    for k in range(4):
        u_slot = (rot + k) & 3; v_slot = (u_slot + 1) & 3
        u_bit = (np.uint8(1) << ((u_slot + 1) & 3)).astype(np.uint8)
        mu = _gather(m, u_slot); mv = _gather(m, v_slot)
        bu = _gather(bo, u_slot); bv = _gather(bo, v_slot)
        eu = _gather(en, u_slot); ev = _gather(en, v_slot)
        u_cond = rng.next_f32()
        is_b = (bu & u_bit) != 0
        u_to_v = is_b & (eu >= ev + np.uint8(1)) & (ev < E_MAX) & (u_cond < np.float32(0.5))
        v_to_u = is_b & (~u_to_v) & (ev >= eu + np.uint8(1)) & (eu < E_MAX) & (u_cond < np.float32(0.5))
        eu_n = np.where(u_to_v, eu - np.uint8(1), np.where(v_to_u, eu + np.uint8(1), eu))
        ev_n = np.where(u_to_v, ev + np.uint8(1), np.where(v_to_u, ev - np.uint8(1), ev))

        both_ub_mon = (~is_b) & (bu == 0) & (bv == 0) & (mu >= MON_MIN) & (mv >= MON_MIN) & (~has_bonded_h)
        c_uv = both_ub_mon & (eu_n >= 4) & (ev_n < 3)
        c_vu = both_ub_mon & (~c_uv) & (ev_n >= 4) & (eu_n < 3)
        tx_uv = np.minimum(np.where(ev_n < 3, np.uint8(3) - ev_n, np.uint8(0)), np.where(eu_n >= 4, eu_n - np.uint8(1), np.uint8(0)))
        tx_vu = np.minimum(np.where(eu_n < 3, np.uint8(3) - eu_n, np.uint8(0)), np.where(ev_n >= 4, ev_n - np.uint8(1), np.uint8(0)))
        eu_n = np.where(c_uv, eu_n - tx_uv, np.where(c_vu, eu_n + tx_vu, eu_n))
        ev_n = np.where(c_uv, ev_n + tx_uv, np.where(c_vu, ev_n - tx_vu, ev_n))
        _scatter(en, u_slot, eu_n); _scatter(en, v_slot, ev_n)

    # ------------------------------------------------------------------
    # Sub-phase 4b: Orthogonal Passive Diffusion (Semipermeable H + Amphiphilic Curvature, dPhi = 0)
    # ------------------------------------------------------------------
    axis = (rng.next_u32() & np.uint32(1)).astype(np.int64)
    p_diff_base = np.float32(params.p_diff)
    p_diff_eff = np.where(has_bonded_h, p_diff_base * hydro_bar, p_diff_base)
    poly_w = np.where(bo != 0, np.where(IS_HYDRO[m] != 0, np.uint8(2), np.uint8(1)), np.uint8(0))
    aff_suppress = np.float32(1.0 - 0.8 * params.affinity_bias)

    pair_defs = (
        (np.zeros_like(axis), np.where(axis == 0, 1, 3)),
        (np.where(axis == 0, 3, 1), np.full_like(axis, 2)),
    )
    for u_slot, v_slot in pair_defs:
        u_sw = rng.next_f32()
        mu = _gather(m, u_slot); mv = _gather(m, v_slot)
        bu = _gather(bo, u_slot); bv = _gather(bo, v_slot)
        eu = _gather(en, u_slot); ev = _gather(en, v_slot)
        meu = _gather(me, u_slot); mev = _gather(me, v_slot)

        eligible = (bu == 0) & (bv == 0) & (mu != mv)
        u_other = (v_slot + 2) & 3; v_other = (u_slot + 2) & 3
        wu = _gather(poly_w, u_other); wv = _gather(poly_w, v_other)
        moving_away = ((mu > 0) & (mv == 0) & (wu > wv)) | ((mv > 0) & (mu == 0) & (wv > wu))

        if use_stokes:
            # Semipermeable wall in block containing bonded H
            p_semi = np.minimum(P_CROSS[mu], P_CROSS[mv])
            p_base = np.where(has_bonded_h, p_diff_base * p_semi, p_diff_base)
            p_sw = np.where(moving_away, p_base * aff_suppress, p_base)
            # Amphiphilic curvature: suppress clumping of unbonded H into >=3 H block
            n_h_blk = (IS_HYDRO[m[0]] + IS_HYDRO[m[1]] + IS_HYDRO[m[2]] + IS_HYDRO[m[3]]).astype(np.uint8)
            h_u = IS_HYDRO[mu] != 0; h_v = IS_HYDRO[mv] != 0
            # Orthogonal H neighbors of u_slot (v_slot and u_other) vs v_slot (u_slot and v_other)
            h_uo = IS_HYDRO[_gather(m, u_other)] != 0; h_vo = IS_HYDRO[_gather(m, v_other)] != 0
            clump_u = h_u & (~h_v) & h_vo & (~h_uo) & (n_h_blk >= 3)
            clump_v = h_v & (~h_u) & h_uo & (~h_vo) & (n_h_blk >= 3)
            p_sw = np.where(clump_u | clump_v, p_sw * np.float32(0.15), p_sw)
        else:
            p_sw = np.where(moving_away, p_diff_eff * aff_suppress, p_diff_eff)

        is_nasc_pair = ((meu & META_NASCENT_BIT) != 0) | ((mev & META_NASCENT_BIT) != 0)
        p_sw = np.where(is_nasc_pair, p_sw * np.float32(0.05), p_sw)
        do_sw = eligible & (u_sw < p_sw)

        _scatter(m, u_slot, np.where(do_sw, mv, mu)); _scatter(m, v_slot, np.where(do_sw, mu, mv))
        _scatter(en, u_slot, np.where(do_sw, ev, eu)); _scatter(en, v_slot, np.where(do_sw, eu, ev))
        _scatter(me, u_slot, np.where(do_sw, mev & META_LOW_MASK, meu)); _scatter(me, v_slot, np.where(do_sw, meu & META_LOW_MASK, mev))
        if has_iso:
            iu = _gather(iso, u_slot); iv = _gather(iso, v_slot)
            _scatter(iso, u_slot, np.where(do_sw, iv, iu)); _scatter(iso, v_slot, np.where(do_sw, iu, iv))

    # ------------------------------------------------------------------
    # Sub-phase 4c: Polymer Mobility (Degree-1 Pivot & Degree-2 Kink + Stokes + Curvature + Semipermeable H)
    # ------------------------------------------------------------------
    p_poly_base = np.float32(min(0.5, params.p_poly_move_scale * params.temperature))
    if p_poly_base > 0.0:
        moved = np.zeros((b_size, bh, bw), dtype=bool)
        for k in range(4):
            u_slot = (rot + k) & 3; cw_slot = (u_slot + 1) & 3
            v_slot = (u_slot + 2) & 3; ccw_slot = (u_slot + 3) & 3

            cw_self_bit = (np.uint8(1) << ((u_slot + 1) & 3)).astype(np.uint8)
            cw_nbr_bit = (np.uint8(1) << ((u_slot + 3) & 3)).astype(np.uint8)
            ccw_self_bit = (np.uint8(1) << ((u_slot + 2) & 3)).astype(np.uint8)
            ccw_nbr_bit = (np.uint8(1) << (u_slot & 3)).astype(np.uint8)
            cw_diag_bit_cw = ccw_self_bit; cw_diag_bit_diag = ccw_nbr_bit
            ccw_diag_bit_ccw = cw_self_bit; ccw_diag_bit_diag = cw_nbr_bit

            u_pm = rng.next_f32()
            mu = _gather(m, u_slot); bu = _gather(bo, u_slot); eu = _gather(en, u_slot); meu = _gather(me, u_slot)
            mv = _gather(m, v_slot); bv = _gather(bo, v_slot); ev = _gather(en, v_slot); mev = _gather(me, v_slot)
            bcw = _gather(bo, cw_slot); bccw = _gather(bo, ccw_slot)

            is_piv_cw = bu == cw_self_bit
            is_piv_ccw = bu == ccw_self_bit
            is_kink = bu == (cw_self_bit | ccw_self_bit)
            is_h_u = IS_HYDRO[mu] != 0

            if use_stokes:
                # Semipermeable H-membrane: bonded H may Pivot/Kink swap with ANY unbonded V (bonds[V]==0)
                target_ok = np.where(is_h_u, bv == 0, mv == VACUUM)
                deg_u = POPCOUNT4[bu].astype(np.float32)
                stokes_m = np.float32(1.0) / (np.float32(1.0) + stokes_a * deg_u)
                # Permeability of V crossing H wall
                cross_m = np.where(is_h_u, P_CROSS[mv], np.float32(1.0))
                # Amphiphilic curvature: orthogonal H neighbors in block (cw and ccw)
                mcw_v = _gather(m, cw_slot); mccw_v = _gather(m, ccw_slot)
                n_h_orth = (IS_HYDRO[mcw_v] + IS_HYDRO[mccw_v]).astype(np.uint8)
                n_h_blk = (IS_HYDRO[mu] + IS_HYDRO[mv] + n_h_orth).astype(np.uint8)
                curv_m = np.where(is_h_u & ((n_h_orth >= 2) | (n_h_blk >= 3)), np.float32(0.15), np.float32(1.0))
                p_pm = p_poly_base * stokes_m * cross_m * curv_m
            else:
                target_ok = mv == VACUUM
                p_pm = np.where(is_h_u, p_poly_base * hydro_bar, p_poly_base)

            do_move = (~moved) & target_ok & (is_piv_cw | is_piv_ccw | is_kink) & (u_pm < p_pm)
            do_piv_cw = do_move & is_piv_cw; do_piv_ccw = do_move & is_piv_ccw; do_kink = do_move & is_kink

            bu_n = np.where(do_move, np.uint8(0), bu)
            bv_n = np.where(do_piv_cw, cw_diag_bit_diag, bv)
            bv_n = np.where(do_piv_ccw, ccw_diag_bit_diag, bv_n)
            bv_n = np.where(do_kink, cw_diag_bit_diag | ccw_diag_bit_diag, bv_n)
            bcw_n = np.where(do_piv_cw | do_kink, (bcw & (~cw_nbr_bit)) | cw_diag_bit_cw, bcw)
            bccw_n = np.where(do_piv_ccw | do_kink, (bccw & (~ccw_nbr_bit)) | ccw_diag_bit_ccw, bccw)

            _scatter(m, u_slot, np.where(do_move, mv, mu)); _scatter(m, v_slot, np.where(do_move, mu, mv))
            _scatter(en, u_slot, np.where(do_move, ev, eu)); _scatter(en, v_slot, np.where(do_move, eu, ev))
            _scatter(me, u_slot, np.where(do_move, mev & META_LOW_MASK, meu)); _scatter(me, v_slot, np.where(do_move, meu & META_LOW_MASK, mev))
            _scatter(bo, u_slot, bu_n); _scatter(bo, v_slot, bv_n)
            _scatter(bo, cw_slot, bcw_n); _scatter(bo, ccw_slot, bccw_n)
            if has_iso:
                iu = _gather(iso, u_slot); iv = _gather(iso, v_slot)
                _scatter(iso, u_slot, np.where(do_move, iv, iu)); _scatter(iso, v_slot, np.where(do_move, iu, iv))
            moved = moved | do_move

    state.matter = _unpack_blocks(m, oy, ox)
    state.bonds = _unpack_blocks(bo, oy, ox)
    state.energy = _unpack_blocks(en, oy, ox)
    state.meta = _unpack_blocks(me, oy, ox)
    if has_iso:
        state.iso_tag = _unpack_blocks(iso, oy, ox)
    state.step += 1
    return state
