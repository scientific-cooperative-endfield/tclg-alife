"""Reference CPU implementation (NumPy) of Thermo-Catalytic Lattice Gas v2.0 (TCLG v2.0).

"Zero Verbs Chemistry":
- 0: VACUUM
- 1..7: Energy-ladder substrates S0..S6 (chemical potential U = matter - 1)
- 8..15: 8 "dumb" residues R0..R7 (chemical potential U_mon = 4, E_max = 10, ALL DECAY = 1.0)
- D4-invariant 2D-folding key K = PERM8[(r_C << 5) | (r_P << 2) | geo]
- Universal lock-and-key catalysis: Syntrophic Catabolism, Template Synthesis (H-Bond Registry),
  Strictly Segregated Ligation (Anti-Crosslink + nascent isolation), and Lock-and-Key Proteolysis/Lysis.
- Strict Lyapunov potential: Phi = sum(E) + 2*N_bonds + 4*N_monomers + sum_{m in 1..7}(m - 1).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

# Matter layout
VACUUM = 0
SUB_MIN = 1   # S0 (U = 0)
SUB_MAX = 7   # S6 (U = 6)
MON_MIN = 8   # R0 (r = 0)
MON_MAX = 15  # R7 (r = 7)

# Bond bitmasks
BOND_N = 1
BOND_E = 2
BOND_S = 4
BOND_W = 8

E_MAX = 10
U_MON = 4
U_BOND = 2
E_BOND = 3

# Meta bitmasks (H-Bond Registry)
META_LOW_MASK = np.uint8(0x0F)
META_NASCENT_BIT = np.uint8(0x10)
META_HBOND_MASK = np.uint8(0x70)

MARGOLUS_OFFSETS = ((0, 0), (1, 1), (1, 0), (0, 1))

# Lookup tables
POPCOUNT4 = np.array([0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4], dtype=np.uint8)
POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# Hydrophobic bit: is_hydro(r) = (r & 1) for matter in 8..15
IS_HYDRO = np.array(
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.uint8
)
# Valence: V_max(r) = 3 if (r & 3) == 3 (R3=11, R7=15), else 2 for monomers, 0 for 0..7
V_MAX = np.array(
    [0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 3, 2, 2, 2, 3], dtype=np.uint8
)
# Zero-Cheat Decay Audit: ALL 8 residues decay at 1.0x
DECAY_MULT = np.array(
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    dtype=np.float32,
)

# 15 syntrophic catabolism channels (hi, lo) with hi in 2..6, lo in 0..hi-2
CAT_CHANNELS: tuple[tuple[int, int], ...] = tuple(
    (hi, lo) for hi in range(2, 7) for lo in range(0, hi - 1)
)
assert len(CAT_CHANNELS) == 15

CHEM_SEED = 20260200


def _build_quantum_chemistry(seed: int = CHEM_SEED) -> dict:
    """Deterministically generate PERM8 and collision-free LOCK_* tables (TCLG v2.1)."""
    rng = np.random.default_rng(seed)
    perm8 = rng.permutation(256).astype(np.uint8)
    k_mono = np.array([perm8[(r << 5) | (r << 2) | 0] for r in range(8)], dtype=np.uint8)

    # 1. Place LOCK_LIG at d==1 from k_mono[0], and swap PERM8 so k_mono[2] is ALSO at d==1 from LOCK_LIG
    lock_lig = int(k_mono[0]) ^ 1
    target_k2 = lock_lig ^ 2  # distinct from k_mono[0], also at d==1 from lock_lig
    idx_k2 = (2 << 5) | (2 << 2) | 0
    if int(perm8[idx_k2]) != target_k2:
        pos_target = int(np.where(perm8 == target_k2)[0][0])
        perm8[idx_k2], perm8[pos_target] = perm8[pos_target], perm8[idx_k2]
    k_mono = np.array([perm8[(r << 5) | (r << 2) | 0] for r in range(8)], dtype=np.uint8)
    assert int(POPCOUNT8[int(k_mono[0]) ^ lock_lig]) == 1
    assert int(POPCOUNT8[int(k_mono[2]) ^ lock_lig]) == 1

    # 2. Place LOCK_CAT[(6, 3)] at d==1 from k_mono[1] and LOCK_CAT[(6, 2)] at d==1 from k_mono[3]
    #    with strict pairwise d >= 3 from lock_lig and from each other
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
        # Swap k_mono[3] to a key at d==1 from a valid candidate with d>=3 from lock_lig & lock_cat_63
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

    # 3. Pack 14 more locks (LOCK_POLY + remaining 13 LOCK_CAT) with pairwise d >= 3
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
    assert len(chosen) == 17, "Failed to pack 17 core locks with pairwise d >= 3"

    lock_poly = chosen[3]
    # Assign LOCK_CAT[hi, lo] (indexed 0..6 x 0..6, -1 if invalid)
    lock_cat = np.full((7, 7), -1, dtype=np.int16)
    lock_cat[6, 3] = lock_cat_63
    lock_cat[6, 2] = lock_cat_62
    rem_idx = 4
    for hi, lo in CAT_CHANNELS:
        if (hi, lo) in ((6, 3), (6, 2)):
            continue
        lock_cat[hi, lo] = chosen[rem_idx]
        rem_idx += 1

    # Verify pairwise d >= 3 across all 17 core locks
    all17 = [lock_lig, lock_poly] + [int(lock_cat[hi, lo]) for hi, lo in CAT_CHANNELS]
    for i in range(len(all17)):
        for j in range(i + 1, len(all17)):
            assert int(POPCOUNT8[all17[i] ^ all17[j]]) >= 3

    # 4. Pack 8 LOCK_LYSE[0..7] with pairwise d >= 3 and d >= 2 from LOCK_POLY, LOCK_LIG
    lock_lyse: list[int] = []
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
            lock_lyse = cur
            break
    assert len(lock_lyse) == 8

    # 5. Pick 36 distinct LOCK_BOND[r1, r2] (symmetric 8x8) with d >= 2 from LOCK_POLY, LOCK_LIG
    lock_bond = np.zeros((8, 8), dtype=np.uint8)
    bond_pool = [
        int(c)
        for c in rng.permutation(256)
        if int(POPCOUNT8[int(c) ^ lock_poly]) >= 2 and int(POPCOUNT8[int(c) ^ lock_lig]) >= 2
    ]
    idx_b = 0
    for r1 in range(8):
        for r2 in range(r1, 8):
            val = bond_pool[idx_b]
            lock_bond[r1, r2] = val
            lock_bond[r2, r1] = val
            idx_b += 1

    # Inverse lookup of PERM8 (for diagnostic scripts only, NOT used in engine)
    return {
        "PERM8": perm8,
        "LOCK_LIG": np.uint8(lock_lig),
        "LOCK_POLY": np.uint8(lock_poly),
        "LOCK_CAT": lock_cat,
        "LOCK_LYSE": np.array(lock_lyse, dtype=np.uint8),
        "LOCK_BOND": lock_bond,
    }


build_quantum_chemistry = _build_quantum_chemistry
_CHEM = _build_quantum_chemistry(CHEM_SEED)
PERM8: np.ndarray = _CHEM["PERM8"]
LOCK_LIG: np.uint8 = _CHEM["LOCK_LIG"]
LOCK_POLY: np.uint8 = _CHEM["LOCK_POLY"]
LOCK_CAT: np.ndarray = _CHEM["LOCK_CAT"]        # (7, 7) int16
LOCK_LYSE: np.ndarray = _CHEM["LOCK_LYSE"]      # (8,) uint8
LOCK_BOND: np.ndarray = _CHEM["LOCK_BOND"]      # (8, 8) uint8


@dataclass(frozen=True)
class PhysicsParamsV2:
    """Physical constants for TCLG v2.0 (Zero Verbs Chemistry)."""

    temperature: float = 0.004
    photo_inflow: float = 0.25
    p_diss: float = 0.03
    p_diff: float = 0.5
    p_poly_move_scale: float = 8.0
    hydro_barrier: float = 0.15
    affinity_bias: float = 0.5
    p_unzip: float = 0.01
    p_lig_gen_mult: float = 0.15
    prebio_lig_mode: int = 0
    p_copy_err: float = 0.01
    day_period: int = 0
    light_width_frac: float = 0.35
    n_light_bands: int = 1
    light_drift_period: int = 0
    disable_predation: bool = False


@dataclass
class LatticeStateV2:
    """Batch of B independent (H, W) toroidal lattices for TCLG v2.0."""

    matter: np.ndarray   # (B, H, W) uint8 in 0..15
    bonds: np.ndarray    # (B, H, W) uint8 in 0..15
    energy: np.ndarray   # (B, H, W) uint8 in 0..10 (0 for matter < 8)
    meta: np.ndarray     # (B, H, W) uint8 in 0..127
    e_field: np.ndarray  # (H, W) or (B, H, W) float32 in [0, 1]
    step: int = 0
    iso_tag: np.ndarray | None = None  # Optional strictly passive isotopic lineage label (0, 1, 2)


def make_photic_bands_v2(
    height: int,
    width: int,
    light_width_frac: float = 0.35,
    n_light_bands: int = 1,
) -> np.ndarray:
    n_bands = max(1, int(n_light_bands))
    period_x = max(2, width // n_bands)
    band_w = max(2, min(period_x, int(round(width * light_width_frac / n_bands))))
    field = np.zeros((height, width), dtype=np.float32)
    xs = np.arange(width)
    field[:, (xs % period_x) < band_w] = 1.0
    return field


def init_lattice_v2(
    batch: int,
    height: int,
    width: int,
    seed: int = 42,
    substrate_density: float = 0.35,
    monomer_density: float = 0.10,
    init_sub_level: int = 0,
    e_field: np.ndarray | None = None,
) -> LatticeStateV2:
    """Initialize a batch of random prebiotic v2.0 lattices with ZERO initial bonds."""
    if height < 4 or width < 4 or (height % 2) != 0 or (width % 2) != 0:
        raise ValueError("height and width must be even integers >= 4")
    if substrate_density + monomer_density > 1.0:
        raise ValueError("substrate_density + monomer_density must be <= 1.0")

    rng = np.random.default_rng(seed)
    u = rng.random((batch, height, width), dtype=np.float32)
    matter = np.zeros((batch, height, width), dtype=np.uint8)
    matter[u < substrate_density] = np.uint8(SUB_MIN + init_sub_level)
    mon_mask = (u >= substrate_density) & (u < substrate_density + monomer_density)
    matter[mon_mask] = rng.integers(MON_MIN, MON_MAX + 1, size=int(mon_mask.sum()), dtype=np.uint8)

    if e_field is None:
        e_field = make_photic_bands_v2(height, width)
    else:
        e_field = np.asarray(e_field, dtype=np.float32)

    return LatticeStateV2(
        matter=matter,
        bonds=np.zeros((batch, height, width), dtype=np.uint8),
        energy=np.zeros((batch, height, width), dtype=np.uint8),
        meta=np.zeros((batch, height, width), dtype=np.uint8),
        e_field=e_field,
        step=0,
    )


def compute_fold_key(r_c: int, r_p: int, bonds_c: int, d_cp: int) -> int:
    """Scalar D4-invariant 8-bit fold key K for a bonded residue C with partner P in direction d_cp."""
    other = bonds_c & (~(1 << d_cp)) & 0x0F
    pc = int(POPCOUNT4[other])
    if pc == 0:
        geo = 0
    elif pc >= 2:
        geo = 3
    else:
        opp_bit = 1 << ((d_cp + 2) & 3)
        geo = 1 if other == opp_bit else 2
    raw_idx = ((r_c & 7) << 5) | ((r_p & 7) << 2) | geo
    return int(PERM8[raw_idx])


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
    out[0] = v[:, :, 0, :, 0]
    out[1] = v[:, :, 0, :, 1]
    out[2] = v[:, :, 1, :, 1]
    out[3] = v[:, :, 1, :, 0]
    return out


def _unpack_blocks(blocks: np.ndarray, oy: int, ox: int) -> np.ndarray:
    _, b, bh, bw = blocks.shape
    v = np.empty((b, bh, 2, bw, 2), dtype=blocks.dtype)
    v[:, :, 0, :, 0] = blocks[0]
    v[:, :, 0, :, 1] = blocks[1]
    v[:, :, 1, :, 1] = blocks[2]
    v[:, :, 1, :, 0] = blocks[3]
    return np.roll(v.reshape(b, bh * 2, bw * 2), shift=(oy, ox), axis=(1, 2))


def _pack_field_blocks(field: np.ndarray, oy: int, ox: int) -> np.ndarray:
    rolled = np.roll(field, shift=(-oy, -ox), axis=(0, 1))
    h, w = rolled.shape
    v = rolled.reshape(h // 2, 2, w // 2, 2)
    out = np.empty((4, 1, h // 2, w // 2), dtype=np.float32)
    out[0, 0] = v[:, 0, :, 0]
    out[1, 0] = v[:, 0, :, 1]
    out[2, 0] = v[:, 1, :, 1]
    out[3, 0] = v[:, 1, :, 0]
    return out


def _gather(arr: np.ndarray, slot: np.ndarray) -> np.ndarray:
    return np.take_along_axis(arr, slot[None, ...], axis=0)[0]


def _scatter(arr: np.ndarray, slot: np.ndarray, val: np.ndarray) -> None:
    np.put_along_axis(arr, slot[None, ...], val[None, ...], axis=0)


def _cat_prob_from_dist(d: np.ndarray, is_bonded: np.ndarray, allow_d2: bool = False) -> np.ndarray:
    """Catalytic firing probability from Hamming distance d and bonded status (TCLG v2.1)."""
    if allow_d2:
        p_b = np.where(d == 0, np.float32(1.0), np.where(d == 1, np.float32(0.25), np.where(d == 2, np.float32(0.04), np.float32(0.0))))
    else:
        p_b = np.where(d == 0, np.float32(1.0), np.where(d == 1, np.float32(0.25), np.float32(0.0)))
    p_u = np.where(d <= 1, np.float32(0.05), np.float32(0.0))
    return np.where(is_bonded, p_b, p_u)


def step_lattice_v2(
    state: LatticeStateV2,
    params: PhysicsParamsV2,
    seed: int = 0,
    stats: dict[str, int] | None = None,
    chem: dict | None = None,
) -> LatticeStateV2:
    """Advance TCLG v2.0/v2.1 lattice state by 1 Margolus 2x2 step (in-place)."""
    perm8_t = PERM8 if chem is None else chem["PERM8"]
    lock_lig_t = LOCK_LIG if chem is None else chem["LOCK_LIG"]
    lock_poly_t = LOCK_POLY if chem is None else chem["LOCK_POLY"]
    lock_cat_t = LOCK_CAT if chem is None else chem["LOCK_CAT"]
    lock_lyse_t = LOCK_LYSE if chem is None else chem["LOCK_LYSE"]
    lock_bond_t = LOCK_BOND if chem is None else chem["LOCK_BOND"]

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
    p_copy_err = np.float32(params.p_copy_err)
    is_day = (params.day_period == 0) or ((t % params.day_period) < (params.day_period // 2))
    photo_eff = np.float32(params.photo_inflow if is_day else 0.0)
    p_diss = np.float32(params.p_diss)
    hydro_bar = np.float32(params.hydro_barrier)

    # ------------------------------------------------------------------
    # Sub-phase 1: Photochemical Pumping (S_k -> S_{k+1}), Dissipation & Substrate Relaxation
    # ------------------------------------------------------------------
    for k in range(4):
        s = (rot + k) & 3
        ms = _gather(m, s)
        es = _gather(en, s)
        efs = _gather(ef, s)

        u_photo = rng.next_f32()
        u_diss = rng.next_f32()
        u_sdec = rng.next_f32()

        if photo_eff > 0.0:
            can_pump = (ms >= SUB_MIN) & (ms < SUB_MAX) & (u_photo < np.minimum(np.float32(1.0), photo_eff * efs))
            ms = np.where(can_pump, ms + np.uint8(1), ms)

        # Monomer energy dissipation
        lose_e = (es > 0) & (u_diss < p_diss)
        es = np.where(lose_e, es - np.uint8(1), es)

        # Substrate thermal relaxation S_k -> S_{k-1} (k >= 1, i.e. matter in 2..7)
        if p_sub_dec > 0.0:
            rel_s = (ms >= np.uint8(SUB_MIN + 1)) & (ms <= SUB_MAX) & (u_sdec < p_sub_dec)
            ms = np.where(rel_s, ms - np.uint8(1), ms)
            if stats is not None:
                stats["flux_sub_decay"] = stats.get("flux_sub_decay", 0) + int(np.sum(rel_s))

        _scatter(m, s, ms)
        _scatter(en, s, es)

    # ------------------------------------------------------------------
    # Sub-phase 2: Emergent 2D-Folding & Lock-and-Key Catalysis (4 Universal Reactions)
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
        cw_diag_bit_cw = ccw_self_bit
        cw_diag_bit_diag = ccw_nbr_bit
        ccw_diag_bit_ccw = cw_self_bit
        ccw_diag_bit_diag = cw_nbr_bit

        ms = _gather(m, s); bs = _gather(bo, s); es = _gather(en, s); mes = _gather(me, s)
        mcw = _gather(m, cw); bcw = _gather(bo, cw); ecw = _gather(en, cw); mecw = _gather(me, cw)
        mccw = _gather(m, ccw); bccw = _gather(bo, ccw); eccw = _gather(en, ccw); meccw = _gather(me, ccw)
        mdiag = _gather(m, diag); bdiag = _gather(bo, diag); ediag = _gather(en, diag); mediag = _gather(me, diag)
        if has_iso:
            isos = _gather(iso, s); isocw = _gather(iso, cw); isoccw = _gather(iso, ccw); isodiag = _gather(iso, diag)

        # Fixed-schedule PRNG draws for this slot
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

        # Active catalyst: either bonded with an internal partner in this block, OR unbonded (prebiotic weak mode)
        can_act = is_mon_s & (has_int_bond | is_unbonded_s)
        is_bonded_cat = is_mon_s & has_int_bond

        # Compute D4-invariant 8-bit fold key K
        use_cw_p = bonded_cw & ((~bonded_ccw) | ((r_partner & np.uint32(1)) == 0))
        d_cp = np.where(use_cw_p, cw_dir, ccw_dir)
        r_c = np.where(is_mon_s, ms - np.uint8(MON_MIN), np.uint8(0))
        r_p_bonded = np.where(
            use_cw_p,
            np.where(mcw >= MON_MIN, mcw - np.uint8(MON_MIN), np.uint8(0)),
            np.where(mccw >= MON_MIN, mccw - np.uint8(MON_MIN), np.uint8(0)),
        )
        r_p = np.where(is_bonded_cat, r_p_bonded, r_c)

        other_b = bs & (~(np.uint8(1) << d_cp)) & np.uint8(0x0F)
        pc_other = POPCOUNT4[other_b]
        opp_bit = (np.uint8(1) << ((d_cp + np.uint8(2)) & np.uint8(3))).astype(np.uint8)
        geo_bonded = np.where(
            pc_other == 0,
            np.uint8(0),
            np.where(pc_other >= 2, np.uint8(3), np.where(other_b == opp_bit, np.uint8(1), np.uint8(2))),
        )
        geo = np.where(is_bonded_cat, geo_bonded, np.uint8(0))
        raw_idx = ((r_c.astype(np.int32) << 5) | (r_p.astype(np.int32) << 2) | geo.astype(np.int32))
        key_k = perm8_t[raw_idx]

        acted = np.zeros_like(is_mon_s)

        # ---- Reaction 1: Syntrophic Catabolism (S_hi -> S_lo, hi >= 2, hi - lo >= 2) ----
        # Find highest-potential substrate S_hi (matter in 3..7, i.e. hi >= 2) among (cw, ccw, diag)
        hi_cw = np.where((mcw >= 3) & (mcw <= SUB_MAX), mcw - np.uint8(1), np.uint8(0))
        hi_ccw = np.where((mccw >= 3) & (mccw <= SUB_MAX), mccw - np.uint8(1), np.uint8(0))
        hi_dg = np.where((mdiag >= 3) & (mdiag <= SUB_MAX), mdiag - np.uint8(1), np.uint8(0))

        # Pick slot with highest hi
        sub_pick_cw = (hi_cw >= 2) & (hi_cw >= hi_ccw) & (hi_cw >= hi_dg)
        sub_pick_ccw = (~sub_pick_cw) & (hi_ccw >= 2) & (hi_ccw >= hi_dg)
        sub_pick_dg = (~sub_pick_cw) & (~sub_pick_ccw) & (hi_dg >= 2)
        has_sub_hi = sub_pick_cw | sub_pick_ccw | sub_pick_dg
        sub_hi = np.where(sub_pick_cw, hi_cw, np.where(sub_pick_ccw, hi_ccw, hi_dg))

        # Find best lo in 0..hi-2 minimizing Hamming distance d(K, LOCK_CAT[hi, lo])
        best_d_cat = np.full_like(ms, 8)
        best_lo_cat = np.zeros_like(ms)
        for hi_v, lo_v in CAT_CHANNELS:
            match_hi = sub_hi == hi_v
            if np.any(match_hi):
                d_ch = POPCOUNT8[key_k ^ np.uint8(lock_cat_t[hi_v, lo_v])]
                better = match_hi & (d_ch < best_d_cat)
                best_d_cat = np.where(better, d_ch, best_d_cat)
                best_lo_cat = np.where(better, np.uint8(lo_v), best_lo_cat)

        p_cat = _cat_prob_from_dist(best_d_cat, is_bonded_cat, allow_d2=False)
        # Anti-shadowing (v2.1): if energy < 4, prioritize CAT first; if energy >= 4, check POLY/LIG first!
        fire_cat_early = can_act & (~acted) & has_sub_hi & (es < np.uint8(4)) & (u_cat < p_cat)
        if np.any(fire_cat_early):
            delta_e = np.where(fire_cat_early, (sub_hi - best_lo_cat - np.uint8(1)), np.uint8(0))
            es = np.where(fire_cat_early, np.minimum(E_MAX, es.astype(np.int16) + delta_e).astype(np.uint8), es)
            new_sub_m = (best_lo_cat + np.uint8(SUB_MIN)).astype(np.uint8)
            mcw = np.where(fire_cat_early & sub_pick_cw, new_sub_m, mcw)
            mccw = np.where(fire_cat_early & sub_pick_ccw, new_sub_m, mccw)
            mdiag = np.where(fire_cat_early & sub_pick_dg, new_sub_m, mdiag)
            acted = acted | fire_cat_early
            if stats is not None:
                stats["flux_cat"] = stats.get("flux_cat", 0) + int(np.sum(fire_cat_early))

        # ---- Reaction 2: Template Synthesis (LOCK_POLY, STRICT bonds[C] != 0, d<=2 gradient) ----
        d_poly = POPCOUNT8[key_k ^ lock_poly_t]
        p_poly = np.where(
            d_poly == 0, np.float32(1.0),
            np.where(d_poly == 1, np.float32(0.25), np.where(d_poly == 2, np.float32(0.04), np.float32(0.0))),
        )

        # Mature residues (matter >= 8 and nascent == 0)
        s_mat = is_mon_s & ((mes & META_NASCENT_BIT) == 0)
        cw_mat = (mcw >= MON_MIN) & ((mecw & META_NASCENT_BIT) == 0)
        ccw_mat = (mccw >= MON_MIN) & ((meccw & META_NASCENT_BIT) == 0)
        dg_mat = (mdiag >= MON_MIN) & ((mediag & META_NASCENT_BIT) == 0)

        cw_bmat = cw_mat & (bcw != 0)
        ccw_bmat = ccw_mat & (bccw != 0)
        dg_bmat = dg_mat & (bdiag != 0)

        is_sub_cw = (mcw >= SUB_MIN) & (mcw <= SUB_MAX)
        is_sub_ccw = (mccw >= SUB_MIN) & (mccw <= SUB_MAX)
        is_sub_dg = (mdiag >= SUB_MIN) & (mdiag <= SUB_MAX)

        # Priority 1: bonded T != C; Priority 2: T == C; Priority 3: any mature orthogonal residue
        p1_dg = is_sub_dg & (cw_bmat | ccw_bmat)
        p1_cw = is_sub_cw & dg_bmat
        p1_ccw = is_sub_ccw & dg_bmat
        p2_cw = is_sub_cw & s_mat
        p2_ccw = is_sub_ccw & s_mat
        p3_dg = is_sub_dg & (cw_mat | ccw_mat)
        p3_cw = is_sub_cw & dg_mat
        p3_ccw = is_sub_ccw & dg_mat

        sel_dg1 = p1_dg
        sel_cw1 = (~sel_dg1) & p1_cw
        sel_ccw1 = (~sel_dg1) & (~sel_cw1) & p1_ccw
        sel_cw2 = (~sel_dg1) & (~sel_cw1) & (~sel_ccw1) & p2_cw
        sel_ccw2 = (~sel_dg1) & (~sel_cw1) & (~sel_ccw1) & (~sel_cw2) & p2_ccw
        sel_dg3 = (~sel_dg1) & (~sel_cw1) & (~sel_ccw1) & (~sel_cw2) & (~sel_ccw2) & p3_dg
        sel_cw3 = (~sel_dg1) & (~sel_cw1) & (~sel_ccw1) & (~sel_cw2) & (~sel_ccw2) & (~sel_dg3) & p3_cw
        sel_ccw3 = (~sel_dg1) & (~sel_cw1) & (~sel_ccw1) & (~sel_cw2) & (~sel_ccw2) & (~sel_dg3) & (~sel_cw3) & p3_ccw

        sel_dg = sel_dg1 | sel_dg3
        sel_cw = sel_cw1 | sel_cw2 | sel_cw3
        sel_ccw = sel_ccw1 | sel_ccw2 | sel_ccw3
        has_poly_pair = sel_dg | sel_cw | sel_ccw

        sub_k = np.where(
            sel_dg, mdiag - np.uint8(1),
            np.where(sel_cw, mcw - np.uint8(1), np.where(sel_ccw, mccw - np.uint8(1), np.uint8(0))),
        )
        cost_poly = np.maximum(np.uint8(1), np.where(sub_k < 5, np.uint8(5) - sub_k, np.uint8(1)))

        fire_poly = is_bonded_cat & (~acted) & has_poly_pair & (es >= cost_poly) & (u_poly < p_poly)
        if np.any(fire_poly):
            # Determine template T and pair_dir
            dg_use_cw = np.where(
                sel_dg1,
                cw_bmat & ((~ccw_bmat) | ((r_partner & np.uint32(2)) == 0)),
                cw_mat & ((~ccw_mat) | ((r_partner & np.uint32(2)) == 0)),
            )
            tmpl_m = np.where(
                sel_dg, np.where(dg_use_cw, mcw, mccw),
                np.where(sel_cw1 | sel_cw3, mdiag,
                np.where(sel_ccw1 | sel_ccw3, mdiag, ms)),
            )
            pdir_val = np.where(
                sel_dg, np.where(dg_use_cw, (s & 3).astype(np.uint8), ((s + 3) & 3).astype(np.uint8)),
                np.where(sel_cw1 | sel_cw3, ccw_dir,
                np.where(sel_ccw1 | sel_ccw3, cw_dir,
                np.where(sel_cw2, ((s + 3) & 3).astype(np.uint8), (s & 3).astype(np.uint8)))),
            )
            err_m = ((r_err_type % np.uint32(8)) + np.uint32(MON_MIN)).astype(np.uint8)
            prod_m = np.where(u_err < p_copy_err, err_m, tmpl_m)
            nasc_me = (META_NASCENT_BIT | (pdir_val << np.uint8(5))).astype(np.uint8)

            es = np.where(fire_poly, es - cost_poly, es)
            mcw = np.where(fire_poly & sel_cw, prod_m, mcw)
            ecw = np.where(fire_poly & sel_cw, np.uint8(0), ecw)
            mecw = np.where(fire_poly & sel_cw, nasc_me, mecw)
            mccw = np.where(fire_poly & sel_ccw, prod_m, mccw)
            eccw = np.where(fire_poly & sel_ccw, np.uint8(0), eccw)
            meccw = np.where(fire_poly & sel_ccw, nasc_me, meccw)
            mdiag = np.where(fire_poly & sel_dg, prod_m, mdiag)
            ediag = np.where(fire_poly & sel_dg, np.uint8(0), ediag)
            mediag = np.where(fire_poly & sel_dg, nasc_me, mediag)
            if has_iso:
                tmpl_iso = np.where(
                    sel_dg, np.where(dg_use_cw, isocw, isoccw),
                    np.where(sel_cw1 | sel_cw3, isodiag,
                    np.where(sel_ccw1 | sel_ccw3, isodiag, isos)),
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

        # ---- Reaction 3: Strictly Segregated Ligation (LOCK_LIG, E_bond=3, d<=2 gradient for bonded) ----
        d_lig = POPCOUNT8[key_k ^ lock_lig_t]
        p_lig = _cat_prob_from_dist(d_lig, is_bonded_cat, allow_d2=True)

        n_int_bonds = (
            bonded_cw.astype(np.uint8)
            + bonded_ccw.astype(np.uint8)
            + ((bcw & cw_diag_bit_cw) != 0).astype(np.uint8)
            + ((bccw & ccw_diag_bit_ccw) != 0).astype(np.uint8)
        )
        act_lig = can_act & (~acted) & (es >= E_BOND) & (n_int_bonds < 3) & (u_lig < p_lig)

        if np.any(act_lig):
            val_s = POPCOUNT4[bs] < V_MAX[ms]
            val_cw = POPCOUNT4[bcw] < V_MAX[mcw]
            val_ccw = POPCOUNT4[bccw] < V_MAX[mccw]
            val_dg = POPCOUNT4[bdiag] < V_MAX[mdiag]

            n_s = (mes & META_NASCENT_BIT) != 0; p_s = (mes >> np.uint8(5)) & np.uint8(3)
            n_cw = (mecw & META_NASCENT_BIT) != 0; p_cw = (mecw >> np.uint8(5)) & np.uint8(3)
            n_ccw = (meccw & META_NASCENT_BIT) != 0; p_ccw = (meccw >> np.uint8(5)) & np.uint8(3)
            n_dg = (mediag & META_NASCENT_BIT) != 0; p_dg = (mediag >> np.uint8(5)) & np.uint8(3)

            d_cd = ccw_dir; d_dc = (s & 3).astype(np.uint8)
            d_kd = cw_dir; d_dk = ((s + 3) & 3).astype(np.uint8)
            d_sc = cw_dir; d_cs = ((s + 3) & 3).astype(np.uint8)
            d_sk = ccw_dir; d_ks = (s & 3).astype(np.uint8)

            # Base valid + Anti-Crosslink
            ok_cd = act_lig & (mcw >= MON_MIN) & (mdiag >= MON_MIN) & ((bcw & cw_diag_bit_cw) == 0) & val_cw & val_dg & (~((n_cw & (p_cw == d_cd)) | (n_dg & (p_dg == d_dc))))
            ok_kd = act_lig & (mccw >= MON_MIN) & (mdiag >= MON_MIN) & ((bccw & ccw_diag_bit_ccw) == 0) & val_ccw & val_dg & (~((n_ccw & (p_ccw == d_kd)) | (n_dg & (p_dg == d_dk))))
            ok_sc = act_lig & (mcw >= MON_MIN) & (~bonded_cw) & val_s & val_cw & (~((n_s & (p_s == d_sc)) | (n_cw & (p_cw == d_cs))))
            ok_sk = act_lig & (mccw >= MON_MIN) & (~bonded_ccw) & val_s & val_ccw & (~((n_s & (p_s == d_sk)) | (n_ccw & (p_ccw == d_ks))))

            def _is_tpair(na, pa, ba, nb, pb, bb, dab):
                perp_a = (pa & np.uint8(1)) != (dab & np.uint8(1))
                perp_b = (pb & np.uint8(1)) != (dab & np.uint8(1))
                return (
                    (na & nb & (pa == pb) & perp_a)
                    | (na & (~nb) & perp_a & (bb != 0))
                    | (nb & (~na) & perp_b & (ba != 0))
                )

            # Priority 1: Templated nascent daughter ligation
            t_cd = ok_cd & _is_tpair(n_cw, p_cw, bcw, n_dg, p_dg, bdiag, d_cd)
            t_kd = ok_kd & _is_tpair(n_ccw, p_ccw, bccw, n_dg, p_dg, bdiag, d_kd)
            t_sc = ok_sc & _is_tpair(n_s, p_s, bs, n_cw, p_cw, bcw, d_sc)
            t_sk = ok_sk & _is_tpair(n_s, p_s, bs, n_ccw, p_ccw, bccw, d_sk)

            p1_cd = t_cd
            p1_kd = (~p1_cd) & t_kd
            p1_sc = (~p1_cd) & (~p1_kd) & t_sc
            p1_sk = (~p1_cd) & (~p1_kd) & (~p1_sc) & t_sk
            has_p1 = p1_cd | p1_kd | p1_sc | p1_sk

            # Priority 2: STRICTLY mature-only general ligation (BOTH nascent == 0!)
            # Bonded catalysts use p_lig_gen_mult; unbonded prebiotic catalysts follow prebio_lig_mode:
            #   0: 1.0x for all pairs (exact v2.1)
            #   1: 1.0x for dimers (degA==0 & degB==0), p_lig_gen_mult for chain extension
            #   2: 1.0x for dimers ONLY, 0.0 for chain extension
            lgm = np.float32(params.p_lig_gen_mult)
            pmode = int(params.prebio_lig_mode)
            if pmode == 0:
                gen_mult = np.where(is_bonded_cat, lgm, np.float32(1.0))
                g_cd = ok_cd & (u_lig < (p_lig * gen_mult)) & (~n_cw) & (~n_dg)
                g_kd = ok_kd & (u_lig < (p_lig * gen_mult)) & (~n_ccw) & (~n_dg)
                g_sc = ok_sc & (u_lig < (p_lig * gen_mult)) & (~n_s) & (~n_cw)
                g_sk = ok_sk & (u_lig < (p_lig * gen_mult)) & (~n_s) & (~n_ccw)
            else:
                ext_mult = lgm if pmode == 1 else np.float32(0.0)
                m_cd = np.where(is_bonded_cat, lgm, np.where((bcw == 0) & (bdiag == 0), np.float32(1.0), ext_mult))
                m_kd = np.where(is_bonded_cat, lgm, np.where((bccw == 0) & (bdiag == 0), np.float32(1.0), ext_mult))
                m_sc = np.where(is_bonded_cat, lgm, np.where((bs == 0) & (bcw == 0), np.float32(1.0), ext_mult))
                m_sk = np.where(is_bonded_cat, lgm, np.where((bs == 0) & (bccw == 0), np.float32(1.0), ext_mult))
                g_cd = ok_cd & (u_lig < (p_lig * m_cd)) & (~n_cw) & (~n_dg)
                g_kd = ok_kd & (u_lig < (p_lig * m_kd)) & (~n_ccw) & (~n_dg)
                g_sc = ok_sc & (u_lig < (p_lig * m_sc)) & (~n_s) & (~n_cw)
                g_sk = ok_sk & (u_lig < (p_lig * m_sk)) & (~n_s) & (~n_ccw)

            p2_cd = (~has_p1) & g_cd
            p2_kd = (~has_p1) & (~p2_cd) & g_kd
            p2_sc = (~has_p1) & (~p2_cd) & (~p2_kd) & g_sc
            p2_sk = (~has_p1) & (~p2_cd) & (~p2_kd) & (~p2_sc) & g_sk

            can_cd = p1_cd | p2_cd
            can_kd = p1_kd | p2_kd
            can_sc = p1_sc | p2_sc
            can_sk = p1_sk | p2_sk
            fire_lig = can_cd | can_kd | can_sc | can_sk

            es = np.where(fire_lig, es - np.uint8(E_BOND), es)
            bcw = np.where(can_cd, bcw | cw_diag_bit_cw, bcw)
            bdiag = np.where(can_cd, bdiag | cw_diag_bit_diag, bdiag)
            bccw = np.where(can_kd, bccw | ccw_diag_bit_ccw, bccw)
            bdiag = np.where(can_kd, bdiag | ccw_diag_bit_diag, bdiag)
            bs = np.where(can_sc, bs | cw_self_bit, bs)
            bcw = np.where(can_sc, bcw | cw_nbr_bit, bcw)
            bs = np.where(can_sk, bs | ccw_self_bit, bs)
            bccw = np.where(can_sk, bccw | ccw_nbr_bit, bccw)
            acted = acted | fire_lig
            if stats is not None:
                has_p2 = p2_cd | p2_kd | p2_sc | p2_sk
                stats["flux_lig_tmpl"] = stats.get("flux_lig_tmpl", 0) + int(np.sum(has_p1))
                stats["flux_lig_tmpl_d0"] = stats.get("flux_lig_tmpl_d0", 0) + int(np.sum(has_p1 & (d_lig == 0)))
                stats["flux_lig_tmpl_d1"] = stats.get("flux_lig_tmpl_d1", 0) + int(np.sum(has_p1 & (d_lig == 1)))
                stats["flux_lig_tmpl_d2"] = stats.get("flux_lig_tmpl_d2", 0) + int(np.sum(has_p1 & (d_lig == 2)))
                stats["flux_lig_gen"] = stats.get("flux_lig_gen", 0) + int(np.sum(has_p2))
                stats["flux_lig_gen_prebio"] = stats.get("flux_lig_gen_prebio", 0) + int(np.sum(has_p2 & (~is_bonded_cat)))
                stats["flux_lig_gen_bonded"] = stats.get("flux_lig_gen_bonded", 0) + int(np.sum(has_p2 & is_bonded_cat))
                stats["flux_lig_gen_d0"] = stats.get("flux_lig_gen_d0", 0) + int(np.sum(has_p2 & (d_lig == 0)))
                stats["flux_lig_gen_d1"] = stats.get("flux_lig_gen_d1", 0) + int(np.sum(has_p2 & (d_lig == 1)))
                stats["flux_lig_gen_d2"] = stats.get("flux_lig_gen_d2", 0) + int(np.sum(has_p2 & (d_lig == 2)))

        # ---- Reaction 1b (Anti-shadowing): Syntrophic Catabolism for charged catalysts (es >= 4) ----
        fire_cat_late = can_act & (~acted) & has_sub_hi & (es >= np.uint8(4)) & (es < E_MAX) & (u_cat < p_cat)
        if np.any(fire_cat_late):
            delta_e = np.where(fire_cat_late, (sub_hi - best_lo_cat - np.uint8(1)), np.uint8(0))
            es = np.where(fire_cat_late, np.minimum(E_MAX, es.astype(np.int16) + delta_e).astype(np.uint8), es)
            new_sub_m = (best_lo_cat + np.uint8(SUB_MIN)).astype(np.uint8)
            mcw = np.where(fire_cat_late & sub_pick_cw, new_sub_m, mcw)
            mccw = np.where(fire_cat_late & sub_pick_ccw, new_sub_m, mccw)
            mdiag = np.where(fire_cat_late & sub_pick_dg, new_sub_m, mdiag)
            acted = acted | fire_cat_late
            if stats is not None:
                stats["flux_cat"] = stats.get("flux_cat", 0) + int(np.sum(fire_cat_late))

        # ---- Reaction 4a: Lock-and-Key Foreign Bond Proteolysis (STRICT d == 0, 0.3x H-H armor, cost 1 E) ----
        can_prot = (not params.disable_predation) & is_bonded_cat & (~acted) & (es >= 1)
        has_e_cd = (bcw & cw_diag_bit_cw) != 0
        has_e_kd = (bccw & ccw_diag_bit_ccw) != 0
        if (not params.disable_predation) and np.any(can_prot & (has_e_cd | has_e_kd)):
            r_cw = np.where(mcw >= MON_MIN, mcw - np.uint8(MON_MIN), np.uint8(0))
            r_ccw = np.where(mccw >= MON_MIN, mccw - np.uint8(MON_MIN), np.uint8(0))
            r_dg = np.where(mdiag >= MON_MIN, mdiag - np.uint8(MON_MIN), np.uint8(0))

            d_bcd = POPCOUNT8[key_k ^ lock_bond_t[r_cw, r_dg]]
            d_bkd = POPCOUNT8[key_k ^ lock_bond_t[r_ccw, r_dg]]

            hh_cd = (IS_HYDRO[mcw] != 0) & (IS_HYDRO[mdiag] != 0)
            hh_kd = (IS_HYDRO[mccw] != 0) & (IS_HYDRO[mdiag] != 0)

            p_bcd = np.where(d_bcd == 0, np.where(hh_cd, np.float32(0.3), np.float32(1.0)), np.float32(0.0))
            p_bkd = np.where(d_bkd == 0, np.where(hh_kd, np.float32(0.3), np.float32(1.0)), np.float32(0.0))

            cl_cd = can_prot & has_e_cd & (u_prot < p_bcd)
            cl_kd = can_prot & (~cl_cd) & has_e_kd & (u_prot < p_bkd)
            fire_prot = cl_cd | cl_kd

            es = np.where(fire_prot, es - np.uint8(1), es)
            bcw = np.where(cl_cd, bcw & (~cw_diag_bit_cw), bcw)
            bdiag = np.where(cl_cd, bdiag & (~cw_diag_bit_diag), bdiag)
            bccw = np.where(cl_kd, bccw & (~ccw_diag_bit_ccw), bccw)
            bdiag = np.where(cl_kd, bdiag & (~ccw_diag_bit_diag), bdiag)
            acted = acted | fire_prot
            if stats is not None:
                stats["flux_cleave_bond"] = stats.get("flux_cleave_bond", 0) + int(np.sum(fire_prot))

        # ---- Reaction 4b: Lock-and-Key Unbonded Monomer Lysis (STRICT d == 0, 0.3x H armor, +3 E) ----
        can_lyse = (not params.disable_predation) & is_bonded_cat & (~acted)
        ub_cw = (mcw >= MON_MIN) & (bcw == 0)
        ub_ccw = (mccw >= MON_MIN) & (bccw == 0)
        if (not params.disable_predation) and np.any(can_lyse & (ub_cw | ub_ccw)):
            r_cw = np.where(mcw >= MON_MIN, mcw - np.uint8(MON_MIN), np.uint8(0))
            r_ccw = np.where(mccw >= MON_MIN, mccw - np.uint8(MON_MIN), np.uint8(0))

            d_lcw = POPCOUNT8[key_k ^ lock_lyse_t[r_cw]]
            d_lccw = POPCOUNT8[key_k ^ lock_lyse_t[r_ccw]]

            p_lcw = np.where(d_lcw == 0, np.where(IS_HYDRO[mcw] != 0, np.float32(0.3), np.float32(1.0)), np.float32(0.0))
            p_lccw = np.where(d_lccw == 0, np.where(IS_HYDRO[mccw] != 0, np.float32(0.3), np.float32(1.0)), np.float32(0.0))

            ly_cw = can_lyse & ub_cw & (u_lyse < p_lcw)
            ly_ccw = can_lyse & (~ly_cw) & ub_ccw & (u_lyse < p_lccw)
            fire_lyse = ly_cw | ly_ccw

            es = np.where(fire_lyse, np.minimum(E_MAX, es.astype(np.int16) + 3).astype(np.uint8), es)
            mcw = np.where(ly_cw, np.uint8(SUB_MIN), mcw)
            ecw = np.where(ly_cw, np.uint8(0), ecw)
            mecw = np.where(ly_cw, np.uint8(0), mecw)
            mccw = np.where(ly_ccw, np.uint8(SUB_MIN), mccw)
            eccw = np.where(ly_ccw, np.uint8(0), eccw)
            meccw = np.where(ly_ccw, np.uint8(0), meccw)
            if has_iso:
                isocw = np.where(ly_cw, np.uint8(0), isocw)
                isoccw = np.where(ly_ccw, np.uint8(0), isoccw)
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
            u_slot = (rot + k) & 3
            v_slot = (u_slot + 1) & 3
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
            _scatter(m, s, np.where(do_dec, np.uint8(SUB_MIN), ms))
            _scatter(en, s, np.where(do_dec, np.uint8(0), es))
            _scatter(me, s, np.where(do_dec, np.uint8(0), mes))
            if has_iso:
                isos = _gather(iso, s)
                _scatter(iso, s, np.where(do_dec, np.uint8(0), isos))

    # Sub-phase 3b: H-bond check & thermal unzipping
    p_uz = np.float32(params.p_unzip)
    for k in range(4):
        s = (rot + k) & 3
        cw = (s + 1) & 3; ccw = (s + 3) & 3
        cw_dir = ((s + 1) & 3).astype(np.uint8)
        ccw_dir = ((s + 2) & 3).astype(np.uint8)
        u_uz = rng.next_f32()
        mes = _gather(me, s)
        is_nasc = (mes & META_NASCENT_BIT) != 0
        pdir = (mes >> np.uint8(5)) & np.uint8(3)
        mcw = _gather(m, cw); mccw = _gather(m, ccw)
        tmpl_gone = ((pdir == cw_dir) & (mcw < MON_MIN)) | ((pdir == ccw_dir) & (mccw < MON_MIN))
        do_uz = is_nasc & (tmpl_gone | (u_uz < p_uz))
        _scatter(me, s, np.where(do_uz, mes & META_LOW_MASK, mes))

    # ------------------------------------------------------------------
    # Sub-phase 4a: Covalent Energy Conduction & Prebiotic Collisional Cap (dPhi = 0)
    # ------------------------------------------------------------------
    has_bonded_h = np.any((IS_HYDRO[m] != 0) & (bo != 0), axis=0)
    for k in range(4):
        u_slot = (rot + k) & 3
        v_slot = (u_slot + 1) & 3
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

        # Weak prebiotic collisional transfer between unbonded monomers (strictly capped at e_dst <= 3, dPhi=0)
        both_ub_mon = (~is_b) & (bu == 0) & (bv == 0) & (mu >= MON_MIN) & (mv >= MON_MIN) & (~has_bonded_h)
        c_uv = both_ub_mon & (eu_n >= 4) & (ev_n < 3)
        c_vu = both_ub_mon & (~c_uv) & (ev_n >= 4) & (eu_n < 3)
        tx_uv = np.minimum(np.where(ev_n < 3, np.uint8(3) - ev_n, np.uint8(0)), np.where(eu_n >= 4, eu_n - np.uint8(1), np.uint8(0)))
        tx_vu = np.minimum(np.where(eu_n < 3, np.uint8(3) - eu_n, np.uint8(0)), np.where(ev_n >= 4, ev_n - np.uint8(1), np.uint8(0)))
        eu_n = np.where(c_uv, eu_n - tx_uv, np.where(c_vu, eu_n + tx_vu, eu_n))
        ev_n = np.where(c_uv, ev_n + tx_uv, np.where(c_vu, ev_n - tx_vu, ev_n))

        _scatter(en, u_slot, eu_n)
        _scatter(en, v_slot, ev_n)

    # ------------------------------------------------------------------
    # Sub-phase 4b: Orthogonal Passive Diffusion (hydro_barrier, affinity_bias, nascent retention)
    # ------------------------------------------------------------------
    axis = (rng.next_u32() & np.uint32(1)).astype(np.int64)
    p_diff_eff = np.where(has_bonded_h, np.float32(params.p_diff * params.hydro_barrier), np.float32(params.p_diff))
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
        u_other = (v_slot + 2) & 3
        v_other = (u_slot + 2) & 3
        wu = _gather(poly_w, u_other); wv = _gather(poly_w, v_other)
        moving_away = ((mu > 0) & (mv == 0) & (wu > wv)) | ((mv > 0) & (mu == 0) & (wv > wu))
        p_sw = np.where(moving_away, p_diff_eff * aff_suppress, p_diff_eff)
        is_nasc_pair = ((meu & META_NASCENT_BIT) != 0) | ((mev & META_NASCENT_BIT) != 0)
        p_sw = np.where(is_nasc_pair, p_sw * np.float32(0.05), p_sw)
        do_sw = eligible & (u_sw < p_sw)

        _scatter(m, u_slot, np.where(do_sw, mv, mu))
        _scatter(m, v_slot, np.where(do_sw, mu, mv))
        _scatter(en, u_slot, np.where(do_sw, ev, eu))
        _scatter(en, v_slot, np.where(do_sw, eu, ev))
        _scatter(me, u_slot, np.where(do_sw, mev & META_LOW_MASK, meu))
        _scatter(me, v_slot, np.where(do_sw, meu & META_LOW_MASK, mev))
        if has_iso:
            iu = _gather(iso, u_slot); iv = _gather(iso, v_slot)
            _scatter(iso, u_slot, np.where(do_sw, iv, iu))
            _scatter(iso, v_slot, np.where(do_sw, iu, iv))

    # ------------------------------------------------------------------
    # Sub-phase 4c: Polymer Thermal Mobility (Degree-1 Pivot & Degree-2 Kink Flip)
    # ------------------------------------------------------------------
    p_poly_base = np.float32(min(0.5, params.p_poly_move_scale * params.temperature))
    if p_poly_base > 0.0:
        moved = np.zeros((b_size, bh, bw), dtype=bool)
        for k in range(4):
            u_slot = (rot + k) & 3
            cw_slot = (u_slot + 1) & 3
            v_slot = (u_slot + 2) & 3
            ccw_slot = (u_slot + 3) & 3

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
            p_pm = np.where(IS_HYDRO[mu] != 0, p_poly_base * hydro_bar, p_poly_base)
            do_move = (~moved) & (mv == VACUUM) & (is_piv_cw | is_piv_ccw | is_kink) & (u_pm < p_pm)

            do_piv_cw = do_move & is_piv_cw
            do_piv_ccw = do_move & is_piv_ccw
            do_kink = do_move & is_kink

            bu_n = np.where(do_move, np.uint8(0), bu)
            bv_n = np.where(do_piv_cw, cw_diag_bit_diag, bv)
            bv_n = np.where(do_piv_ccw, ccw_diag_bit_diag, bv_n)
            bv_n = np.where(do_kink, cw_diag_bit_diag | ccw_diag_bit_diag, bv_n)
            bcw_n = np.where(do_piv_cw | do_kink, (bcw & (~cw_nbr_bit)) | cw_diag_bit_cw, bcw)
            bccw_n = np.where(do_piv_ccw | do_kink, (bccw & (~ccw_nbr_bit)) | ccw_diag_bit_ccw, bccw)

            _scatter(m, u_slot, np.where(do_move, mv, mu))
            _scatter(m, v_slot, np.where(do_move, mu, mv))
            _scatter(en, u_slot, np.where(do_move, ev, eu))
            _scatter(en, v_slot, np.where(do_move, eu, ev))
            _scatter(me, u_slot, np.where(do_move, mev & META_LOW_MASK, meu))
            _scatter(me, v_slot, np.where(do_move, meu & META_LOW_MASK, mev))
            _scatter(bo, u_slot, bu_n); _scatter(bo, v_slot, bv_n)
            _scatter(bo, cw_slot, bcw_n); _scatter(bo, ccw_slot, bccw_n)
            if has_iso:
                iu = _gather(iso, u_slot); iv = _gather(iso, v_slot)
                _scatter(iso, u_slot, np.where(do_move, iv, iu))
                _scatter(iso, v_slot, np.where(do_move, iu, iv))
            moved = moved | do_move

    state.matter = _unpack_blocks(m, oy, ox)
    state.bonds = _unpack_blocks(bo, oy, ox)
    state.energy = _unpack_blocks(en, oy, ox)
    state.meta = _unpack_blocks(me, oy, ox)
    if has_iso:
        state.iso_tag = _unpack_blocks(iso, oy, ox)
    state.step += 1
    return state
