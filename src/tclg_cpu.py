"""Reference CPU implementation (NumPy) of Thermo-Catalytic Lattice Gas (TCLG) v1.0.

Strictly adheres to spec/physics.md:
- Uniform (B, H, W) uint8 state tensors: matter, bonds, energy, meta.
- Strict mass conservation, strict bond symmetry, strict thermodynamics, strict 2x2 Margolus locality.
- Deterministic stateless counter-based PRNG (hash32) for exact CPU/GPU reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

# Matter type IDs (0..15)
VACUUM = 0
RAW_NUTRIENT = 1
MEMB = 2
ANCHOR = 3
HARV = 4
WIRE = 5
STORE = 6
SYNTH = 7
BOND = 8
CLEAVE = 9
PUMP_M = 10
PUMP_E = 11
IF_EQ = 12
SPLIT_E = 13
TURN = 14
GATE = 15

NUM_MONOMER_TYPES = 14  # IDs 2..15

# Bond bitmasks
BOND_N = 1
BOND_E = 2
BOND_S = 4
BOND_W = 8

E_MAX = 15
E_MAX_STD = 6
E_MAX_STORE = 15

# Meta bitmasks (v1.4 H-Bond Registry)
META_LOW_MASK = np.uint8(0x0F)    # dir (0..1) | flag (2..3)
META_NASCENT_BIT = np.uint8(0x10) # bit 4
META_HBOND_MASK = np.uint8(0x70)  # nascent (4) | pair_dir (5..6)

# Margolus 2x2 offsets cycling over t % 4
MARGOLUS_OFFSETS = ((0, 0), (1, 1), (1, 0), (0, 1))

# Lookup tables
POPCOUNT4 = np.array(
    [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4], dtype=np.uint8
)
V_MAX = np.array(
    [0, 0, 2, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 2], dtype=np.uint8
)
E_MAX_TABLE = np.array(
    [6, 6, 6, 6, 6, 6, 15, 6, 6, 6, 6, 6, 6, 6, 6, 6], dtype=np.uint8
)
# Zero-Cheat Decay Audit (v1.3): ALL 14 functional monomers decay at exactly 1.0x
DECAY_MULT = np.array(
    [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    dtype=np.float32,
)


@dataclass(frozen=True)
class PhysicsParams:
    """Physical constants for TCLG v1.3 (see spec/physics.md)."""

    temperature: float = 0.02
    energy_inflow: float = 0.25
    bg_inflow_ratio: float = 0.0
    p_diss: float = 0.04
    p_abiotic: float = 0.002
    p_diff: float = 0.5
    p_poly_move_scale: float = 8.0
    memb_barrier: float = 0.05
    memb_decay_factor: float = 1.0
    day_period: int = 0
    light_width_frac: float = 0.30
    n_light_bands: int = 1
    light_drift_period: int = 0
    template_mode: int = 0
    p_unzip: float = 0.02
    affinity_bias: float = 0.4
    e_synth: int = 4
    e_bond: int = 3
    e_cleave: int = 2
    e_cleave_ret: int = 1
    e_pump_m: int = 2
    e_pump_e: int = 1
    e_ctrl: int = 1

    def __post_init__(self) -> None:
        if self.e_bond + self.e_cleave - self.e_cleave_ret <= 0:
            raise ValueError(
                "Thermodynamic violation: E_bond + E_cleave - E_cleave_ret must be > 0"
            )
        if not (0.0 <= self.affinity_bias <= 1.0):
            raise ValueError("affinity_bias must be in [0.0, 1.0]")
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0.0")


@dataclass
class LatticeState:
    """Batch of B independent (H, W) toroidal lattices."""

    matter: np.ndarray  # (B, H, W) uint8
    bonds: np.ndarray   # (B, H, W) uint8
    energy: np.ndarray  # (B, H, W) uint8
    meta: np.ndarray    # (B, H, W) uint8
    e_field: np.ndarray # (H, W) float32 in [0, 1]
    step: int = 0


def make_hydrothermal_field(height: int, width: int) -> np.ndarray:
    """Create a spatially inhomogeneous background energy field in [0, 1].

    Produces a smooth hydrothermal band along the y-axis with localized peaks
    so parts of the lattice are energy-rich and parts are energy-poor.
    """
    yy = np.linspace(0.0, 2.0 * np.pi, height, endpoint=False, dtype=np.float32)
    xx = np.linspace(0.0, 2.0 * np.pi, width, endpoint=False, dtype=np.float32)
    gy, gx = np.meshgrid(yy, xx, indexing="ij")
    # Concentrated hydrothermal zone: sharp positive band + mild modulation
    band = np.maximum(0.0, np.cos(gy)) ** 2
    mod = 0.7 + 0.3 * np.cos(gx)
    field = np.clip(band * mod, 0.0, 1.0).astype(np.float32)
    return field


def make_photic_band_field(height: int, width: int, light_width_frac: float = 0.50) -> np.ndarray:
    """Create a crisp horizontal photic band of width light_width_frac * height (E=1.0) + dark ocean (E=0.0)."""
    lit_h = max(2, min(height, int(round(height * light_width_frac))))
    field = np.zeros((height, width), dtype=np.float32)
    field[:lit_h, :] = 1.0
    return field


def make_photic_bands_field(
    height: int,
    width: int,
    light_width_frac: float = 0.30,
    n_light_bands: int = 1,
) -> np.ndarray:
    """Create n_light_bands periodic vertical light bands along x with total lit area light_width_frac."""
    n_bands = max(1, int(n_light_bands))
    period_x = max(2, width // n_bands)
    band_w = max(2, min(period_x, int(round(width * light_width_frac / n_bands))))
    field = np.zeros((height, width), dtype=np.float32)
    xs = np.arange(width)
    lit_cols = (xs % period_x) < band_w
    field[:, lit_cols] = 1.0
    return field


def make_zone_map(e_field_2d: np.ndarray, twilight_width: int = 8) -> np.ndarray:
    """Classify each cell of a 2D photic field into 0=LIGHT, 1=TWILIGHT (1..twilight_width from light), 2=DARK."""
    h, w = e_field_2d.shape
    lit = e_field_2d > 0.0
    zone = np.full((h, w), 2, dtype=np.uint8)
    zone[lit] = 0
    cur = lit.copy()
    for _ in range(twilight_width):
        nxt = cur | np.roll(cur, 1, 0) | np.roll(cur, -1, 0) | np.roll(cur, 1, 1) | np.roll(cur, -1, 1)
        zone[nxt & (zone == 2)] = 1
        cur = nxt
    return zone


def _hash32(x: np.ndarray) -> np.ndarray:
    """MurmurHash3 32-bit finalizer (vectorized uint32)."""
    x = x.astype(np.uint32, copy=False)
    x = x ^ (x >> np.uint32(16))
    x = (x * np.uint32(0x7FEB352D)) & np.uint32(0xFFFFFFFF)
    x = x ^ (x >> np.uint32(15))
    x = (x * np.uint32(0x846CA68B)) & np.uint32(0xFFFFFFFF)
    x = x ^ (x >> np.uint32(16))
    return x


class _BlockPRNG:
    """Deterministic stateless-seeded per-block uint32 PRNG stream."""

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
        return (u.astype(np.float32)) * np.float32(1.0 / 16777216.0)


def init_lattice(
    batch: int,
    height: int,
    width: int,
    seed: int = 42,
    nutrient_density: float = 0.45,
    monomer_density: float = 0.05,
    e_field: np.ndarray | None = None,
) -> LatticeState:
    """Initialize a batch of random prebiotic lattices with ZERO initial bonds."""
    if height < 4 or width < 4 or (height % 2) != 0 or (width % 2) != 0:
        raise ValueError("height and width must be even integers >= 4")
    if nutrient_density + monomer_density > 1.0:
        raise ValueError("nutrient_density + monomer_density must be <= 1.0")

    rng = np.random.default_rng(seed)
    u = rng.random((batch, height, width), dtype=np.float32)

    matter = np.zeros((batch, height, width), dtype=np.uint8)
    matter[u < nutrient_density] = RAW_NUTRIENT
    monomer_mask = (u >= nutrient_density) & (u < nutrient_density + monomer_density)
    matter[monomer_mask] = rng.integers(
        2, 16, size=int(monomer_mask.sum()), dtype=np.uint8
    )

    bonds = np.zeros((batch, height, width), dtype=np.uint8)
    energy = np.zeros((batch, height, width), dtype=np.uint8)
    meta = np.zeros((batch, height, width), dtype=np.uint8)

    if e_field is None:
        e_field = make_hydrothermal_field(height, width)
    else:
        e_field = np.asarray(e_field, dtype=np.float32)
        if e_field.shape not in ((height, width), (batch, height, width)):
            raise ValueError(f"e_field shape must be {(height, width)} or {(batch, height, width)}")

    return LatticeState(
        matter=matter,
        bonds=bonds,
        energy=energy,
        meta=meta,
        e_field=e_field,
        step=0,
    )


def _pack_blocks(arr: np.ndarray, oy: int, ox: int) -> np.ndarray:
    """Extract 2x2 Margolus blocks into shape (4, B, BH, BW) clockwise [TL, TR, BR, BL]."""
    rolled = np.roll(arr, shift=(-oy, -ox), axis=(1, 2))
    b, h, w = rolled.shape
    v = rolled.reshape(b, h // 2, 2, w // 2, 2)
    out = np.empty((4, b, h // 2, w // 2), dtype=arr.dtype)
    out[0] = v[:, :, 0, :, 0]  # TL
    out[1] = v[:, :, 0, :, 1]  # TR
    out[2] = v[:, :, 1, :, 1]  # BR
    out[3] = v[:, :, 1, :, 0]  # BL
    return out


def _unpack_blocks(blocks: np.ndarray, oy: int, ox: int) -> np.ndarray:
    """Restore (4, B, BH, BW) clockwise blocks back into (B, H, W)."""
    _, b, bh, bw = blocks.shape
    v = np.empty((b, bh, 2, bw, 2), dtype=blocks.dtype)
    v[:, :, 0, :, 0] = blocks[0]
    v[:, :, 0, :, 1] = blocks[1]
    v[:, :, 1, :, 1] = blocks[2]
    v[:, :, 1, :, 0] = blocks[3]
    flat = v.reshape(b, bh * 2, bw * 2)
    return np.roll(flat, shift=(oy, ox), axis=(1, 2))


def _pack_field_blocks(field: np.ndarray, oy: int, ox: int) -> np.ndarray:
    """Extract 2x2 Margolus blocks of static (H, W) field into (4, 1, BH, BW)."""
    rolled = np.roll(field, shift=(-oy, -ox), axis=(0, 1))
    h, w = rolled.shape
    v = rolled.reshape(h // 2, 2, w // 2, 2)
    out = np.empty((4, 1, h // 2, w // 2), dtype=np.float32)
    out[0, 0] = v[:, 0, :, 0]
    out[1, 0] = v[:, 0, :, 1]
    out[2, 0] = v[:, 1, :, 1]
    out[3, 0] = v[:, 1, :, 0]
    return out


def _gather_slot(arr: np.ndarray, slot: np.ndarray) -> np.ndarray:
    """Gather arr[slot, b, by, bx] for arr of shape (4, B, BH, BW) and slot of shape (B, BH, BW)."""
    return np.take_along_axis(arr, slot[None, ...], axis=0)[0]


def _scatter_slot(arr: np.ndarray, slot: np.ndarray, val: np.ndarray) -> None:
    """Scatter val of shape (B, BH, BW) into arr[slot, b, by, bx] in-place."""
    np.put_along_axis(arr, slot[None, ...], val[None, ...], axis=0)


def step_lattice(
    state: LatticeState,
    params: PhysicsParams,
    seed: int = 0,
) -> LatticeState:
    """Advance the lattice state by exactly 1 Margolus 2x2 step (in-place on state tensors)."""
    t = state.step
    oy, ox = MARGOLUS_OFFSETS[t & 3]
    b_size, h, w = state.matter.shape
    bh, bw = h // 2, w // 2

    m = _pack_blocks(state.matter, oy, ox)
    bo = _pack_blocks(state.bonds, oy, ox)
    en = _pack_blocks(state.energy, oy, ox)
    me = _pack_blocks(state.meta, oy, ox)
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
    p_break_base = np.float32(min(1.0, params.temperature))
    p_decay_base = np.float32(min(1.0, 0.5 * params.temperature))
    p_copy_err = np.float32(min(0.25, 0.5 * params.temperature))
    is_day = (params.day_period == 0) or ((t % params.day_period) < (params.day_period // 2))
    inflow = np.float32(params.energy_inflow if is_day else 0.0)
    bg_ratio = np.float32(params.bg_inflow_ratio)
    p_diss = np.float32(params.p_diss)
    p_abiotic = np.float32(params.p_abiotic)
    memb_bar = np.float32(params.memb_barrier)
    memb_dec_fac = np.float32(params.memb_decay_factor)

    # ------------------------------------------------------------------
    # Sub-phase 1: Energy Harvesting, Passive Dissipation & Abiotic Seeding
    # ------------------------------------------------------------------
    for k in range(4):
        s = (rot + k) & 3
        ms = _gather_slot(m, s)
        es = _gather_slot(en, s)
        mes = _gather_slot(me, s)
        efs = _gather_slot(ef, s)

        u_harv = rng.next_f32()
        u_diss = rng.next_f32()
        u_abio = rng.next_f32()
        r_abio_type = rng.next_u32()

        if inflow > 0.0:
            emax_s = E_MAX_TABLE[ms]
            is_harv = ms == HARV
            is_other_matter = (ms >= RAW_NUTRIENT) & (~is_harv)

            p_h = np.minimum(np.float32(1.0), inflow * efs)
            gain_h = is_harv & (u_harv < p_h)
            es = np.where(gain_h, np.minimum(emax_s, es.astype(np.int16) + 2).astype(np.uint8), es)

            if params.bg_inflow_ratio > 0.0:
                p_bg = np.minimum(np.float32(1.0), inflow * bg_ratio * efs)
                gain_bg = is_other_matter & (u_harv < p_bg)
                es = np.where(gain_bg, np.minimum(emax_s, es.astype(np.int16) + 1).astype(np.uint8), es)

        # Passive dissipation (0.25x on STORE, 1.0x on all other types)
        p_d = np.where(ms == STORE, p_diss * np.float32(0.25), p_diss)
        lose_e = (es > 0) & (u_diss < p_d)
        es = np.where(lose_e, es - np.uint8(1), es)

        # Abiotic spontaneous monomer synthesis (strictly mass-conserving & energy-paid)
        if params.p_abiotic > 0.0:
            can_abio = (ms == RAW_NUTRIENT) & (es >= params.e_synth) & (u_abio < p_abiotic)
            new_type = ((r_abio_type % np.uint32(NUM_MONOMER_TYPES)) + np.uint32(2)).astype(np.uint8)
            ms = np.where(can_abio, new_type, ms)
            es = np.where(can_abio, es - np.uint8(params.e_synth), es)
            mes = np.where(can_abio, np.uint8(0), mes)

        _scatter_slot(m, s, ms)
        _scatter_slot(en, s, es)
        _scatter_slot(me, s, mes)

    # ------------------------------------------------------------------
    # Sub-phase 2: Conduction, Control & Catalysis (rotated slot order)
    # ------------------------------------------------------------------
    for k in range(4):
        s = (rot + k) & 3
        cw = (s + 1) & 3
        ccw = (s + 3) & 3
        diag = (s + 2) & 3

        # Directions and bond bits relative to slot s
        cw_dir = ((s + 1) & 3).astype(np.uint8)
        ccw_dir = ((s + 2) & 3).astype(np.uint8)
        cw_self_bit = (np.uint8(1) << cw_dir).astype(np.uint8)
        cw_nbr_bit = (np.uint8(1) << ((s + 3) & 3)).astype(np.uint8)
        ccw_self_bit = (np.uint8(1) << ccw_dir).astype(np.uint8)
        ccw_nbr_bit = (np.uint8(1) << (s & 3)).astype(np.uint8)

        # Gather all 4 slots in local frame (s, cw, diag, ccw)
        ms = _gather_slot(m, s)
        bs = _gather_slot(bo, s)
        es = _gather_slot(en, s)
        mes = _gather_slot(me, s)

        mcw = _gather_slot(m, cw)
        bcw = _gather_slot(bo, cw)
        ecw = _gather_slot(en, cw)
        mecw = _gather_slot(me, cw)

        mccw = _gather_slot(m, ccw)
        bccw = _gather_slot(bo, ccw)
        eccw = _gather_slot(en, ccw)
        meccw = _gather_slot(me, ccw)

        mdiag = _gather_slot(m, diag)
        bdiag = _gather_slot(bo, diag)
        ediag = _gather_slot(en, diag)
        mediag = _gather_slot(me, diag)

        # Draw fixed PRNG values for this slot
        u_err = rng.next_f32()
        r_err_type = rng.next_u32()
        r_tmpl_pick = rng.next_u32()
        u_armor = rng.next_f32()

        s_dir = mes & np.uint8(3)
        s_flag = (mes >> np.uint8(2)) & np.uint8(3)
        bonded_cw = (bs & cw_self_bit) != 0
        bonded_ccw = (bs & ccw_self_bit) != 0
        emax_cw = E_MAX_TABLE[mcw]
        emax_ccw = E_MAX_TABLE[mccw]

        # Helper to choose preferred bonded neighbor (cw vs ccw) given s_dir
        pref_cw = (s_dir == cw_dir)
        pref_ccw = (s_dir == ccw_dir)
        # Pick cw if bonded_cw and (pref_cw or not bonded_ccw); else ccw if bonded_ccw
        pick_cw = bonded_cw & (pref_cw | (~bonded_ccw))
        pick_ccw = (~pick_cw) & bonded_ccw

        # --- HARV (4): push 1 energy to bonded neighbor if energy >= 3 (respecting E_max(dst)),
        #     or collisional transfer (energy >= 4) to adjacent matter if no bonded neighbor in block ---
        act_harv = (ms == HARV) & (es >= 3) & (bonded_cw | bonded_ccw)
        harv_cw = act_harv & pick_cw & (ecw < emax_cw)
        harv_ccw = act_harv & pick_ccw & (eccw < emax_ccw)
        es = np.where(harv_cw | harv_ccw, es - np.uint8(1), es)
        ecw = np.where(harv_cw, ecw + np.uint8(1), ecw)
        mecw = np.where(harv_cw, (mecw & META_HBOND_MASK) | (cw_dir | np.uint8(4)), mecw)
        eccw = np.where(harv_ccw, eccw + np.uint8(1), eccw)
        meccw = np.where(harv_ccw, (meccw & META_HBOND_MASK) | (ccw_dir | np.uint8(4)), meccw)

        # Collisional transfer from high-energy HARV when not bonded inside block (blocked by bonded MEMB).
        # Capped at e_nbr < 3 so unbonded gas can ignite BOND (3) but cannot sustain SYNTH (4).
        block_has_memb = (
            ((ms == MEMB) & (bs != 0))
            | ((mcw == MEMB) & (bcw != 0))
            | ((mccw == MEMB) & (bccw != 0))
            | ((mdiag == MEMB) & (bdiag != 0))
        )
        harv_coll = (ms == HARV) & (~(bonded_cw | bonded_ccw)) & (~block_has_memb) & (es >= 4)
        hcoll_cw = harv_coll & (mcw >= RAW_NUTRIENT) & (ecw < 3)
        hcoll_ccw = harv_coll & (~hcoll_cw) & (mccw >= RAW_NUTRIENT) & (eccw < 3)
        hc_tx_cw = np.minimum(
            np.where(ecw < 3, np.uint8(3) - ecw, np.uint8(0)),
            np.where(es >= 4, es - np.uint8(1), np.uint8(0)),
        )
        hc_tx_ccw = np.minimum(
            np.where(eccw < 3, np.uint8(3) - eccw, np.uint8(0)),
            np.where(es >= 4, es - np.uint8(1), np.uint8(0)),
        )
        es = np.where(hcoll_cw, es - hc_tx_cw, np.where(hcoll_ccw, es - hc_tx_ccw, es))
        ecw = np.where(hcoll_cw, ecw + hc_tx_cw, ecw)
        eccw = np.where(hcoll_ccw, eccw + hc_tx_ccw, eccw)

        # --- WIRE (5): conduct min(2, energy-1, E_max(dst)-e_dst) along bond preferring dir ---
        act_wire = (ms == WIRE) & (es >= 2) & (bonded_cw | bonded_ccw)
        wire_amt = np.minimum(np.uint8(2), np.where(es >= 2, es - np.uint8(1), np.uint8(0)))
        wire_cw = act_wire & pick_cw & (ecw < emax_cw)
        wire_ccw = act_wire & pick_ccw & (eccw < emax_ccw)
        tx_cw = np.minimum(wire_amt, np.where(ecw < emax_cw, emax_cw - ecw, np.uint8(0)))
        tx_ccw = np.minimum(wire_amt, np.where(eccw < emax_ccw, emax_ccw - eccw, np.uint8(0)))
        es = np.where(wire_cw, es - tx_cw, es)
        ecw = np.where(wire_cw, ecw + tx_cw, ecw)
        mecw = np.where(wire_cw, (mecw & META_HBOND_MASK) | (cw_dir | np.uint8(4)), mecw)
        es = np.where(wire_ccw, es - tx_ccw, es)
        eccw = np.where(wire_ccw, eccw + tx_ccw, eccw)
        meccw = np.where(wire_ccw, (meccw & META_HBOND_MASK) | (ccw_dir | np.uint8(4)), meccw)

        # --- STORE (6): supply min(2, e-1, E_max(dst)-e_dst) to bonded catalytic/control neighbor ---
        act_store = (ms == STORE) & (es >= 2)
        need_cw = act_store & bonded_cw & (mcw >= SYNTH) & (ecw < emax_cw)
        need_ccw = act_store & (~need_cw) & bonded_ccw & (mccw >= SYNTH) & (eccw < emax_ccw)
        st_amt = np.minimum(np.uint8(2), np.where(es >= 2, es - np.uint8(1), np.uint8(0)))
        st_tx_cw = np.minimum(st_amt, np.where(ecw < emax_cw, emax_cw - ecw, np.uint8(0)))
        st_tx_ccw = np.minimum(st_amt, np.where(eccw < emax_ccw, emax_ccw - eccw, np.uint8(0)))
        es = np.where(need_cw, es - st_tx_cw, es)
        ecw = np.where(need_cw, ecw + st_tx_cw, ecw)
        es = np.where(need_ccw, es - st_tx_ccw, es)
        eccw = np.where(need_ccw, eccw + st_tx_ccw, eccw)

        # --- SYNTH (7): allosteric / stereochemical template-directed transmutation of RAW_NUTRIENT ---
        act_synth = (ms == SYNTH) & (es >= params.e_synth)
        nut_cw = mcw == RAW_NUTRIENT
        nut_ccw = (~nut_cw) & (mccw == RAW_NUTRIENT)
        nut_diag = (~nut_cw) & (~nut_ccw) & (mdiag == RAW_NUTRIENT)
        has_nut = nut_cw | nut_ccw | nut_diag

        err_type = ((r_err_type % np.uint32(NUM_MONOMER_TYPES)) + np.uint32(2)).astype(np.uint8)

        if params.template_mode == 1:
            # Orthogonal mature templates inside the 2x2 block:
            # Priority 1 (Trans-template): orthogonal bonded mature neighbor T != self
            s_mat = (ms >= 2) & ((mes & META_NASCENT_BIT) == 0) & (bs != 0)
            cw_mat = (mcw >= 2) & ((mecw & META_NASCENT_BIT) == 0) & (bcw != 0)
            ccw_mat = (mccw >= 2) & ((meccw & META_NASCENT_BIT) == 0) & (bccw != 0)
            diag_mat = (mdiag >= 2) & ((mediag & META_NASCENT_BIT) == 0) & (bdiag != 0)

            r_diag_p1 = (mdiag == RAW_NUTRIENT) & (cw_mat | ccw_mat)
            r_cw_p1 = (mcw == RAW_NUTRIENT) & diag_mat
            r_ccw_p1 = (mccw == RAW_NUTRIENT) & diag_mat

            r_cw_p2 = (mcw == RAW_NUTRIENT) & s_mat
            r_ccw_p2 = (mccw == RAW_NUTRIENT) & s_mat

            # Pick R with Priority 1 (diag -> cw -> ccw), else Priority 2 (cw -> ccw)
            t_pick_diag = act_synth & (bs != 0) & r_diag_p1
            t_pick_cw1 = act_synth & (bs != 0) & (~t_pick_diag) & r_cw_p1
            t_pick_ccw1 = act_synth & (bs != 0) & (~t_pick_diag) & (~t_pick_cw1) & r_ccw_p1
            t_pick_cw2 = act_synth & (bs != 0) & (~t_pick_diag) & (~t_pick_cw1) & (~t_pick_ccw1) & r_cw_p2
            t_pick_ccw2 = act_synth & (bs != 0) & (~t_pick_diag) & (~t_pick_cw1) & (~t_pick_ccw1) & (~t_pick_cw2) & r_ccw_p2
            fire_tmpl = t_pick_diag | t_pick_cw1 | t_pick_ccw1 | t_pick_cw2 | t_pick_ccw2

            # For diag with both cw_mat and ccw_mat, pick uniformly via r_tmpl_pick & 1
            diag_use_cw = cw_mat & ((~ccw_mat) | ((r_tmpl_pick & np.uint32(1)) == 0))
            tmpl_t = np.zeros_like(ms)
            pdir_t = np.zeros_like(ms)
            # diag -> cw: dir = s & 3; diag -> ccw: dir = (s + 3) & 3
            tmpl_t = np.where(t_pick_diag, np.where(diag_use_cw, mcw, mccw), tmpl_t)
            pdir_t = np.where(t_pick_diag, np.where(diag_use_cw, (s & 3).astype(np.uint8), ((s + 3) & 3).astype(np.uint8)), pdir_t)
            # cw -> diag: dir = ccw_dir
            tmpl_t = np.where(t_pick_cw1, mdiag, tmpl_t)
            pdir_t = np.where(t_pick_cw1, ccw_dir, pdir_t)
            # ccw -> diag: dir = cw_dir
            tmpl_t = np.where(t_pick_ccw1, mdiag, tmpl_t)
            pdir_t = np.where(t_pick_ccw1, cw_dir, pdir_t)
            # cw -> self: dir = (s + 3) & 3
            tmpl_t = np.where(t_pick_cw2, ms, tmpl_t)
            pdir_t = np.where(t_pick_cw2, ((s + 3) & 3).astype(np.uint8), pdir_t)
            # ccw -> self: dir = s & 3
            tmpl_t = np.where(t_pick_ccw2, ms, tmpl_t)
            pdir_t = np.where(t_pick_ccw2, (s & 3).astype(np.uint8), pdir_t)

            prod_t = np.where(u_err < p_copy_err, err_type, tmpl_t)
            nasc_me = (META_NASCENT_BIT | (pdir_t << np.uint8(5))).astype(np.uint8)

            # Fallback to v1.3 uniform rule if no templated R was found
            o1 = np.where(nut_cw, mccw, mcw)
            o2 = np.where(nut_diag, mccw, mdiag)
            c0 = np.zeros_like(ms); c1 = np.zeros_like(ms); c2 = np.zeros_like(ms); n_cand = np.zeros_like(ms)
            add1 = o1 >= 2
            c0 = np.where(add1, o1, c0); n_cand = np.where(add1, np.uint8(1), n_cand)
            add2 = o2 >= 2
            c0 = np.where(add2 & (n_cand == 0), o2, c0)
            c1 = np.where(add2 & (n_cand == 1), o2, c1)
            n_cand = np.where(add2, n_cand + np.uint8(1), n_cand)
            add_self = bs != 0
            c0 = np.where(add_self & (n_cand == 0), np.uint8(SYNTH), c0)
            c1 = np.where(add_self & (n_cand == 1), np.uint8(SYNTH), c1)
            c2 = np.where(add_self & (n_cand == 2), np.uint8(SYNTH), c2)
            n_cand = np.where(add_self, n_cand + np.uint8(1), n_cand)
            safe_n = np.where(n_cand > 0, n_cand, np.uint8(1)).astype(np.uint32)
            pick_idx = (r_tmpl_pick % safe_n).astype(np.uint8)
            tmpl_fb = np.where(pick_idx == 0, c0, np.where(pick_idx == 1, c1, c2))
            prod_fb = np.where(u_err < p_copy_err, err_type, tmpl_fb)
            fire_fb = act_synth & (~fire_tmpl) & has_nut & (n_cand > 0)

            es = np.where(fire_tmpl | fire_fb, es - np.uint8(params.e_synth), es)
            t_cw = t_pick_cw1 | t_pick_cw2
            t_ccw = t_pick_ccw1 | t_pick_ccw2
            mcw = np.where(t_cw, prod_t, np.where(fire_fb & nut_cw, prod_fb, mcw))
            mecw = np.where(t_cw, nasc_me, np.where(fire_fb & nut_cw, np.uint8(0), mecw))
            mccw = np.where(t_ccw, prod_t, np.where(fire_fb & nut_ccw, prod_fb, mccw))
            meccw = np.where(t_ccw, nasc_me, np.where(fire_fb & nut_ccw, np.uint8(0), meccw))
            mdiag = np.where(t_pick_diag, prod_t, np.where(fire_fb & nut_diag, prod_fb, mdiag))
            mediag = np.where(t_pick_diag, nasc_me, np.where(fire_fb & nut_diag, np.uint8(0), mediag))
        else:
            # Exact v1.3 uniform candidate rule
            o1 = np.where(nut_cw, mccw, mcw)
            o2 = np.where(nut_diag, mccw, mdiag)
            c0 = np.zeros_like(ms); c1 = np.zeros_like(ms); c2 = np.zeros_like(ms); n_cand = np.zeros_like(ms)
            add1 = o1 >= 2
            c0 = np.where(add1, o1, c0); n_cand = np.where(add1, np.uint8(1), n_cand)
            add2 = o2 >= 2
            c0 = np.where(add2 & (n_cand == 0), o2, c0)
            c1 = np.where(add2 & (n_cand == 1), o2, c1)
            n_cand = np.where(add2, n_cand + np.uint8(1), n_cand)
            add_self = bs != 0
            c0 = np.where(add_self & (n_cand == 0), np.uint8(SYNTH), c0)
            c1 = np.where(add_self & (n_cand == 1), np.uint8(SYNTH), c1)
            c2 = np.where(add_self & (n_cand == 2), np.uint8(SYNTH), c2)
            n_cand = np.where(add_self, n_cand + np.uint8(1), n_cand)
            safe_n = np.where(n_cand > 0, n_cand, np.uint8(1)).astype(np.uint32)
            pick_idx = (r_tmpl_pick % safe_n).astype(np.uint8)
            tmpl = np.where(pick_idx == 0, c0, np.where(pick_idx == 1, c1, c2))
            fire_synth = act_synth & has_nut & (n_cand > 0)
            prod = np.where(u_err < p_copy_err, err_type, tmpl)

            es = np.where(fire_synth, es - np.uint8(params.e_synth), es)
            mcw = np.where(fire_synth & nut_cw, prod, mcw)
            mecw = np.where(fire_synth & nut_cw, np.uint8(0), mecw)
            mccw = np.where(fire_synth & nut_ccw, prod, mccw)
            meccw = np.where(fire_synth & nut_ccw, np.uint8(0), meccw)
            mdiag = np.where(fire_synth & nut_diag, prod, mdiag)
            mediag = np.where(fire_synth & nut_diag, np.uint8(0), mediag)

        # --- BOND (8): form symmetric covalent bond (no 2x2 brick; Anti-Crosslink & Templated Priority in v1.4) ---
        cw_diag_bit_cw = ccw_self_bit
        cw_diag_bit_diag = ccw_nbr_bit
        ccw_diag_bit_ccw = cw_self_bit
        ccw_diag_bit_diag = cw_nbr_bit

        n_int_bonds = (
            bonded_cw.astype(np.uint8)
            + bonded_ccw.astype(np.uint8)
            + ((bcw & cw_diag_bit_cw) != 0).astype(np.uint8)
            + ((bccw & ccw_diag_bit_ccw) != 0).astype(np.uint8)
        )
        act_bond = (ms == BOND) & (es >= params.e_bond) & (n_int_bonds < 3)

        val_s = POPCOUNT4[bs] < V_MAX[ms]
        val_cw = POPCOUNT4[bcw] < V_MAX[mcw]
        val_ccw = POPCOUNT4[bccw] < V_MAX[mccw]
        val_diag = POPCOUNT4[bdiag] < V_MAX[mdiag]

        ok_cd = act_bond & (mcw >= 2) & (mdiag >= 2) & ((bcw & cw_diag_bit_cw) == 0) & val_cw & val_diag
        ok_kd = act_bond & (mccw >= 2) & (mdiag >= 2) & ((bccw & ccw_diag_bit_ccw) == 0) & val_ccw & val_diag
        ok_sc = act_bond & (mcw >= 2) & (~bonded_cw) & val_s & val_cw
        ok_sk = act_bond & (mccw >= 2) & (~bonded_ccw) & val_s & val_ccw

        if params.template_mode == 1:
            n_s = (mes & META_NASCENT_BIT) != 0; p_s = (mes >> np.uint8(5)) & np.uint8(3)
            n_cw = (mecw & META_NASCENT_BIT) != 0; p_cw = (mecw >> np.uint8(5)) & np.uint8(3)
            n_ccw = (meccw & META_NASCENT_BIT) != 0; p_ccw = (meccw >> np.uint8(5)) & np.uint8(3)
            n_dg = (mediag & META_NASCENT_BIT) != 0; p_dg = (mediag >> np.uint8(5)) & np.uint8(3)

            # Edge directions (A -> B, B -> A):
            # cd: cw->diag = ccw_dir, diag->cw = s&3
            d_cd = ccw_dir; d_dc = (s & 3).astype(np.uint8)
            # kd: ccw->diag = cw_dir, diag->ccw = (s+3)&3
            d_kd = cw_dir; d_dk = ((s + 3) & 3).astype(np.uint8)
            # sc: s->cw = cw_dir, cw->s = (s+3)&3
            d_sc = cw_dir; d_cs = ((s + 3) & 3).astype(np.uint8)
            # sk: s->ccw = ccw_dir, ccw->s = s&3
            d_sk = ccw_dir; d_ks = (s & 3).astype(np.uint8)

            # Anti-Crosslink filter
            ok_cd = ok_cd & (~((n_cw & (p_cw == d_cd)) | (n_dg & (p_dg == d_dc))))
            ok_kd = ok_kd & (~((n_ccw & (p_ccw == d_kd)) | (n_dg & (p_dg == d_dk))))
            ok_sc = ok_sc & (~((n_s & (p_s == d_sc)) | (n_cw & (p_cw == d_cs))))
            ok_sk = ok_sk & (~((n_s & (p_s == d_sk)) | (n_ccw & (p_ccw == d_ks))))

            # Priority 1: Templated daughter-strand ligation (perpendicular pair_dir)
            def _is_tpair(na, pa, ba, nb, pb, bb, dab):
                perp_a = (pa & np.uint8(1)) != (dab & np.uint8(1))
                perp_b = (pb & np.uint8(1)) != (dab & np.uint8(1))
                return (
                    (na & nb & (pa == pb) & perp_a)
                    | (na & perp_a & (bb != 0))
                    | (nb & perp_b & (ba != 0))
                )

            t_cd = ok_cd & _is_tpair(n_cw, p_cw, bcw, n_dg, p_dg, bdiag, d_cd)
            t_kd = ok_kd & _is_tpair(n_ccw, p_ccw, bccw, n_dg, p_dg, bdiag, d_kd)
            t_sc = ok_sc & _is_tpair(n_s, p_s, bs, n_cw, p_cw, bcw, d_sc)
            t_sk = ok_sk & _is_tpair(n_s, p_s, bs, n_ccw, p_ccw, bccw, d_sk)

            p1_cd = t_cd
            p1_kd = (~p1_cd) & t_kd
            p1_sc = (~p1_cd) & (~p1_kd) & t_sc
            p1_sk = (~p1_cd) & (~p1_kd) & (~p1_sc) & t_sk
            has_p1 = p1_cd | p1_kd | p1_sc | p1_sk

            p2_cd = (~has_p1) & ok_cd
            p2_kd = (~has_p1) & (~p2_cd) & ok_kd
            p2_sc = (~has_p1) & (~p2_cd) & (~p2_kd) & ok_sc
            p2_sk = (~has_p1) & (~p2_cd) & (~p2_kd) & (~p2_sc) & ok_sk

            can_cd = p1_cd | p2_cd
            can_kd = p1_kd | p2_kd
            can_sc = p1_sc | p2_sc
            can_sk = p1_sk | p2_sk
        else:
            can_cd = ok_cd
            can_kd = (~can_cd) & ok_kd
            can_sc = (~can_cd) & (~can_kd) & ok_sc
            can_sk = (~can_cd) & (~can_kd) & (~can_sc) & ok_sk

        fire_bond = can_cd | can_kd | can_sc | can_sk
        es = np.where(fire_bond, es - np.uint8(params.e_bond), es)
        bcw = np.where(can_cd, bcw | cw_diag_bit_cw, bcw)
        bdiag = np.where(can_cd, bdiag | cw_diag_bit_diag, bdiag)
        bccw = np.where(can_kd, bccw | ccw_diag_bit_ccw, bccw)
        bdiag = np.where(can_kd, bdiag | ccw_diag_bit_diag, bdiag)
        bs = np.where(can_sc, bs | cw_self_bit, bs)
        bcw = np.where(can_sc, bcw | cw_nbr_bit, bcw)
        bs = np.where(can_sk, bs | ccw_self_bit, bs)
        bccw = np.where(can_sk, bccw | ccw_nbr_bit, bccw)

        # --- CLEAVE (9): Mode A (bond cleavage, MEMB-armored), Mode B (catabolic lysis),
        #     and bonded energy push when idle ---
        act_cleave = (ms == CLEAVE) & (es >= params.e_cleave)
        has_cd = (bcw & cw_diag_bit_cw) != 0
        has_kd = (bccw & ccw_diag_bit_ccw) != 0
        has_sc = (bs & cw_self_bit) != 0
        has_sk = (bs & ccw_self_bit) != 0
        allow_own = s_flag == 2

        arm_cd = (~((mcw == MEMB) | (mdiag == MEMB))) | (u_armor < memb_bar)
        arm_kd = (~((mccw == MEMB) | (mdiag == MEMB))) | (u_armor < memb_bar)
        arm_sc = (~((ms == MEMB) | (mcw == MEMB))) | (u_armor < memb_bar)
        arm_sk = (~((ms == MEMB) | (mccw == MEMB))) | (u_armor < memb_bar)

        cl_cd = act_cleave & has_cd & arm_cd
        cl_kd = act_cleave & (~cl_cd) & has_kd & arm_kd
        cl_sc = act_cleave & (~cl_cd) & (~cl_kd) & allow_own & has_sc & arm_sc
        cl_sk = act_cleave & (~cl_cd) & (~cl_kd) & (~cl_sc) & allow_own & has_sk & arm_sk
        fire_cleave = cl_cd | cl_kd | cl_sc | cl_sk

        es_after_cl = np.minimum(
            E_MAX_STD,
            es.astype(np.int16) - params.e_cleave + params.e_cleave_ret,
        ).astype(np.uint8)
        es = np.where(fire_cleave, es_after_cl, es)
        bcw = np.where(cl_cd, bcw & (~cw_diag_bit_cw), bcw)
        bdiag = np.where(cl_cd, bdiag & (~cw_diag_bit_diag), bdiag)
        bccw = np.where(cl_kd, bccw & (~ccw_diag_bit_ccw), bccw)
        bdiag = np.where(cl_kd, bdiag & (~ccw_diag_bit_diag), bdiag)
        bs = np.where(cl_sc, bs & (~cw_self_bit), bs)
        bcw = np.where(cl_sc, bcw & (~cw_nbr_bit), bcw)
        bs = np.where(cl_sk, bs & (~ccw_self_bit), bs)
        bccw = np.where(cl_sk, bccw & (~ccw_nbr_bit), bccw)

        # Mode B: Catabolic lysis of unbonded orthogonal monomer (requires bonds[self] != 0)
        act_lysis = (ms == CLEAVE) & (~fire_cleave) & (bs != 0)
        lys_cw = act_lysis & (mcw >= 2) & (bcw == 0) & ((mcw != MEMB) | (u_armor < memb_bar))
        lys_ccw = act_lysis & (~lys_cw) & (mccw >= 2) & (bccw == 0) & ((mccw != MEMB) | (u_armor < memb_bar))
        fire_lysis = lys_cw | lys_ccw
        es = np.where(fire_lysis, np.minimum(E_MAX_STD, es.astype(np.int16) + 2).astype(np.uint8), es)
        mcw = np.where(lys_cw, np.uint8(RAW_NUTRIENT), mcw)
        ecw = np.where(lys_cw, np.minimum(ecw, np.uint8(E_MAX_STD)), ecw)
        mecw = np.where(lys_cw, np.uint8(0), mecw)
        mccw = np.where(lys_ccw, np.uint8(RAW_NUTRIENT), mccw)
        eccw = np.where(lys_ccw, np.minimum(eccw, np.uint8(E_MAX_STD)), eccw)
        meccw = np.where(lys_ccw, np.uint8(0), meccw)

        # Heterotrophic energy push to bonded neighbor when idle and energy >= 3
        act_cl_push = (ms == CLEAVE) & (~fire_cleave) & (~fire_lysis) & (es >= 3) & (bonded_cw | bonded_ccw)
        clp_cw = act_cl_push & pick_cw & (ecw < emax_cw)
        clp_ccw = act_cl_push & pick_ccw & (eccw < emax_ccw)
        es = np.where(clp_cw | clp_ccw, es - np.uint8(1), es)
        ecw = np.where(clp_cw, ecw + np.uint8(1), ecw)
        mecw = np.where(clp_cw, (mecw & META_HBOND_MASK) | (cw_dir | np.uint8(4)), mecw)
        eccw = np.where(clp_ccw, eccw + np.uint8(1), eccw)
        meccw = np.where(clp_ccw, (meccw & META_HBOND_MASK) | (ccw_dir | np.uint8(4)), meccw)

        # --- PUMP_M (10): actively swap two unbonded cells in block (bypassing MEMB; clears H-bond) ---
        act_pm = (ms == PUMP_M) & (es >= params.e_pump_m)
        pm_cd = act_pm & (bcw == 0) & (bdiag == 0) & (mcw != mdiag) & ((mcw == RAW_NUTRIENT) | (mdiag == RAW_NUTRIENT))
        pm_kd = act_pm & (~pm_cd) & (bccw == 0) & (bdiag == 0) & (mccw != mdiag) & ((mccw == RAW_NUTRIENT) | (mdiag == RAW_NUTRIENT))
        pm_any_cd = act_pm & (~pm_cd) & (~pm_kd) & (bcw == 0) & (bdiag == 0) & (mcw != mdiag)
        do_pm_cd = pm_cd | pm_any_cd
        do_pm_kd = pm_kd

        es = np.where(do_pm_cd | do_pm_kd, es - np.uint8(params.e_pump_m), es)
        mcw_n = np.where(do_pm_cd, mdiag, mcw)
        mdiag_n = np.where(do_pm_cd, mcw, mdiag)
        ecw_n = np.where(do_pm_cd, ediag, ecw)
        ediag_n = np.where(do_pm_cd, ecw, ediag)
        mecw_n = np.where(do_pm_cd, mediag & META_LOW_MASK, mecw)
        mediag_n = np.where(do_pm_cd, mecw & META_LOW_MASK, mediag)
        mcw, mdiag, ecw, ediag, mecw, mediag = mcw_n, mdiag_n, ecw_n, ediag_n, mecw_n, mediag_n
        mccw_n = np.where(do_pm_kd, mdiag, mccw)
        mdiag_n = np.where(do_pm_kd, mccw, mdiag)
        eccw_n = np.where(do_pm_kd, ediag, eccw)
        ediag_n = np.where(do_pm_kd, eccw, ediag)
        meccw_n = np.where(do_pm_kd, mediag & META_LOW_MASK, meccw)
        mediag_n = np.where(do_pm_kd, meccw & META_LOW_MASK, mediag)
        mccw, mdiag, eccw, ediag, meccw, mediag = mccw_n, mdiag_n, eccw_n, ediag_n, meccw_n, mediag_n

        # --- PUMP_E (11): actively pump 2 energy to neighbor along dir (even unbonded) ---
        act_pe = (ms == PUMP_E) & (es >= (params.e_pump_e + 2))
        pe_cw = act_pe & (pref_cw | (~pref_ccw)) & (ecw + np.uint8(2) <= emax_cw)
        pe_ccw = act_pe & (~pe_cw) & (eccw + np.uint8(2) <= emax_ccw)
        es = np.where(pe_cw | pe_ccw, es - np.uint8(params.e_pump_e + 2), es)
        ecw = np.where(pe_cw, ecw + np.uint8(2), ecw)
        eccw = np.where(pe_ccw, eccw + np.uint8(2), eccw)

        # --- IF_EQ (12): chemical comparator ---
        act_ifeq = (ms == IF_EQ) & (es >= (params.e_ctrl + 1)) & (bonded_cw | bonded_ccw)
        eq_match = (
            ((mcw > 0) & (mcw == mccw))
            | ((mcw > 0) & (mcw == mdiag))
            | ((mccw > 0) & (mccw == mdiag))
        )
        ifeq_flag = np.where(eq_match, np.uint8(4), np.uint8(8))  # flag=1 vs flag=2
        ifeq_cw = act_ifeq & pick_cw & (ecw < emax_cw)
        ifeq_ccw = act_ifeq & pick_ccw & (eccw < emax_ccw)
        es = np.where(ifeq_cw | ifeq_ccw, es - np.uint8(params.e_ctrl + 1), es)
        mes = np.where(act_ifeq & (~eq_match), (mes & META_HBOND_MASK) | (((s_dir + np.uint8(1)) & np.uint8(3)) | (s_flag << np.uint8(2))), mes)
        ecw = np.where(ifeq_cw, ecw + np.uint8(1), ecw)
        mecw = np.where(ifeq_cw, (mecw & META_HBOND_MASK) | cw_dir | ifeq_flag, mecw)
        eccw = np.where(ifeq_ccw, eccw + np.uint8(1), eccw)
        meccw = np.where(ifeq_ccw, (meccw & META_HBOND_MASK) | ccw_dir | ifeq_flag, meccw)

        # --- SPLIT_E (13): fork energy to both bonded neighbors ---
        act_split = (
            (ms == SPLIT_E)
            & (es >= (params.e_ctrl + 2))
            & bonded_cw
            & bonded_ccw
            & (ecw < emax_cw)
            & (eccw < emax_ccw)
        )
        rem = np.where(act_split, es - np.uint8(params.e_ctrl), np.uint8(0))
        half = np.minimum(np.uint8(2), (rem >> np.uint8(1)).astype(np.uint8))
        tx1 = np.minimum(half, np.where(ecw < emax_cw, emax_cw - ecw, np.uint8(0)))
        tx2 = np.minimum(half, np.where(eccw < emax_ccw, emax_ccw - eccw, np.uint8(0)))
        es = np.where(act_split, es - np.uint8(params.e_ctrl) - tx1 - tx2, es)
        ecw = np.where(act_split, ecw + tx1, ecw)
        mecw = np.where(act_split, (mecw & META_HBOND_MASK) | cw_dir | np.uint8(4), mecw)
        eccw = np.where(act_split, eccw + tx2, eccw)
        meccw = np.where(act_split, (meccw & META_HBOND_MASK) | ccw_dir | np.uint8(4), meccw)

        # --- TURN (14): rotate dir +1 and forward 1 energy ---
        act_turn = (ms == TURN) & (es >= 2) & (bonded_cw | bonded_ccw)
        new_dir = (s_dir + np.uint8(1)) & np.uint8(3)
        turn_cw = act_turn & bonded_cw & ((new_dir == cw_dir) | (~bonded_ccw)) & (ecw < emax_cw)
        turn_ccw = act_turn & (~turn_cw) & bonded_ccw & (eccw < emax_ccw)
        mes = np.where(act_turn, (mes & META_HBOND_MASK) | new_dir | (s_flag << np.uint8(2)), mes)
        es = np.where(turn_cw | turn_ccw, es - np.uint8(1), es)
        ecw = np.where(turn_cw, ecw + np.uint8(1), ecw)
        mecw = np.where(turn_cw, (mecw & META_HBOND_MASK) | cw_dir | np.uint8(4), mecw)
        eccw = np.where(turn_ccw, eccw + np.uint8(1), eccw)
        meccw = np.where(turn_ccw, (meccw & META_HBOND_MASK) | ccw_dir | np.uint8(4), meccw)

        # --- GATE (15): allosteric substrate valve (conducts only if RAW_NUTRIENT in block) ---
        has_nut_block = (mcw == RAW_NUTRIENT) | (mccw == RAW_NUTRIENT) | (mdiag == RAW_NUTRIENT)
        act_gate = (ms == GATE) & (es >= 2) & has_nut_block & (bonded_cw | bonded_ccw)
        gate_amt = np.minimum(np.uint8(2), np.where(es >= 2, es - np.uint8(1), np.uint8(0)))
        gate_cw = act_gate & pick_cw & (ecw < emax_cw)
        gate_ccw = act_gate & pick_ccw & (eccw < emax_ccw)
        gtx_cw = np.minimum(gate_amt, np.where(ecw < emax_cw, emax_cw - ecw, np.uint8(0)))
        gtx_ccw = np.minimum(gate_amt, np.where(eccw < emax_ccw, emax_ccw - eccw, np.uint8(0)))
        es = np.where(gate_cw, es - gtx_cw, es)
        ecw = np.where(gate_cw, ecw + gtx_cw, ecw)
        mecw = np.where(gate_cw, (mecw & META_HBOND_MASK) | cw_dir | np.uint8(4), mecw)
        es = np.where(gate_ccw, es - gtx_ccw, es)
        eccw = np.where(gate_ccw, eccw + gtx_ccw, eccw)
        meccw = np.where(gate_ccw, (meccw & META_HBOND_MASK) | ccw_dir | np.uint8(4), meccw)

        # Scatter updated 4 slots back
        _scatter_slot(m, s, ms)
        _scatter_slot(bo, s, bs)
        _scatter_slot(en, s, es)
        _scatter_slot(me, s, mes)

        _scatter_slot(m, cw, mcw)
        _scatter_slot(bo, cw, bcw)
        _scatter_slot(en, cw, ecw)
        _scatter_slot(me, cw, mecw)

        _scatter_slot(m, ccw, mccw)
        _scatter_slot(bo, ccw, bccw)
        _scatter_slot(en, ccw, eccw)
        _scatter_slot(me, ccw, meccw)

        _scatter_slot(m, diag, mdiag)
        _scatter_slot(bo, diag, bdiag)
        _scatter_slot(en, diag, ediag)
        _scatter_slot(me, diag, mediag)

    # ------------------------------------------------------------------
    # Sub-phase 3: Thermal Bond Breaking & Unbonded Monomer Decay
    # ------------------------------------------------------------------
    if params.temperature > 0.0:
        for k in range(4):
            u_slot = (rot + k) & 3
            v_slot = (u_slot + 1) & 3
            u_bit = (np.uint8(1) << ((u_slot + 1) & 3)).astype(np.uint8)
            v_bit = (np.uint8(1) << ((u_slot + 3) & 3)).astype(np.uint8)

            mu = _gather_slot(m, u_slot)
            mv = _gather_slot(m, v_slot)
            bu = _gather_slot(bo, u_slot)
            bv = _gather_slot(bo, v_slot)

            u_brk = rng.next_f32()
            is_bonded = (bu & u_bit) != 0
            stab = np.where(
                (mu == MEMB) & (mv == MEMB),
                memb_dec_fac,
                np.float32(1.0),
            )
            do_brk = is_bonded & (u_brk < (p_break_base * stab))
            bu = np.where(do_brk, bu & (~u_bit), bu)
            bv = np.where(do_brk, bv & (~v_bit), bv)
            _scatter_slot(bo, u_slot, bu)
            _scatter_slot(bo, v_slot, bv)

        for k in range(4):
            s = (rot + k) & 3
            ms = _gather_slot(m, s)
            bs = _gather_slot(bo, s)
            es = _gather_slot(en, s)
            mes = _gather_slot(me, s)

            u_dec = rng.next_f32()
            dec_mult = np.where(ms == MEMB, memb_dec_fac, DECAY_MULT[ms])
            p_dec = p_decay_base * dec_mult
            do_dec = (ms >= 2) & (bs == 0) & (u_dec < p_dec)
            ms = np.where(do_dec, np.uint8(RAW_NUTRIENT), ms)
            es = np.where(do_dec, np.minimum(es, np.uint8(E_MAX_STD)), es)
            mes = np.where(do_dec, np.uint8(0), mes)
            _scatter_slot(m, s, ms)
            _scatter_slot(en, s, es)
            _scatter_slot(me, s, mes)

    # Sub-phase 3b (v1.4 template_mode=1): H-bond template check & thermal unzipping
    if params.template_mode == 1:
        p_uz = np.float32(params.p_unzip)
        for k in range(4):
            s = (rot + k) & 3
            cw = (s + 1) & 3
            ccw = (s + 3) & 3
            cw_dir = ((s + 1) & 3).astype(np.uint8)
            ccw_dir = ((s + 2) & 3).astype(np.uint8)
            u_uz = rng.next_f32()
            mes = _gather_slot(me, s)
            is_nasc = (mes & META_NASCENT_BIT) != 0
            pdir = (mes >> np.uint8(5)) & np.uint8(3)
            mcw = _gather_slot(m, cw)
            mccw = _gather_slot(m, ccw)
            tmpl_gone = ((pdir == cw_dir) & (mcw < 2)) | ((pdir == ccw_dir) & (mccw < 2))
            do_uz = is_nasc & (tmpl_gone | (u_uz < p_uz))
            mes = np.where(do_uz, mes & META_LOW_MASK, mes)
            _scatter_slot(me, s, mes)

    # ------------------------------------------------------------------
    # Sub-phase 4: Passive Diffusion & Affinity Bias (Unbonded Swaps)
    # ------------------------------------------------------------------
    axis = (rng.next_u32() & np.uint32(1)).astype(np.int64)  # 0: horizontal, 1: vertical
    has_bonded_memb = np.any((m == MEMB) & (bo != 0), axis=0)
    p_diff_eff = np.where(
        has_bonded_memb,
        np.float32(params.p_diff * params.memb_barrier),
        np.float32(params.p_diff),
    )

    # Bonded polymer weight at each slot (for affinity_bias)
    # ANCHOR counts 2x, other bonded monomers count 1x
    poly_w = np.where(bo != 0, np.where(m == ANCHOR, np.uint8(2), np.uint8(1)), np.uint8(0))
    aff_suppress = np.float32(1.0 - 0.8 * params.affinity_bias)

    # Two non-overlapping edges per axis:
    # axis==0: (0, 1) and (3, 2)
    # axis==1: (0, 3) and (1, 2)
    pair_defs = (
        (np.zeros_like(axis), np.where(axis == 0, 1, 3)),
        (np.where(axis == 0, 3, 1), np.full_like(axis, 2)),
    )
    for u_slot, v_slot in pair_defs:
        u_sw = rng.next_f32()
        mu = _gather_slot(m, u_slot)
        mv = _gather_slot(m, v_slot)
        bu = _gather_slot(bo, u_slot)
        bv = _gather_slot(bo, v_slot)
        eu = _gather_slot(en, u_slot)
        ev = _gather_slot(en, v_slot)
        meu = _gather_slot(me, u_slot)
        mev = _gather_slot(me, v_slot)

        eligible = (bu == 0) & (bv == 0) & (mu != mv)

        # Neighboring polymer weight for u and v (their other orthogonal neighbor in the block)
        # In the 2x2 block, the other orthogonal neighbor of u is (v_slot ^ 2) -> wait:
        # For (0,1): other nbr of 0 is 3, other nbr of 1 is 2.
        # For (3,2): other nbr of 3 is 0, other nbr of 2 is 1.
        # For (0,3): other nbr of 0 is 1, other nbr of 3 is 2.
        # For (1,2): other nbr of 1 is 0, other nbr of 2 is 3.
        # In ALL 4 cases, other orthogonal neighbor of u is (v_slot + 2) & 3? Let's check:
        # (0,1): (1+2)&3 = 3 (yes! nbr of 0); (0+2)&3 = 2 (yes! nbr of 1).
        # (3,2): (2+2)&3 = 0 (yes! nbr of 3); (3+2)&3 = 1 (yes! nbr of 2).
        # (0,3): (3+2)&3 = 1 (yes! nbr of 0); (0+2)&3 = 2 (yes! nbr of 3).
        # (1,2): (2+2)&3 = 0 (yes! nbr of 1); (1+2)&3 = 3 (yes! nbr of 2).
        u_other = (v_slot + 2) & 3
        v_other = (u_slot + 2) & 3
        wu = _gather_slot(poly_w, u_other)
        wv = _gather_slot(poly_w, v_other)

        # Suppress moving a free particle away from higher polymer weight into vacuum
        moving_away = (
            ((mu > 0) & (mv == 0) & (wu > wv))
            | ((mv > 0) & (mu == 0) & (wv > wu))
        )
        p_sw = np.where(moving_away, p_diff_eff * aff_suppress, p_diff_eff)
        if params.template_mode == 1:
            is_nasc_pair = ((meu & META_NASCENT_BIT) != 0) | ((mev & META_NASCENT_BIT) != 0)
            p_sw = np.where(is_nasc_pair, p_sw * np.float32(0.05), p_sw)
        do_sw = eligible & (u_sw < p_sw)

        _scatter_slot(m, u_slot, np.where(do_sw, mv, mu))
        _scatter_slot(m, v_slot, np.where(do_sw, mu, mv))
        _scatter_slot(en, u_slot, np.where(do_sw, ev, eu))
        _scatter_slot(en, v_slot, np.where(do_sw, eu, ev))
        _scatter_slot(me, u_slot, np.where(do_sw, mev & META_LOW_MASK, meu))
        _scatter_slot(me, v_slot, np.where(do_sw, meu & META_LOW_MASK, mev))

    # ------------------------------------------------------------------
    # Sub-phase 4b: Polymer Thermal Mobility (Degree-1 Pivot & Degree-2 Kink Flip)
    # ------------------------------------------------------------------
    p_poly_base = np.float32(min(0.5, params.p_poly_move_scale * params.temperature))
    if p_poly_base > 0.0:
        moved = np.zeros((b_size, bh, bw), dtype=bool)
        memb_mult = np.float32(params.memb_barrier)
        for k in range(4):
            u_slot = (rot + k) & 3
            cw_slot = (u_slot + 1) & 3
            v_slot = (u_slot + 2) & 3
            ccw_slot = (u_slot + 3) & 3

            cw_self_bit = (np.uint8(1) << ((u_slot + 1) & 3)).astype(np.uint8)
            cw_nbr_bit = (np.uint8(1) << ((u_slot + 3) & 3)).astype(np.uint8)
            ccw_self_bit = (np.uint8(1) << ((u_slot + 2) & 3)).astype(np.uint8)
            ccw_nbr_bit = (np.uint8(1) << (u_slot & 3)).astype(np.uint8)
            cw_diag_bit_cw = ccw_self_bit
            cw_diag_bit_diag = ccw_nbr_bit
            ccw_diag_bit_ccw = cw_self_bit
            ccw_diag_bit_diag = cw_nbr_bit

            u_pm = rng.next_f32()
            mu = _gather_slot(m, u_slot)
            bu = _gather_slot(bo, u_slot)
            eu = _gather_slot(en, u_slot)
            meu = _gather_slot(me, u_slot)

            mv = _gather_slot(m, v_slot)
            bv = _gather_slot(bo, v_slot)
            ev = _gather_slot(en, v_slot)
            mev = _gather_slot(me, v_slot)

            bcw = _gather_slot(bo, cw_slot)
            bccw = _gather_slot(bo, ccw_slot)

            is_piv_cw = bu == cw_self_bit
            is_piv_ccw = bu == ccw_self_bit
            is_kink = bu == (cw_self_bit | ccw_self_bit)
            p_pm = np.where(mu == MEMB, p_poly_base * memb_mult, p_poly_base)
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

            _scatter_slot(m, u_slot, np.where(do_move, mv, mu))
            _scatter_slot(m, v_slot, np.where(do_move, mu, mv))
            _scatter_slot(en, u_slot, np.where(do_move, ev, eu))
            _scatter_slot(en, v_slot, np.where(do_move, eu, ev))
            _scatter_slot(me, u_slot, np.where(do_move, mev & META_LOW_MASK, meu))
            _scatter_slot(me, v_slot, np.where(do_move, meu & META_LOW_MASK, mev))
            _scatter_slot(bo, u_slot, bu_n)
            _scatter_slot(bo, v_slot, bv_n)
            _scatter_slot(bo, cw_slot, bcw_n)
            _scatter_slot(bo, ccw_slot, bccw_n)

            moved = moved | do_move

    # Write back to (B, H, W)
    state.matter = _unpack_blocks(m, oy, ox)
    state.bonds = _unpack_blocks(bo, oy, ox)
    state.energy = _unpack_blocks(en, oy, ox)
    state.meta = _unpack_blocks(me, oy, ox)
    state.step += 1
    return state
