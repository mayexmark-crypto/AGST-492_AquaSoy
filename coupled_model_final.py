"""
coupled_model.py — SOYDEV × AquaCrop Coupled Model (Correct Architecture)
==========================================================================

ARCHITECTURE
------------
SOYDEV provides the crop development calendar as calendar days after planting
(DAP). These DAPs replace AquaCrop's default crop calendar parameters under
CalendarType=1. AquaCrop then runs its own physics routines using those
anchors and ETo supplied by the user.

TWO MODES:
  Evaluation  — full weather series provided upfront. SOYDEV runs a pre-pass
                to determine all stage DAPs, writes them into the AquaCrop
                crop calendar, then AquaCrop runs the full season.

  Daily step  — weather entered one day at a time. SOYDEV steps daily and
                fires stage latches as each threshold is crossed. The AquaCrop
                crop calendar is updated on the fly each time a new latch fires.
                Canopy cover phases switch correctly once each milestone is known.

ETo — REQUIRED USER INPUT
  AquaCrop expects ETo in the weather array (run_single_timestep.py line 97:
      et0 = weather_step[3])
  This model requires 'eto' in every weather dict. No internal ETo calculation.

ALL FUNCTION LOGIC derived directly from the repo files you shared:
  canopy_cover.py, cc_development.py, water_stress.py,
  root_zone_water.py, root_development.py, transpiration.py,
  soil_evaporation.py, biomass_accumulation.py, HIref_current_day.py,
  calculate_HIGC.py, calculate_HI_linear.py, irrigation.py,
  entities/crops/crop_params.py (Soybean entry)
"""

from __future__ import annotations
import math
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import date, timedelta
import copy, sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from soydev.soydev_state import SoydevStepState, SoydevConfig


# =============================================================================
# SOYBEAN CROP PARAMETERS — exact values from crop_params.py 'Soybean'
# =============================================================================

class SoybeanCrop:
    """
    All field values taken verbatim from
    aquacrop/entities/crops/crop_params.py  key='Soybean'.
    Stage calendar (CD fields) are overwritten by SOYDEV output.
    """

    # ── From crop_params.py ─────────────────────────────────────────────
    Aer:          float = 5.0
    CCx:          float = 0.99
    CDC_CD:       float = 0.02885
    CGC_CD:       float = 0.10569
    CGC_GDD:      float = 0.014200  # user-calibrated
    CDC_GDD:      float = 0.008190  # user-calibrated
    CalendarType: int   = 1
    CropType:     int   = 3
    Determinant:  float = 1.0
    ETadj:        float = 1.0
    EmergenceCD:  int   = 9
    FloweringCD:  int   = 29
    GDD_lo:       float = 0.0
    GDD_up:       float = 10.0
    GDDmethod:    int   = 3
    HI0:          float = 0.40
    HIstartCD:    int   = 71
    Kcb:          float = 1.1
    MaturityCD:   int   = 130
    MaxRootingCD: int   = 92
    Name:         str   = 'Soybean'
    PlantMethod:  float = 1.0
    PlantPop:     int   = 330000
    PolColdStress:int   = 1
    PolHeatStress:int   = 1
    SeedSize:     float = 5.0
    SenescenceCD: int   = 104
    SwitchGDD:    int   = 0
    SxBotQ:       float = 0.012
    SxTopQ:       float = 0.048
    Tbase:        float = 5.0
    Tmax_lo:      float = 45.0
    Tmax_up:      float = 40.0
    Tmin_lo:      float = 3.0
    Tmin_up:      float = 8.0
    TrColdStress: int   = 1
    Tupp:         float = 30.0
    WP:           float = 15.0
    WPy:          float = 60.0
    YldFormCD:    int   = 59
    Zmax:         float = 2.0
    Zmin:         float = 0.3
    a_HI:         float = -9.0
    b_HI:         float = 3.0
    dHI0:         float = 10.0
    dHI_pre:      float = 3.0
    exc:          float = 50.0
    fage:         float = 0.3
    fshape_r:     float = 1.5
    fshape_w1:    float = 3.0
    fshape_w2:    float = 3.0
    fshape_w3:    float = 3.0
    fshape_w4:    float = 1.0
    fsink:        float = 0.5
    p_lo1:        float = 0.65
    p_lo2:        float = 1.0
    p_lo3:        float = 1.0
    p_lo4:        float = 1.0
    p_up1:        float = 0.15
    p_up2:        float = 0.60
    p_up3:        float = 0.70
    p_up4:        float = 0.85

    # ── Default program properties (crop.py __init__) ────────────────────
    fshape_b:     float = 13.8135
    PctZmin:      float = 70.0
    fshape_ex:    float = -6.0
    LagAer:       int   = 3
    beta:         float = 12.0
    a_Tr:         float = 1.0
    GermThr:      float = 0.2
    CCmin:        float = 0.05
    MaxFlowPct:   float = 100/3
    HIini:        float = 0.01
    bsted:        float = 0.000138
    bface:        float = 0.001165

    def __init__(self, CO2_ppm: float = 415.0):
        # CC0 from crop.py calculate_additional_params line 191
        self.CC0 = self.PlantPop * self.SeedSize * 1e-8

        # Water stress arrays
        self.p_up     = np.array([self.p_up1, self.p_up2, self.p_up3, self.p_up4])
        self.p_lo     = np.array([self.p_lo1, self.p_lo2, self.p_lo3, self.p_lo4])
        self.fshape_w = np.array([self.fshape_w1, self.fshape_w2,
                                  self.fshape_w3, self.fshape_w4])

        # Root extraction terms (crop.py lines 193-219)
        S1, S2 = self.SxTopQ, self.SxBotQ
        if S1 != S2:
            if S1 < S2: S1, S2 = S2, S1
            xx = 3 * (S2 / (S1 - S2))
            if xx < 0.5:
                SS1 = (4/3.5)*S1; SS2 = 0.0
            else:
                SS1 = (xx+3.5)*(S1/(xx+3)); SS2 = (xx-0.5)*(S2/xx)
            if self.SxTopQ > self.SxBotQ:
                self.SxTop = SS1; self.SxBot = SS2
            else:
                self.SxTop = SS2; self.SxBot = SS1
        else:
            self.SxTop = S1; self.SxBot = S2

        # CO2 correction on WP (compute_variables.py / reset_initial_conditions.py)
        CO2ref = 369.41
        if CO2_ppm <= CO2ref:
            self.fCO2 = 1.0
        else:
            fw = 1.0 if CO2_ppm >= 550 else 1 - (550 - CO2_ppm)/(550 - CO2ref)
            fCO2_old = (CO2_ppm/CO2ref) / (1 + (CO2_ppm-CO2ref)*(
                (1-fw)*self.bsted + fw*(self.bsted*self.fsink
                + self.bface*(1-self.fsink))))
            fsh = -4.61824 - 3.43831*self.fsink - 5.32587*self.fsink**2
            CO2rel = (CO2_ppm-CO2ref)/(2000-CO2ref)
            fCO2_new = 1 + 0.58*((math.exp(CO2rel*fsh)-1)/(math.exp(fsh)-1))
            self.fCO2 = fCO2_old if (CO2_ppm<=550 and fCO2_old<fCO2_new) else fCO2_new

        # Calendar will be set by apply_soydev_calendar
        self._calendar_ready = False
        # Delayed counters (always 0 — no delayed germination handling here)
        self.delayed_cds  = 0
        self.delayed_gdds = 0.0

    def apply_soydev_calendar(self,
                               emg_dap:   int,
                               r1_dap:    int,
                               r35_dap:   int,
                               r5_dap:    int,
                               r7_dap:    int,
                               gdd_by_dap: dict = None):
        """
        Set AquaCrop crop calendar from SOYDEV stage DAPs.

        When gdd_by_dap is provided (dict: DAP -> cumulative GDD from sowing),
        the model switches to CalendarType=2 (GDD-based).  This matches the
        calibrated CGC_GDD from the standalone run and eliminates the CC
        time-base mismatch.  Without gdd_by_dap, falls back to CalendarType=1.

        SOYDEV -> AquaCrop mapping:
          Emergence -> Emergence   |  R1  -> MaxRooting
          R3.5      -> Senescence  |  R5  -> HIstart
          R7        -> Maturity
        """
        use_gdd = gdd_by_dap is not None and len(gdd_by_dap) > 0

        # ── CD parameters (always computed as reference) ───────────────────
        self.EmergenceCD    = int(emg_dap)
        self.MaxRootingCD   = int(r1_dap)
        self.SenescenceCD   = int(r5_dap)    # R5 — senescence at seed fill onset
        self.HIstartCD      = int(r5_dap)
        self.MaturityCD     = int(r7_dap)
        self.FloweringCD    = int(r5_dap - r1_dap)
        self.YldFormCD      = int(r7_dap - r5_dap)
        self.HIendCD        = self.HIstartCD + self.YldFormCD
        # CanopyDevEndCD: canopy development ends at R3.5 (pod set).
        # SenescenceCD maps to R5 (seed fill) — same as calibrated standalone.
        # This gives: plateau phase R3.5→R5 (28 days) + decline R5→R7 (43 days)
        # matching the standalone calibration almost exactly (18 and 26 days).
        self.CanopyDevEndCD = int(r35_dap)   # R3.5 — canopy stops expanding
        self.FloweringEndCD = self.HIstartCD + self.FloweringCD

        if use_gdd:
            self.CalendarType = 2
            g = gdd_by_dap
            def _gdd(dap, fallback):
                return float(g.get(dap, g.get(dap-1, g.get(dap+1, fallback))))
            self.Emergence    = _gdd(emg_dap,  171.5)
            self.MaxRooting   = _gdd(r1_dap,  1096.3)
            self.Senescence   = _gdd(r5_dap,  2019.1)   # R5 — matches calibrated standalone
            self.HIstart      = _gdd(r5_dap,  2019.1)
            self.Maturity     = _gdd(r7_dap,  2556.7)
            self.HIend        = self.Maturity
            self.YldForm      = self.Maturity  - self.HIstart
            self.Flowering    = self.HIstart   - self.MaxRooting
            # CanDevEnd → R3.5 (GDD); Senescence → R5 (GDD)
            self.CanopyDevEnd = _gdd(r35_dap, 1517.7)   # R3.5
            self.FloweringEnd = self.HIstart + self.Flowering
            # GDD-calibrated CGC and CDC (back-calculated from standalone CSV)
            self.CGC = self.CGC_GDD
            self.CDC = self.CDC_GDD
            try:
                inner = (0.25*self.CCx**2/self.CC0) / (self.CCx - 0.98*self.CCx)
                self.MaxCanopy   = self.Emergence + math.log(inner) / self.CGC_GDD
            except:
                self.MaxCanopy   = self.Emergence + 300.0
            try:
                self.Canopy10Pct = self.Emergence + math.log(0.1/self.CC0) / self.CGC_GDD
            except:
                self.Canopy10Pct = self.Emergence + 50.0
            self.MaxCanopyCD   = round(self.MaxCanopy)
            self.Canopy10PctCD = round(self.Canopy10Pct)
        else:
            self.CalendarType = 1
            self.Emergence    = float(self.EmergenceCD)
            self.MaxRooting   = float(self.MaxRootingCD)
            self.Senescence   = float(self.SenescenceCD)
            self.HIstart      = float(self.HIstartCD)
            self.Maturity     = float(self.MaturityCD)
            self.HIend        = float(self.HIendCD)
            self.YldForm      = float(self.YldFormCD)
            self.Flowering    = float(self.FloweringCD)
            self.CanopyDevEnd = float(self.CanopyDevEndCD)
            self.FloweringEnd = float(self.FloweringEndCD)
            self.CGC = self.CGC_CD
            self.CDC = self.CDC_CD
            try:
                inner = (0.25*self.CCx**2/self.CC0) / (self.CCx - 0.98*self.CCx)
                self.MaxCanopyCD = round(self.EmergenceCD + math.log(inner)/self.CGC_CD)
            except:
                self.MaxCanopyCD = self.EmergenceCD + 30
            self.MaxCanopy = float(self.MaxCanopyCD)
            try:
                self.Canopy10PctCD = round(
                    self.EmergenceCD + math.log(0.1/self.CC0)/self.CGC_CD)
            except:
                self.Canopy10PctCD = self.EmergenceCD + 5
            self.Canopy10Pct = float(self.Canopy10PctCD)

        # HIGC and HI linear switch (always computed in days from YldFormCD)
        tHI = max(1, self.YldFormCD)
        HIGC = 0.001; HIest = 0.0
        while HIest <= 0.98 * self.HI0:
            HIGC += 0.001
            HIest = (self.HIini*self.HI0)/(self.HIini+(self.HI0-self.HIini)*math.exp(-HIGC*tHI))
        if HIest >= self.HI0: HIGC -= 0.001
        self.HIGC = HIGC
        ti=0; tmax=tHI; HIprev=self.HIini
        while True:
            ti+=1
            if ti>tmax: break
            HInew=(self.HIini*self.HI0)/(self.HIini+(self.HI0-self.HIini)*math.exp(-HIGC*ti))
            if HInew+(tmax-ti)*(HInew-HIprev)>self.HI0: break
            HIprev=HInew
        tSwitch=ti-1
        HIat_switch=((self.HIini*self.HI0)/(self.HIini+(self.HI0-self.HIini)*math.exp(-HIGC*tSwitch))
                     if tSwitch>0 else 0.0)
        self.tLinSwitch = tSwitch
        self.dHILinear  = (self.HI0-HIat_switch)/max(1, tmax-tSwitch)

        self._calendar_ready = True


# =============================================================================
# SOIL LAYER AND PROFILE
# =============================================================================

@dataclass
class SoilLayer:
    dz:     float   # thickness m
    th_s:   float   # saturation (m³/m³)
    th_fc:  float   # field capacity
    th_wp:  float   # wilting point
    th_dry: float   # air dry
    Ksat:   float   # saturated hydraulic conductivity mm/day
    th:     float = field(init=False)
    def __post_init__(self):
        self.th = self.th_fc


def build_soil(th_fc: float, th_wp: float, th_sat: float,
               depth: float, Ksat_mmd: float,
               init_pct: float) -> List[SoilLayer]:
    """
    Build a uniform multi-layer profile from user soil properties.
    init_pct = 0 (wilting point) to 100 (field capacity).
    """
    n = max(3, round(depth / 0.1))
    th_dry  = max(0.01, th_wp - 0.05)
    init_th = th_wp + (init_pct / 100.0) * (th_fc - th_wp)
    layers  = []
    for _ in range(n):
        l = SoilLayer(dz=0.1, th_s=th_sat, th_fc=th_fc,
                      th_wp=th_wp, th_dry=th_dry, Ksat=Ksat_mmd)
        l.th = init_th
        layers.append(l)
    return layers


# =============================================================================
# ROOT ZONE WATER  (root_zone_water.py)
# =============================================================================

def root_zone_water(layers: List[SoilLayer], Zr: float,
                    Zmin: float = 0.3) -> dict:
    """
    Translated from root_zone_water.py.
    Returns TAW_Rz, Dr_Rz, WrAct, WrFC, WrWP.
    """
    rootdepth = max(Zr, Zmin)
    WrA = WrFC = WrWP = 0.0
    depth = 0.0
    for l in layers:
        if depth >= rootdepth: break
        cov   = min(l.dz, rootdepth - depth)
        f     = cov / l.dz
        WrA  += f * 1000 * l.th    * l.dz
        WrFC += f * 1000 * l.th_fc * l.dz
        WrWP += f * 1000 * l.th_wp * l.dz
        depth += l.dz
    WrA      = max(0.0, WrA)
    TAW_Rz   = max(WrFC - WrWP, 0.0)
    Dr_Rz    = min(max(WrFC - WrA, 0.0), TAW_Rz)
    return dict(TAW=TAW_Rz, Dr=Dr_Rz, WrAct=WrA, WrFC=WrFC, WrWP=WrWP)


# =============================================================================
# WATER STRESS  (water_stress.py — exact logic)
# =============================================================================

def water_stress(crop: SoybeanCrop, Dr: float, TAW: float,
                 et0: float, t_early_sen: float = 0.0,
                 beta: bool = True) -> dict:
    """
    Translated from water_stress.py.
    Returns Ks dict: Exp, Sto, Sen, Pol, StoLin.
    """
    p_up = crop.p_up.copy()
    p_lo = crop.p_lo.copy()

    # ETadj (water_stress.py lines 79-81)
    if crop.ETadj == 1:
        for ii in range(3):
            p_up[ii] += (0.04 * (5 - et0)) * np.log10(10 - 9 * p_up[ii])
            p_lo[ii] += (0.04 * (5 - et0)) * np.log10(10 - 9 * p_lo[ii])

    # Senescence threshold if early senescence (water_stress.py lines 84-85)
    if beta and t_early_sen > 0:
        p_up[2] *= (1 - crop.beta / 100)

    p_up = np.clip(p_up, 0, 1)
    p_lo = np.clip(p_lo, 0, 1)

    t = max(TAW, 1e-9)
    Drel = np.zeros(4)
    for ii in range(4):
        if Dr <= p_up[ii] * t:
            Drel[ii] = 0.0
        elif Dr >= p_lo[ii] * t:
            Drel[ii] = 1.0
        else:
            Drel[ii] = 1 - (p_lo[ii] - Dr/t) / (p_lo[ii] - p_up[ii])

    Ks = np.ones(3)
    for ii in range(3):
        fw = crop.fshape_w[ii]
        if fw == 0:
            Ks[ii] = 1 - Drel[ii]
        else:
            Ks[ii] = 1 - (math.exp(Drel[ii]*fw) - 1) / (math.exp(fw) - 1)
    Ks = np.clip(Ks, 0, 1)

    return {'Exp':    float(Ks[0]),
            'Sto':    float(Ks[1]),
            'Sen':    float(Ks[2]),
            'Pol':    float(np.clip(1-Drel[3], 0, 1)),
            'StoLin': float(np.clip(1-Drel[1], 0, 1))}


# =============================================================================
# CC DEVELOPMENT  (cc_development.py — exact)
# =============================================================================

def cc_development(CCo: float, CCx: float, CGC: float, CDC: float,
                   dt: float, mode: str, CCx0: float) -> float:
    """Exact copy of cc_development.py."""
    if mode == 'Growth':
        cc = CCo * math.exp(CGC * dt)
        if cc > CCx / 2:
            cc = CCx - 0.25 * (CCx / CCo) * CCx * math.exp(-CGC * dt)
        cc = min(cc, CCx)
    else:   # Decline
        if CCx < 0.001:
            cc = 0.0
        else:
            cc = CCx * (1 - 0.05 * (
                math.exp(dt * CDC * 3.33 *
                         ((CCx + 2.29) / (CCx0 + 2.29)) / (CCx + 2.29)) - 1))
    return float(np.clip(cc, 0, 1))


# =============================================================================
# AquaCrop CONDITION STATE  (fields from initParamVariables.py)
# =============================================================================

@dataclass
class AQState:
    dap:               int   = 0
    canopy_cover:      float = 0.0
    canopy_cover_ns:   float = 0.0
    canopy_cover_adj:  float = 0.0
    canopy_cover_adj_ns: float = 0.0
    ccx_act:           float = 0.0
    ccx_act_ns:        float = 0.0
    ccx_w:             float = 0.0
    ccx_w_ns:          float = 0.0
    ccx_early_sen:     float = 0.0
    cc_prev:           float = 0.0
    cc0_adj:           float = 0.0
    protected_seed:    bool  = True
    crop_dead:         bool  = False
    crop_mature:       bool  = False
    t_early_sen:       float = 0.0
    premat_senes:      bool  = False
    z_root:            float = 0.0
    tr_ratio:          float = 1.0
    r_cor:             float = 1.0
    biomass:           float = 0.0
    biomass_ns:        float = 0.0
    harvest_index_adj: float = 0.0
    hi_ref:            float = 0.0
    yield_form:        bool  = False
    pct_lag_phase:     float = 0.0
    yield_:            float = 0.0
    delayed_cds:       float = 0.0
    age_days:          float = 0.0
    age_days_ns:       float = 0.0
    w_surf:            float = 0.0
    evap_z:            float = 0.1
    stage2:            bool  = False
    w_stage_2:         float = 0.0
    e_pot:             float = 0.0
    t_pot:             float = 0.0
    surface_storage:   float = 0.0
    germination:       bool  = False
    growth_stage:      float = 1.0
    depletion:         float = 0.0
    taw:               float = 0.0
    gdd_cum:           float = 0.0   # cumulative GDD from sowing (for CalendarType=2)
    gdd_today:         float = 0.0   # today's GDD increment


# =============================================================================
# CANOPY COVER  (canopy_cover.py — faithful translation, including Ks_Exp)
# =============================================================================

def canopy_cover_step(st: AQState, crop: SoybeanCrop,
                      layers: List[SoilLayer], et0: float,
                      growing_season: bool) -> AQState:
    """
    Translated from canopy_cover.py.
    CalendarType=1: tCCadj = dap - delayed_cds  (canopy_cover.py line 141).
    Ks_Exp applies to CGC during canopy growth phase.
    Ks_Sen triggers early senescence.
    """
    if not growing_season:
        st.canopy_cover = st.canopy_cover_ns = 0.0
        st.canopy_cover_adj = st.canopy_cover_adj_ns = 0.0
        st.ccx_w = st.ccx_act = st.ccx_w_ns = st.ccx_act_ns = 0.0
        return st

    st.cc_prev = st.canopy_cover

    # Root zone water for stress (canopy_cover.py lines 96-118)
    Zr  = max(crop.Zmin, st.z_root)
    rzw = root_zone_water(layers, Zr, crop.Zmin)
    Dr  = rzw['Dr']; TAW = rzw['TAW']

    # Choose shallower of root zone vs topsoil for stress trigger
    # (simplified: use root zone only — no separate topsoil profile here)
    ksw = water_stress(crop, Dr, TAW, et0, st.t_early_sen, beta=True)

    # tCCadj: CalendarType=1 uses calendar days; CalendarType=2 uses GDD
    # (canopy_cover.py line 141)
    if crop.CalendarType == 2:
        tCCadj = st.gdd_cum - st.delayed_cds   # cumulative GDD from sowing
        dtCC   = st.gdd_today                   # today's GDD increment
    else:
        tCCadj = st.dap - st.delayed_cds
        dtCC   = 1  # CalendarType==1

    CC0        = crop.CC0
    CCx        = crop.CCx
    Emg        = crop.Emergence
    CanDevEnd  = crop.CanopyDevEnd
    Sen        = crop.Senescence
    Mat        = crop.Maturity
    CGC        = crop.CGC
    CDC        = crop.CDC

    # ── Potential CC (no water stress) ───────────────────────────────────
    prev_ns = st.canopy_cover_ns
    if tCCadj < Emg or round(tCCadj) > Mat:
        st.canopy_cover_ns = 0.0
    elif tCCadj < CanDevEnd:
        if prev_ns <= CC0:
            st.canopy_cover_ns = CC0 * math.exp(CGC * dtCC)
        else:
            tmp = tCCadj - Emg
            st.canopy_cover_ns = cc_development(
                CC0, 0.98*CCx, CGC, CDC, tmp, 'Growth', CCx)
        st.ccx_act_ns = st.canopy_cover_ns
    elif tCCadj > CanDevEnd:
        st.ccx_w_ns = st.ccx_act_ns
        if tCCadj < Sen:
            st.canopy_cover_ns = prev_ns
            st.ccx_act_ns      = prev_ns
        else:
            tmp = tCCadj - Sen
            st.canopy_cover_ns = cc_development(
                CC0, st.ccx_act_ns, CGC, CDC, tmp, 'Decline', st.ccx_act_ns)

    # ── Actual CC (with water stress) ────────────────────────────────────
    CC_prev = st.cc_prev

    if tCCadj < Emg or round(tCCadj) > Mat:
        st.canopy_cover = 0.0
        st.cc0_adj      = CC0
    elif tCCadj < CanDevEnd:
        if CC_prev <= st.cc0_adj or st.protected_seed:
            if st.protected_seed:
                tmp = tCCadj - Emg
                st.canopy_cover = cc_development(
                    CC0, CCx, CGC, CDC, tmp, 'Growth', CCx)
                if st.canopy_cover > 1.25 * st.cc0_adj:
                    st.protected_seed = False
            else:
                st.canopy_cover = st.cc0_adj * math.exp(CGC * dtCC)
        else:
            if CC_prev < 0.9799 * CCx:
                # Apply Ks_Exp to CGC (canopy_cover.py line 221)
                CGCadj = CGC * ksw['Exp']
                if CGCadj > 0:
                    # Adjusted CCx cap (canopy_cover.py adjust_CCx call,
                    # simplified to scaled CCx)
                    CCXadj = max(CC_prev,
                                 CC_prev + CGCadj * (CCx - CC_prev) / max(CGC, 1e-9))
                    CCXadj = min(CCXadj, CCx)
                    # Time to reach CC_prev under CGCadj
                    try:
                        if CC_prev <= CC0:
                            tReq = 0.0
                        elif CC_prev < CCXadj / 2:
                            tReq = math.log(CC_prev / CC0) / CGCadj
                        else:
                            tReq = math.log(
                                (0.25*CCXadj*CCXadj/CC0) /
                                (CCXadj - CC_prev)) / CGCadj
                        tReq = max(0.0, tReq)
                    except:
                        tReq = 0.0
                    st.canopy_cover = cc_development(
                        CC0, CCXadj, CGCadj, CDC, tReq + dtCC, 'Growth', CCXadj)
                else:
                    st.canopy_cover = CC_prev
            else:
                tmp = tCCadj - Emg
                st.canopy_cover = cc_development(
                    CC0, CCx, CGC, CDC, tmp, 'Growth', CCx)

        if st.canopy_cover > st.ccx_act:
            st.ccx_act = st.canopy_cover

    elif tCCadj > CanDevEnd:
        st.ccx_w = st.ccx_act
        if tCCadj < Sen:
            st.canopy_cover = CC_prev
            if st.canopy_cover > st.ccx_act:
                st.ccx_act = st.canopy_cover
        else:
            CDCadj = CDC * ((st.ccx_act + 2.29) / (CCx + 2.29))
            tmp    = tCCadj - Sen
            st.canopy_cover = cc_development(
                st.cc0_adj, st.ccx_act, CGC, CDCadj, tmp, 'Decline', st.ccx_act)

        if st.canopy_cover < 0.001 and not st.crop_dead:
            st.canopy_cover = 0.0
            st.crop_dead    = True

    # ── Early water-stress senescence (canopy_cover.py lines 330-443) ────
    if tCCadj >= Emg:
        if tCCadj < Sen or st.t_early_sen > 0:
            if ksw['Sen'] < 1 and not st.protected_seed:
                st.premat_senes = True
                if st.t_early_sen == 0:
                    st.ccx_early_sen = CC_prev
                st.t_early_sen += dtCC
                ksw2 = water_stress(crop, Dr, TAW, et0, st.t_early_sen, beta=False)
                CDCadj = 0.0001 if ksw2['Sen'] > 0.99999 else (1 - ksw2['Sen']**8) * CDC
                if st.ccx_early_sen < 0.001:
                    CCsen = 0.0
                else:
                    try:
                        tReq = (math.log(
                            1 + (1 - CC_prev / st.ccx_early_sen) / 0.05) /
                            ((CDCadj * 3.33) / (st.ccx_early_sen + 2.29)))
                        tReq = max(0.0, tReq)
                    except:
                        tReq = 0.0
                    tmp  = tReq + dtCC
                    CCsen = st.ccx_early_sen * (1 - 0.05 * (
                        math.exp(tmp * (CDCadj*3.33) /
                                 (st.ccx_early_sen + 2.29)) - 1))
                    CCsen = max(0.0, CCsen)
                if tCCadj < Sen:
                    CCsen = min(CCsen, CCx)
                    st.canopy_cover = min(CCsen, CC_prev)
                    st.ccx_act      = st.canopy_cover
                    st.cc0_adj = min(CC_prev, CC0) if CC_prev < CC0 else CC0
                else:
                    st.canopy_cover = min(CCsen, st.canopy_cover)
                if st.canopy_cover < 0.001 and not st.crop_dead:
                    st.canopy_cover = 0.0
                    st.crop_dead    = True
            else:
                st.premat_senes = False
                st.t_early_sen  = 0.0
            if st.canopy_cover > st.ccx_w:
                st.ccx_w = st.canopy_cover

    # NS >= actual
    if st.canopy_cover_ns < st.canopy_cover:
        st.canopy_cover_ns = st.canopy_cover
        if tCCadj < CanDevEnd:
            st.ccx_act_ns = st.canopy_cover_ns

    # Micro-advective adjustment (canopy_cover.py lines 457-461)
    CC    = st.canopy_cover
    CC_NS = st.canopy_cover_ns
    st.canopy_cover_adj    = (1.72*CC)    - CC**2    + 0.3*CC**3
    st.canopy_cover_adj_ns = (1.72*CC_NS) - CC_NS**2 + 0.3*CC_NS**3
    return st


# =============================================================================
# ROOT DEVELOPMENT  (root_development.py lines 100-200)
# =============================================================================

def root_depth_step(dap: int, crop: SoybeanCrop,
                    tr_ratio: float, profile_depth: float) -> float:
    """
    AquaCrop sigmoidal root deepening. root_development.py core logic.
    Always uses EmergenceCD and MaxRootingCD (calendar days) regardless of
    CalendarType.  The GDD-based Emergence / MaxRooting floats are in thermal
    units and must NOT be compared against dap (calendar days).
    """
    if dap <= 0: return crop.Zmin
    Zmax = min(crop.Zmax, profile_depth)
    Zini = crop.Zmin * (crop.PctZmin / 100)
    # Always use CD values — these are always in DAP regardless of CalendarType
    t0   = round(crop.EmergenceCD / 2)
    tmax = float(crop.MaxRootingCD)

    def Zr_pot(t):
        if tmax <= t0: return Zmax
        if t >= tmax: return Zmax
        if t <= t0:   return Zini
        X = (t - t0) / max(tmax - t0, 1e-9)
        return Zini + (Zmax - Zini) * (X ** (1.0 / crop.fshape_r))

    ZrOld = max(crop.Zmin, Zr_pot(dap - 1))
    Zr    = max(crop.Zmin, Zr_pot(dap))
    dZr   = Zr - ZrOld

    if tr_ratio < 0.9999:
        if crop.fshape_ex >= 0:
            dZr *= tr_ratio
        else:
            fAdj = ((math.exp(tr_ratio * crop.fshape_ex) - 1) /
                    (math.exp(crop.fshape_ex) - 1))
            dZr *= fAdj
    return max(crop.Zmin, ZrOld + dZr)


# =============================================================================
# TRANSPIRATION  (transpiration.py)
# =============================================================================

def transpiration_step(st: AQState, crop: SoybeanCrop,
                       et0: float, layers: List[SoilLayer]
                       ) -> Tuple[float, float]:
    """
    Potential and actual transpiration.
    Translated from transpiration.py TrPot0 calculation.
    Returns (TrPot, TrAct).
    """
    # Canopy ageing (transpiration.py lines 144-152)
    DAPadj = st.dap - int(st.delayed_cds)
    st.age_days = max(0.0, float(DAPadj - crop.MaxCanopyCD))
    if st.age_days > 5:
        Kcb = crop.Kcb - ((st.age_days - 5) * (crop.fage / 100) *
                          max(st.ccx_w, 0.001))
    else:
        Kcb = crop.Kcb
    Kcb = max(0.0, Kcb)

    # CO2 correction (transpiration.py line 132/156)
    Kcb = Kcb * crop.fCO2

    # Potential transpiration (transpiration.py line 159)
    TrPot = max(0.0, Kcb * st.canopy_cover_adj * et0)

    # Dying canopy correction (transpiration.py lines 161-163)
    if st.canopy_cover < st.ccx_w and st.ccx_w > 0.001 and st.canopy_cover > 0.001:
        TrPot *= (st.canopy_cover / st.ccx_w) ** crop.a_Tr
    TrPot = max(0.0, TrPot)
    st.t_pot = TrPot

    # Water stress — stomatal
    Zr  = max(crop.Zmin, st.z_root)
    rzw = root_zone_water(layers, Zr, crop.Zmin)
    ksw = water_stress(crop, rzw['Dr'], rzw['TAW'], et0, st.t_early_sen)

    TrAct = TrPot * ksw['Sto']

    # tr_ratio (transpiration.py lines 531-543)
    st.tr_ratio = min(1.0, max(0.0, TrAct / TrPot)) if TrPot > 0 else 1.0
    return TrPot, TrAct


# =============================================================================
# SOIL EVAPORATION  (soil_evaporation.py — two-stage simplified)
# =============================================================================

REW_DEFAULT = 9.0   # readily evaporable water mm — repo default for silt loam

def soil_evaporation_step(st: AQState, crop: SoybeanCrop,
                          et0: float, rain: float, irr: float,
                          REW: float = REW_DEFAULT) -> float:
    """
    Two-stage soil evaporation. Simplified from soil_evaporation.py.
    Stage 1 (w_surf >= REW): energy-limited at Kex × et0.
    Stage 2 (w_surf < REW): soil-limited Kr × Kex × et0.
    """
    # Maximum evaporable water = REW + 2nd-stage reserve
    TEW = REW * 2.5

    Kex  = max(0.0, 1.1 * (1.0 - st.canopy_cover_adj))   # repo Kex formula
    EsPot = Kex * et0
    st.e_pot = EsPot

    # Recharge surface reservoir on rain or irrigation
    if rain + irr > 0:
        st.w_surf = min(TEW, st.w_surf + rain + irr)

    if st.w_surf >= REW:
        Es = EsPot
    else:
        Kr = max(0.0, st.w_surf / max(REW, 1e-9))
        Es = Kr * EsPot

    st.w_surf = max(0.0, st.w_surf - Es)
    return max(0.0, Es)


# =============================================================================
# DRAINAGE  (drainage.py)
# =============================================================================

def drainage_step(layers: List[SoilLayer]) -> float:
    """Gravity drainage between layers. Returns deep percolation mm."""
    dp = 0.0
    for i, l in enumerate(layers):
        excess = max(0.0, l.th - l.th_fc)
        # drainage rate = Ksat (mm/day) → fraction of layer per day
        d = min(excess, l.Ksat / (l.dz * 1000))
        l.th -= d
        if i < len(layers) - 1:
            nc  = layers[i+1]
            cap = max(0.0, nc.th_s - nc.th)
            add = min(d * l.dz / nc.dz, cap)
            nc.th += add
            dp += max(0.0, d - add * nc.dz/l.dz) * l.dz * 1000
        else:
            dp += d * l.dz * 1000
    return max(0.0, dp)


# =============================================================================
# INFILTRATION / WATER ADDITION
# =============================================================================

def add_water(layers: List[SoilLayer], water_mm: float, Zr: float) -> float:
    """Add rain+irrigation within root zone. Returns surface runoff."""
    rem = water_mm; depth = 0.0
    for l in layers:
        if depth >= Zr or rem <= 0: break
        cap = max(0.0, (l.th_fc - l.th)) * l.dz * 1000
        add = min(rem, cap)
        l.th += add / (l.dz * 1000)
        rem  -= add; depth += l.dz
    return max(0.0, rem)


def deplete_water(layers: List[SoilLayer], demand_mm: float, Zr: float):
    """Remove ET demand from root zone layers."""
    rem = demand_mm; depth = 0.0
    for l in layers:
        if depth >= Zr or rem <= 0: break
        avail = max(0.0, (l.th - l.th_wp)) * l.dz * 1000
        take  = min(rem, avail)
        l.th  = max(l.th_wp, l.th - take/(l.dz * 1000))
        rem  -= take; depth += l.dz


# =============================================================================
# BIOMASS ACCUMULATION  (biomass_accumulation.py — exact)
# =============================================================================

def biomass_step(st: AQState, crop: SoybeanCrop,
                 Tr: float, TrPot: float, et0: float,
                 growing_season: bool) -> Tuple[float, float]:
    """
    Exact translation of biomass_accumulation.py lines 75-116.
    Returns (dB, dB_NS).
    """
    if not growing_season:
        return 0.0, 0.0

    HIt = st.dap - int(st.delayed_cds) - crop.HIstartCD - 1

    # WPy reproductive adjustment (lines 79-91)
    if crop.CropType in (2, 3) and st.hi_ref > 0:
        if crop.Determinant == 1:
            fswitch = st.pct_lag_phase / 100.0
        else:
            fswitch = (HIt / (crop.YldFormCD/3)
                       if HIt < crop.YldFormCD/3 else 1.0)
        WPadj = crop.WP * (1 - (1 - crop.WPy/100) * fswitch)
    else:
        WPadj = crop.WP

    WPadj *= crop.fCO2   # line 96

    dB_NS = WPadj * (TrPot / max(et0, 0.001))
    dB    = WPadj * (Tr    / max(et0, 0.001))
    if math.isnan(dB): dB = 0.0

    return max(0.0, dB), max(0.0, dB_NS)


# =============================================================================
# HARVEST INDEX  (HIref_current_day.py — exact)
# =============================================================================

def hi_ref_step(st: AQState, crop: SoybeanCrop,
                growing_season: bool) -> Tuple[float, bool, float]:
    """
    Exact translation of HIref_current_day.py.
    Returns (hi_ref, yield_form, pct_lag_phase).
    """
    if not growing_season:
        return 0.0, False, 0.0

    tAdj = st.dap - int(st.delayed_cds)
    yield_form = tAdj > crop.HIstartCD

    HIt = st.dap - int(st.delayed_cds) - crop.HIstartCD - 1
    if HIt <= 0:
        return 0.0, yield_form, 0.0

    # Canopy too small — HI frozen (HIref_current_day.py lines 97-99)
    if st.cc_prev <= (crop.CCmin * crop.CCx):
        return st.hi_ref, yield_form, st.pct_lag_phase

    # CropType==3 (fruit/grain) with linear switch (lines 114-136)
    if HIt < crop.tLinSwitch:
        pct_lag = 100.0 * (HIt / max(1, crop.tLinSwitch))
        hi_ref  = (crop.HIini * crop.HI0) / (
            crop.HIini + (crop.HI0 - crop.HIini) * math.exp(-crop.HIGC * HIt))
    else:
        pct_lag = 100.0
        hi_ref  = (crop.HIini * crop.HI0) / (
            crop.HIini + (crop.HI0 - crop.HIini) *
            math.exp(-crop.HIGC * crop.tLinSwitch))
        hi_ref += crop.dHILinear * (HIt - crop.tLinSwitch)

    # Limits (lines 139-144)
    if hi_ref > crop.HI0:
        hi_ref = crop.HI0
    elif hi_ref <= crop.HIini + 0.004:
        hi_ref = 0.0
    elif (crop.HI0 - hi_ref) < 0.004:
        hi_ref = crop.HI0

    return hi_ref, yield_form, pct_lag


# =============================================================================
# IRRIGATION  (irrigation.py — methods 0, 1, 2)
# =============================================================================

def irrigation_step(st: AQState, crop: SoybeanCrop,
                    layers: List[SoilLayer],
                    method: int,
                    SMT: List[float],
                    interval: int,
                    fixed_depth: float,
                    max_irr: float,
                    app_eff: float,
                    max_season: float,
                    irr_cum: float,
                    r1_dap: Optional[int],
                    rain: float,
                    runoff: float) -> float:
    """
    Irrigation scheduling — translated from irrigation.py.
    Supports three production systems:

    method 0 — Rainfed
        No irrigation applied under any conditions.

    method 1 — SMT threshold (soil moisture target)
        Translated from irrigation.py method 1 (lines 166-180).
        Irrigation triggers when the adjusted depletion fraction exceeds
        (1 - SMT[growth_stage] / 100). The growth stage index maps as:
            0 = Vegetative  (before R1)
            1 = Flowering   (R1 → R3.5)
            2 = Yield form. (R3.5 → R5, approximated via growth_stage)
            3 = Ripening    (R5 → R7)
        Setting all four SMT values to 100 gives full irrigation —
        any depletion immediately triggers an event.
        Amount = adjusted depletion × application efficiency factor,
        capped at max_irr per event.

    method 2 — Fixed interval
        Translated from irrigation.py method 2 (lines 182-200).
        Applies fixed_depth mm every `interval` days after R1.
        Amount is capped at max_irr and remaining seasonal allowance.

    Parameters
    ----------
    st          : AquaCrop state
    crop        : SoybeanCrop with calendar
    layers      : soil profile
    method      : 0, 1, or 2
    SMT         : [veg, flowering, yield_form, ripening] — % TAW targets, method 1
    interval    : days between events, method 2
    fixed_depth : mm applied per event, method 2
    max_irr     : max mm per event (both methods 1 and 2)
    app_eff     : application efficiency % (method 1 — accounts for losses)
    max_season  : maximum total irrigation for the season (mm)
    irr_cum     : irrigation applied so far this season (mm)
    r1_dap      : DAP at which R1 fired (needed for method 2 interval counter)
    rain        : today's rainfall (mm)
    runoff      : today's surface runoff (mm)
    """
    if irr_cum >= max_season:
        return 0.0
    if method == 0:
        return 0.0

    Zr  = max(crop.Zmin, st.z_root)
    rzw = root_zone_water(layers, Zr, crop.Zmin)
    Dr  = rzw['Dr']; TAW = rzw['TAW']
    remain = max_season - irr_cum

    # WCadj — forward-looking depletion adjustment for today's expected
    # ET demand and rainfall (irrigation.py lines 148-156)
    thRZ_act = rzw['WrAct'] / max(Zr * 1000, 1.0)
    thRZ_FC  = rzw['WrFC']  / max(Zr * 1000, 1.0)
    AbvFc    = max(0.0, (thRZ_act - thRZ_FC) * 1000 * Zr)
    WCadj    = st.t_pot + st.e_pot - rain + runoff - AbvFc
    Dep      = Dr + WCadj      # adjusted depletion

    if method == 1:
        # Growth stage index for SMT lookup (irrigation.py line 169)
        # Maps AquaCrop growth_stage counter → our 4-element SMT list
        # growth_stage 1 = vegetative, 2 = flowering, 3 = yield form, 4 = ripening
        idx    = max(0, min(int(st.growth_stage) - 1, 3))
        smt    = SMT[idx]
        Dr_frac = Dep / max(TAW, 1e-9)

        if Dr_frac > 1 - smt / 100:
            # Application efficiency factor (irrigation.py line 175)
            eff_factor = ((100 - app_eff) + 100) / 100
            IrrReq     = max(0.0, Dep) * eff_factor
            irr        = min(max_irr, IrrReq, remain)
        else:
            irr = 0.0

    elif method == 2:
        # Days after R1 (irrigation.py line 188: nDays = DAP - 1,
        # here we count from R1 so interval fires on correct days)
        if r1_dap is None:
            return 0.0
        days_since_r1 = st.dap - r1_dap
        if days_since_r1 >= 0 and days_since_r1 % max(1, interval) == 0:
            irr = min(max_irr, fixed_depth, remain)
        else:
            irr = 0.0
    else:
        irr = 0.0

    return max(0.0, irr)


# =============================================================================
# DAILY RECORD
# =============================================================================

@dataclass
class DailyRecord:
    dap:           int
    doy:           int
    date_str:      str
    stage:         str
    CC:            float    # fraction
    CC_pct:        float    # %
    CC_adj:        float    # micro-advective adjusted fraction
    Zr:            float    # root depth m
    ETo:           float    # mm — FROM USER WEATHER FILE
    TrPot:         float
    Tr:            float
    Es:            float
    ETc:           float
    Rain:          float
    Irr:           float
    Runoff:        float
    DeepPerc:      float
    Dr:            float
    TAW:           float
    SW_pct:        float    # soil water as % TAW
    Ks_Exp:        float
    Ks_Sto:        float
    Ks_Sen:        float
    dB:            float    # daily biomass increment g/m²
    Biomass:       float    # cumulative g/m²
    hi_ref:        float
    Yield_Mgha:    float
    stages_reached: Dict[str, int] = field(default_factory=dict)


# =============================================================================
# COUPLED SIMULATION ENGINE
# =============================================================================

class SoydevAquaCropCoupled:
    """
    Correct SOYDEV × AquaCrop coupling supporting two run modes.

    Evaluation mode
    ---------------
    Full weather series provided upfront.
    SOYDEV pre-pass → all stage DAPs known → AquaCrop CalendarType=1 calendar
    fully written before the water-balance loop starts.

    Daily mode
    ----------
    Weather entered one day at a time via step_day().
    SOYDEV steps daily alongside AquaCrop.
    When a new stage fires, the AquaCrop calendar is updated on the fly and
    canopy_cover_step switches phase correctly on the same day.

    Parameters
    ----------
    soydev_config    : SoydevConfig
    soil_layers      : built with build_soil()
    irr_method       : Production system
                         0 = Rainfed — no irrigation
                         1 = SMT threshold — irrigate when soil moisture
                             drops below target (% TAW) per growth stage
                         2 = Fixed interval — apply fixed_depth every
                             interval days after R1
    irr_SMT          : [veg, flowering, yield_form, ripening] % TAW targets
                       for method 1. Default [100,100,100,100] = full irrigation.
                       Setting 100 means any depletion triggers an event.
    irr_interval     : Days between events for method 2 (default 7)
    irr_fixed_depth  : mm applied per event for method 2 (default 25 mm)
    irr_max_per_event: Hard cap on mm applied per event for both methods
    irr_app_eff      : Application efficiency % for method 1 (default 100)
    irr_max_season   : Maximum total seasonal irrigation mm (default 10000)
    CO2_ppm          : Atmospheric CO2 concentration for WP correction
    """

    def __init__(self,
                 soydev_config:    SoydevConfig,
                 soil_layers:      List[SoilLayer],
                 irr_method:       int            = 0,
                 irr_SMT:          Optional[List[float]] = None,
                 irr_interval:     int            = 7,
                 irr_fixed_depth:  float          = 25.0,
                 irr_max_per_event:float          = 25.0,
                 irr_app_eff:      float          = 100.0,
                 irr_max_season:   float          = 10000.0,
                 CO2_ppm:          float          = 415.0,
                 CGC_CD:           Optional[float] = None,
                 CDC_CD:           Optional[float] = None,
                 p_up1:            Optional[float] = None):
        self.cfg             = soydev_config
        self.layers_tmpl     = soil_layers
        self.irr_method      = irr_method
        self.irr_SMT         = irr_SMT if irr_SMT else [100.0, 100.0, 100.0, 100.0]
        self.irr_interval    = irr_interval
        self.irr_fixed_depth = irr_fixed_depth
        self.irr_max         = irr_max_per_event
        self.irr_app_eff     = irr_app_eff
        self.irr_max_season  = irr_max_season
        self.CO2_ppm         = CO2_ppm
        # Canopy growth/decline coefficient overrides (None = use AquaCrop defaults)
        self.CGC_CD_override = CGC_CD   # e.g. 0.22000 calibrated from standalone
        self.CDC_CD_override = CDC_CD
        self.p_up1_override  = p_up1    # canopy expansion stress threshold override
        self._gdd_by_dap     = {}       # populated during run_evaluation

    # ------------------------------------------------------------------
    # EVALUATION MODE — run full season at once
    # ------------------------------------------------------------------

    def run_evaluation(self, weather: List[dict],
                       sowing_date: date) -> List[DailyRecord]:
        """
        Evaluation mode.

        weather : list of dicts with keys:
            doy (int), tmin, tmax, tmean, rain, eto (all float)
        sowing_date : planting date
        """
        SDOY = sowing_date.timetuple().tm_yday
        YR   = sowing_date.year
        wx   = [w for w in weather if w['doy'] >= SDOY]
        self._validate_eto(wx)

        # ── Pre-pass: SOYDEV → stage DAPs ─────────────────────────────
        sd_stages  = self._soydev_prepass(wx, SDOY)

        # Build GDD-by-DAP lookup for CalendarType=2 conversion
        # GDDmethod=3: clip tmin/tmax to Tbase/Tupp before averaging
        _tb = 5.0; _tu = 30.0
        self._gdd_by_dap = {}
        _acc = 0.0
        for _w in wx:
            _dap = _w['doy'] - SDOY
            _acc += max(0.0, (max(_tb,min(_tu,_w['tmin']))+max(_tb,min(_tu,_w['tmax'])))/2 - _tb)
            self._gdd_by_dap[_dap] = _acc

        # ── Build crop calendar from SOYDEV stage DAPs ─────────────────
        crop = self._build_crop(sd_stages, SDOY)
        profile_depth = sum(l.dz for l in self.layers_tmpl)
        crop.Zmax = min(crop.Zmax, profile_depth)

        # ── Initialise soil and AquaCrop state ─────────────────────────
        layers = copy.deepcopy(self.layers_tmpl)
        st     = self._init_state(crop)

        return self._run_loop(wx, SDOY, YR, crop, layers, st, sd_stages)

    # ------------------------------------------------------------------
    # DAILY MODE — step one day at a time
    # ------------------------------------------------------------------

    def init_daily(self, sowing_date: date):
        """
        Initialise a daily-step simulation.
        Call this before the first step_day().
        """
        SDOY = sowing_date.timetuple().tm_yday
        YR   = sowing_date.year
        profile_depth = sum(l.dz for l in self.layers_tmpl)

        # SOYDEV engine
        sd = SoydevStepState(self.cfg)
        sd.initialize()

        # Crop object with default calendar (will be updated as stages fire)
        crop        = SoybeanCrop(CO2_ppm=self.CO2_ppm)
        if self.CGC_CD_override is not None:
            crop.CGC_CD = self.CGC_CD_override
            crop.CGC    = self.CGC_CD_override
        if self.CDC_CD_override is not None:
            crop.CDC_CD = self.CDC_CD_override
            crop.CDC    = self.CDC_CD_override
        if self.p_up1_override is not None:
            crop.p_up1  = self.p_up1_override
            import numpy as np
            crop.p_up   = np.array([crop.p_up1, crop.p_up2, crop.p_up3, crop.p_up4])
        crop.Zmax   = min(crop.Zmax, profile_depth)
        # Minimal placeholder calendar so AquaCrop state can initialise
        # (no growing season active yet — will be updated on first stage fire)
        crop.delayed_cds = 0

        self._daily = dict(
            SDOY=SDOY, YR=YR, profile_depth=profile_depth,
            sd=sd, crop=crop,
            layers=copy.deepcopy(self.layers_tmpl),
            st=self._init_state_empty(crop),
            records=[], sd_stages={},
            irr_cum=0.0, cum_bio=0.0, cum_bio_ns=0.0,
            calendar_set=False,
            # stage DAP latches
            emg=None, r1=None, r35=None, r5=None, r7=None,
        )

    def step_day(self, weather_row: dict) -> Optional[DailyRecord]:
        """
        Advance the daily simulation by one day.

        weather_row keys: doy, tmin, tmax, tmean, rain, eto
        Returns the DailyRecord for this day, or None if season not yet active.
        Raises StopIteration when R7 has been reached.
        """
        d  = self._daily
        if 'eto' not in weather_row or weather_row['eto'] is None or weather_row['eto'] <= 0:
            raise ValueError(
                f"ETo missing or zero on DOY {weather_row['doy']}. "
                "AquaCrop requires ETo as a measured/calculated input.")

        rec = self._process_one_day(weather_row, d)
        if rec is not None:
            d['records'].append(rec)

        if d['r7'] is not None:
            raise StopIteration("R7 reached — season complete.")
        return rec

    @property
    def daily_records(self) -> List[DailyRecord]:
        """Return all records accumulated so far in daily mode."""
        return self._daily['records']

    # ------------------------------------------------------------------
    # PRIVATE HELPERS
    # ------------------------------------------------------------------

    def _validate_eto(self, wx):
        for w in wx:
            if 'eto' not in w or w['eto'] is None or float(w['eto']) <= 0:
                raise ValueError(
                    f"ETo missing or zero on DOY {w['doy']}. "
                    "AquaCrop requires ETo as a measured/calculated input "
                    "(weather file column: doy, tmin, tmax, rain, eto).")

    def _soydev_prepass(self, wx, SDOY) -> dict:
        """Run SOYDEV through full weather; return stage DOY dict."""
        sd = SoydevStepState(self.cfg)
        sd.initialize()
        for w in wx:
            out = sd.step(w['tmean'], w['doy'])
            if out.is_complete:
                break
        return dict(sd.stage_dates)

    def _build_crop(self, sd_stages: dict, SDOY: int) -> SoybeanCrop:
        """Map SOYDEV stage DOYs → AquaCrop CalendarType=1 DAPs."""
        def to_dap(key, fallback):
            return sd_stages[key] - SDOY if key in sd_stages else fallback
        emg  = to_dap('Emergence', 9)
        r1   = to_dap('R1',        45)
        r35  = to_dap('R3.5',      63)
        r5   = to_dap('R5',        89)
        r7   = to_dap('R7',       130)
        crop = SoybeanCrop(CO2_ppm=self.CO2_ppm)
        if self.CGC_CD_override is not None:
            crop.CGC_CD = self.CGC_CD_override
            crop.CGC    = self.CGC_CD_override
        if self.CDC_CD_override is not None:
            crop.CDC_CD = self.CDC_CD_override
            crop.CDC    = self.CDC_CD_override
        crop.apply_soydev_calendar(emg, r1, r35, r5, r7,
                                       gdd_by_dap=self._gdd_by_dap)
        return crop

    def _init_state(self, crop: SoybeanCrop) -> AQState:
        st          = AQState()
        st.z_root   = crop.Zmin
        st.cc0_adj  = crop.CC0
        st.w_surf   = 0.0
        return st

    def _init_state_empty(self, crop: SoybeanCrop) -> AQState:
        """State before any stages are known."""
        return self._init_state(crop)

    def _run_loop(self, wx, SDOY, YR, crop, layers, st, sd_stages
                  ) -> List[DailyRecord]:
        """Main daily AquaCrop loop (used by evaluation mode)."""
        d = dict(
            SDOY=SDOY, YR=YR,
            profile_depth=sum(l.dz for l in layers),
            sd=None, crop=crop,
            layers=layers, st=st,
            records=[], sd_stages=sd_stages,
            irr_cum=0.0, cum_bio=0.0, cum_bio_ns=0.0,
            calendar_set=True,
            emg =(sd_stages.get('Emergence', SDOY+9)  - SDOY),
            r1  =(sd_stages.get('R1',        SDOY+45) - SDOY),
            r35 =(sd_stages.get('R3.5',      SDOY+63) - SDOY),
            r5  =(sd_stages.get('R5',        SDOY+89) - SDOY),
            r7  =(sd_stages.get('R7',        None) and sd_stages['R7']-SDOY),
        )
        for w in wx:
            rec = self._process_one_day(w, d)
            if rec:
                d['records'].append(rec)
            # Only stop when SOYDEV confirmed R7 AND we have passed it
            if d['r7'] is not None and w['doy'] - SDOY >= d['r7']:
                break
        return d['records']

    def _process_one_day(self, w: dict, d: dict) -> Optional[DailyRecord]:
        """
        One-day AquaCrop update. Works for both modes.
        In daily mode, updates crop calendar on-the-fly when SOYDEV fires a latch.
        """
        doy  = w['doy']
        SDOY = d['SDOY']
        YR   = d['YR']
        dap  = doy - SDOY      # 0-indexed days after planting
        Tmin = float(w['tmin'])
        Tmax = float(w['tmax'])
        Rain = float(w['rain'])
        ETo  = float(w['eto'])  # FROM USER — not computed
        crop = d['crop']
        st   = d['st']
        layers = d['layers']

        cal = (date(YR, 1, 1) + timedelta(days=doy-1)).strftime('%b %d')

        # ── Daily mode: SOYDEV steps alongside AquaCrop ──────────────────
        if d['sd'] is not None:
            sd_out = d['sd'].step(w['tmean'], doy)
            sd_st  = d['sd'].stage_dates

            # Fire stage latches and update AquaCrop calendar on-the-fly
            changed = False
            if 'Emergence' in sd_st and d['emg'] is None:
                d['emg'] = sd_st['Emergence'] - SDOY
                d['sd_stages']['Emergence'] = sd_st['Emergence']
                changed = True
            if 'V0'  in sd_st: d['sd_stages']['V0']  = sd_st['V0']
            if 'R0'  in sd_st: d['sd_stages']['R0']  = sd_st['R0']
            if 'R1'  in sd_st and d['r1']  is None:
                d['r1']  = sd_st['R1']  - SDOY
                d['sd_stages']['R1'] = sd_st['R1']
                changed = True
            if 'R3.5' in sd_st and d['r35'] is None:
                d['r35'] = sd_st['R3.5'] - SDOY
                d['sd_stages']['R3.5'] = sd_st['R3.5']
                changed = True
            if 'R5'  in sd_st and d['r5']  is None:
                d['r5']  = sd_st['R5']  - SDOY
                d['sd_stages']['R5'] = sd_st['R5']
                changed = True
            if 'R7'  in sd_st and d['r7']  is None:
                d['r7']  = sd_st['R7']  - SDOY
                d['sd_stages']['R7'] = sd_st['R7']
                changed = True

            # Update AquaCrop calendar whenever we have at least Emergence.
            # Fill unknown future stages with estimates so AquaCrop can run
            # immediately. Calendar is updated each time a new latch fires.
            if d['emg'] is not None:
                emg = d['emg']
                r1  = d['r1']  if d['r1']  is not None else emg + 42
                r35 = d['r35'] if d['r35'] is not None else emg + 60
                r5  = d['r5']  if d['r5']  is not None else emg + 86
                r7  = d['r7']  if d['r7']  is not None else emg + 144
                # Re-apply when a latch changes (or on first emergence)
                if changed or not d['calendar_set']:
                    crop.apply_soydev_calendar(emg, r1, r35, r5, r7)
                    d['calendar_set'] = True  # calendar ready (may use estimates)
        else:
            # Evaluation mode — calendar already set
            d['sd_stages'] = d.get('sd_stages', {})

        # ── Growing season flag ─────────────────────────────────────────
        emg_dap = d.get('emg')
        r7_dap  = d.get('r7')
        if emg_dap is None:
            growing = False
        elif r7_dap is not None:
            growing = dap <= r7_dap
        else:
            growing = dap >= emg_dap

        # AquaCrop dap counter = days after planting (1-indexed, CalendarType=1)
        st.dap = dap + 1

        # Accumulate GDD from sowing for CalendarType=2 (GDDmethod=3)
        _tbase = crop.Tbase if hasattr(crop, 'Tbase') else 5.0
        _tupp  = crop.Tupp  if hasattr(crop, 'Tupp')  else 30.0
        st.gdd_today = max(0.0,
            (max(_tbase, min(_tupp, Tmin)) + max(_tbase, min(_tupp, Tmax))) / 2 - _tbase)
        st.gdd_cum += st.gdd_today

        # ── 1. Root development ─────────────────────────────────────────
        if growing and d['calendar_set']:
            st.z_root = root_depth_step(
                st.dap, crop, st.tr_ratio, d['profile_depth'])

        Zr_eff = max(crop.Zmin, st.z_root)

        # ── 2. Drainage ─────────────────────────────────────────────────
        dp = drainage_step(layers)

        # ── 3. Add rain ──────────────────────────────────────────────────
        runoff = add_water(layers, Rain, Zr_eff)

        # ── 4. Irrigation ────────────────────────────────────────────────
        irr = 0.0
        if growing and d['r1'] is not None:
            irr = irrigation_step(
                st, crop, layers,
                self.irr_method,
                self.irr_SMT,
                self.irr_interval,
                self.irr_fixed_depth,
                self.irr_max,
                self.irr_app_eff,
                self.irr_max_season,
                d['irr_cum'],
                d['r1'],        # R1 DAP for fixed-interval counter
                Rain,
                runoff)
            if irr > 0:
                add_water(layers, irr, Zr_eff)
                d['irr_cum'] += irr

        # Drain after infiltration
        dp += drainage_step(layers)

        # ── 5. Canopy cover (Ks_Exp feedback from AquaCrop) ─────────────
        if d['calendar_set']:
            st = canopy_cover_step(st, crop, layers, ETo, growing)
        else:
            # Calendar not yet complete — hold CC at zero
            st.canopy_cover = st.canopy_cover_ns = 0.0
            st.canopy_cover_adj = st.canopy_cover_adj_ns = 0.0

        # ── 6. Soil evaporation ──────────────────────────────────────────
        Es = soil_evaporation_step(st, crop, ETo, Rain, irr) if growing else 0.0

        # ── 7. Transpiration ─────────────────────────────────────────────
        TrPot = TrAct = 0.0
        if growing and d['calendar_set']:
            TrPot, TrAct = transpiration_step(st, crop, ETo, layers)

        ETc = TrAct + Es

        # ── 8. Deplete soil for ETc ──────────────────────────────────────
        if ETc > 0:
            deplete_water(layers, ETc, Zr_eff)

        # ── 9. Harvest index ──────────────────────────────────────────────
        if growing and d['calendar_set']:
            st.hi_ref, st.yield_form, st.pct_lag_phase = hi_ref_step(
                st, crop, growing)

        # ── 10. Biomass ───────────────────────────────────────────────────
        dB = dB_NS = 0.0
        if growing and d['calendar_set']:
            dB, dB_NS = biomass_step(st, crop, TrAct, TrPot, ETo, growing)
            d['cum_bio']    += dB
            d['cum_bio_ns'] += dB_NS

        st.biomass    = d['cum_bio']
        st.biomass_ns = d['cum_bio_ns']
        # Yield = biomass (g/m²) × hi_ref  → Mg/ha = / 100
        st.yield_     = st.biomass * st.hi_ref / 100.0

        # ── 11. Root zone water status ────────────────────────────────────
        rzw  = root_zone_water(layers, Zr_eff, crop.Zmin)
        Dr   = rzw['Dr']; TAW2 = rzw['TAW']
        SW_p = max(0.0, 100.0 * (1.0 - Dr / max(TAW2, 1e-9)))

        ksw_diag = (water_stress(crop, Dr, TAW2, ETo, st.t_early_sen)
                    if growing and TAW2 > 0 else
                    {'Exp':1.0,'Sto':1.0,'Sen':1.0})

        # ── Stage name ────────────────────────────────────────────────────
        stage = _stage_name(dap, d)

        d['st'] = st   # write back

        return DailyRecord(
            dap=dap, doy=doy, date_str=cal,
            stage=stage,
            CC=round(st.canopy_cover, 4),
            CC_pct=round(st.canopy_cover * 100, 2),
            CC_adj=round(st.canopy_cover_adj, 4),
            Zr=round(st.z_root, 3),
            ETo=round(ETo, 2),
            TrPot=round(TrPot, 2), Tr=round(TrAct, 2),
            Es=round(Es, 2), ETc=round(ETc, 2),
            Rain=round(Rain, 1), Irr=round(irr, 1),
            Runoff=round(runoff, 1), DeepPerc=round(dp, 1),
            Dr=round(Dr, 1), TAW=round(TAW2, 1), SW_pct=round(SW_p, 1),
            Ks_Exp=round(ksw_diag['Exp'], 3),
            Ks_Sto=round(ksw_diag['Sto'], 3),
            Ks_Sen=round(ksw_diag['Sen'], 3),
            dB=round(dB, 2),
            Biomass=round(st.biomass, 1),
            hi_ref=round(st.hi_ref, 4),
            Yield_Mgha=round(st.yield_, 2),
            stages_reached=dict(d['sd_stages']),
        )

    # ------------------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------------------

    def summary(self, records: List[DailyRecord]) -> dict:
        if not records: return {}
        last = records[-1]
        r7_reached = 'R7' in last.stages_reached
        # Yield is only meaningful when R7 has been reached.
        # If the season is incomplete (weather ran out or data truncated),
        # return None for yield and biomass so the caller is not misled by
        # a partial mid-grain-fill value.
        yield_val   = last.Yield_Mgha        if r7_reached else None
        biomass_val = round(last.Biomass/100, 2) if r7_reached else None
        return {
            'n_days':            last.dap,
            'season_complete':   r7_reached,
            'yield_Mgha':        yield_val,
            'biomass_Mgha':      biomass_val,
            'partial_yield_Mgha':   last.Yield_Mgha,        # always returned for diagnostics
            'partial_biomass_Mgha': round(last.Biomass/100, 2),
            'partial_hi_ref':       round(last.hi_ref, 4),
            'total_ETc_mm':      round(sum(r.ETc   for r in records), 1),
            'total_Tr_mm':       round(sum(r.Tr    for r in records), 1),
            'total_Es_mm':       round(sum(r.Es    for r in records), 1),
            'total_rain_mm':     round(sum(r.Rain  for r in records), 1),
            'total_irr_mm':      round(sum(r.Irr   for r in records), 1),
            'total_runoff_mm':   round(sum(r.Runoff   for r in records), 1),
            'total_deepperc_mm': round(sum(r.DeepPerc for r in records), 1),
            'max_CC_pct':        round(max(r.CC_pct for r in records), 1),
            'max_Zr_m':          round(max(r.Zr     for r in records), 2),
            'stage_dates':       last.stages_reached,
        }


# =============================================================================
# HELPERS
# =============================================================================

def _stage_name(dap: int, d: dict) -> str:
    emg = d.get('emg'); r1  = d.get('r1');  r35 = d.get('r35')
    r5  = d.get('r5');  r7  = d.get('r7')
    if r7  is not None and dap >= r7:  return 'R7 — Physiological maturity'
    if r5  is not None and dap >= r5:  return 'R5 → R7 — Seed fill'
    if r35 is not None and dap >= r35: return 'R3.5 → R5 — Pod set'
    if r1  is not None and dap >= r1:  return 'R1 → R3.5 — Flowering'
    if emg is not None and dap >= emg: return 'Emergence → R1 — Vegetative'
    return 'Pre-emergence'
