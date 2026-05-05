"""
soydev_state.py
===============
Stateful daily SOYDEV stepper for use inside AquaCrop's day-by-day loop.

Design principle:
  Each day, AquaCrop calls soydev_state.step(Tmean, doy) which advances
  SOYDEV's internal development by one day and returns:
    - current_stage   : string name of the current growth stage
    - dev_fraction    : continuous 0.0 (emergence) → 1.0 (R7) development fraction
    - phase_fraction  : 0→1 progress within the current phase
    - is_complete     : True when R7 is reached

  This dev_fraction is then consumed by the coupling layer
  (cc_root_hi_mapper.py) to drive AquaCrop's canopy, root, and HI calculations.

SOYDEV phases simulated (Fig. 1, Setiyono et al. 2007):
  Phase 0: Sowing → Emergence      (thermal time, Eq. 1)
  Phase 1: Emergence → V0          (temperature only, Table 2)
  Phase 2: V0 → R0                 (photoperiod only, 6.0° solar elev.)
  Phase 3: R0 → R1                 (temperature only)
  Phase 4: R1 → R3.5               (temperature * photoperiod, 0.83°)
  Phase 5: R3.5 → R5               (temperature * photoperiod, 0.83°)
  Phase 6: R5 → R7                 (temperature * photoperiod, 0.83°)
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
from datetime import date

from soydev.soydev_core import (
    daylength_hours, fT_beta, fP_beta, daily_rate,
    chronological_function, CF_COEFFS, CARDINAL_TEMPS,
    v0_r0_params, r0_r1_rmax, r1_r5_params, r1_r7_params,
)


# =============================================================================
# STAGE DEFINITIONS
# Each entry: (name, global_df_start, global_df_end)
# dev_fraction (DF) boundaries define where each stage sits on the 0→1 scale.
# These are derived from observed stage duration ratios in Table 3 and the
# cultivar × sowing date experiment results (Section 3).
#
# DF scale:
#   0.00 = emergence
#   0.10 = V0 (cotyledon)
#   0.25 = R0 (end floral induction)
#   0.40 = R1 (first flower)        ← key reproductive anchor
#   0.55 = R3.5 (mid-pod elongation) ← peak canopy / start senescence
#   0.70 = R5 (beginning seed)       ← HIstart
#   1.00 = R7 (physiological maturity)
# =============================================================================

STAGE_DF_BOUNDS: Dict[str, Tuple[float, float]] = {
    "Emergence"    : (0.00, 0.10),
    "V0"           : (0.10, 0.25),
    "R0"           : (0.25, 0.40),
    "R1"           : (0.40, 0.55),
    "R3.5"         : (0.55, 0.70),
    "R5"           : (0.70, 1.00),
}

# Named stages for output reporting
STAGE_NAMES = ["Sowing", "Emergence", "V0", "R0", "R1", "R3.5", "R5", "R7"]


@dataclass
class SoydevConfig:
    """
    Configuration for a SOYDEV simulation run.
    All parameters sourced from Setiyono et al. (2007).
    """
    MG:              float          # Maturity group rating (0.8–4.2 per paper)
    stem_type:       str   = "indeterminate"   # 'indeterminate' or 'semi-determinate'
    lat_deg:         float = 41.0   # Latitude (decimal degrees)
    sowing_depth_cm: float = 3.5    # Sowing depth (cm) for emergence module

    # Cardinal temperature overrides (None = use Table 2 defaults)
    Tmin_emg:  Optional[float] = None
    Topt_emg:  Optional[float] = None
    Tmax_emg:  Optional[float] = None
    Tmin_r0r1: Optional[float] = None
    Topt_r0r1: Optional[float] = None
    Tmax_r0r1: Optional[float] = None
    Tmin_r1r5: Optional[float] = None
    Topt_r1r5: Optional[float] = None
    Tmax_r1r5: Optional[float] = None
    Tmin_r1r7: Optional[float] = None
    Topt_r1r7: Optional[float] = None
    Tmax_r1r7: Optional[float] = None

    # Rmax overrides — None = use MG-formula value (default)
    # Set to calibrate individual phases against observed stage dates.
    Rmax_r1r7: Optional[float] = None   # R5→R7 grain fill phase (/day)

    def emg_cardinals(self) -> Tuple[float, float, float]:
        """Table 2: Emergence-V1 cardinal temperatures."""
        d = CARDINAL_TEMPS["emg_v1"]
        return (
            self.Tmin_emg  if self.Tmin_emg  is not None else d[0],
            self.Topt_emg  if self.Topt_emg  is not None else d[1],
            self.Tmax_emg  if self.Tmax_emg  is not None else d[2],
        )

    def r0r1_cardinals(self) -> Tuple[float, float, float]:
        """Table 2: R0-R1 cardinal temperatures."""
        d = CARDINAL_TEMPS["r0_r1"]
        return (
            self.Tmin_r0r1 if self.Tmin_r0r1 is not None else d[0],
            self.Topt_r0r1 if self.Topt_r0r1 is not None else d[1],
            self.Tmax_r0r1 if self.Tmax_r0r1 is not None else d[2],
        )

    def r1r5_cardinals(self) -> Tuple[float, float, float]:
        """Table 2: R1-R5 cardinal temperatures."""
        d = CARDINAL_TEMPS["r1_r5"]
        return (
            self.Tmin_r1r5 if self.Tmin_r1r5 is not None else d[0],
            self.Topt_r1r5 if self.Topt_r1r5 is not None else d[1],
            self.Tmax_r1r5 if self.Tmax_r1r5 is not None else d[2],
        )

    def r1r7_cardinals(self) -> Tuple[float, float, float]:
        """Table 2: R1-R7 cardinal temperatures."""
        d = CARDINAL_TEMPS["r1_r7"]
        return (
            self.Tmin_r1r7 if self.Tmin_r1r7 is not None else d[0],
            self.Topt_r1r7 if self.Topt_r1r7 is not None else d[1],
            self.Tmax_r1r7 if self.Tmax_r1r7 is not None else d[2],
        )


@dataclass
class SoydevDayOutput:
    """Output from a single day's SOYDEV step."""
    day_num:        int            # Days since sowing (1-based)
    doy:            int            # Day of year
    current_stage:  str            # Current named stage
    dev_fraction:   float          # Global DF: 0.0 (emergence) → 1.0 (R7)
    phase_fraction: float          # Progress within current phase (0→1)
    is_complete:    bool           # True when R7 reached
    stage_dates:    Dict[str, int] # DOY of completed stages so far
    # Photoperiod and temperature response values (useful for diagnostics)
    fT:             float = 0.0
    fP:             float = 0.0
    daylength:      float = 0.0


class SoydevStepState:
    """
    Stateful SOYDEV engine for use inside AquaCrop's daily simulation loop.

    Usage:
        soydev = SoydevStepState(config)
        soydev.initialize()
        for each day:
            output = soydev.step(Tmean, doy)
            dev_fraction = output.dev_fraction
            # pass dev_fraction to AquaCrop coupling layer

    Ref: Fig. 1 (Setiyono et al. 2007) — five main phases (a-e).
    """

    PHASES = [
        # (name,        use_temp, use_photo, solar_elev)
        ("emergence",   True,     False,     None),    # thermal time Eq.1
        ("V0",          True,     False,     None),    # Emergence→V0, Table 2
        ("R0",          False,    True,      -6.00),   # V0→R0, civil twilight -6.0°
        ("R1",          True,     False,     None),    # R0→R1, post-induction
        ("R3.5",        True,     True,      -0.83),   # R1→R3.5, sun on horizon -0.83°
        ("R5",          True,     True,      -0.83),   # R3.5→R5
        ("R7",          True,     True,      -0.83),   # R1→R7 maturity
    ]

    def __init__(self, config: SoydevConfig):
        self.cfg = config
        self._phase_idx  = 0       # current phase index into PHASES
        self._phase_accum= 0.0     # cumulative rate within current phase
        self._day_num    = 0
        self._complete   = False
        self._stage_doys: Dict[str, int] = {}

        # Emergence sub-state (Eq. 1)
        self._att_total  = 0.0     # total thermal time since sowing (Tb=5°C)
        self._ra_reached = False   # radicle appearance flag
        self._att_ra     = 0.0     # thermal time since radicle appearance
        self._emerged    = False

        # V-stage node tracking (Eq. 5, 6)
        self._node_count   = 0.0
        self._days_after_vd= 0
        self._vd_triggered = False  # VD = onset of CF

        # Pre-compute MG-based parameters (Figs. 11, 12)
        self._setup_phase_params()

    def _setup_phase_params(self):
        """Pre-compute all MG-based and cardinal temp parameters."""
        cfg = self.cfg
        MG  = cfg.MG

        # Rmax values (Figs. 11, 12)
        self._Rmax_emg_v0 = 0.1990            # Table 2: Emergence-V0
        self._Rmax_emg_v1 = 0.1194            # Table 2: Emergence-V1
        Rmax_v0r0, Popt_v0r0, Pcrt_v0r0 = v0_r0_params(MG)
        self._Rmax_v0r0   = Rmax_v0r0
        self._Popt_v0r0   = Popt_v0r0
        self._Pcrt_v0r0   = Pcrt_v0r0
        self._Rmax_r0r1   = r0_r1_rmax(MG)
        Rmax_r1r5, Popt_r1r5, Pcrt_r1r5 = r1_r5_params(MG)
        self._Rmax_r1r5   = Rmax_r1r5
        self._Popt_r1r5   = Popt_r1r5
        self._Pcrt_r1r5   = Pcrt_r1r5
        # R3.5 is a mid-phase within R1→R5 (mid-phase coeff=0.613, Table 2 footnote)
        self._Rmax_r3_5   = Rmax_r1r5 / 0.613
        Rmax_r1r7, Popt_r1r7, Pcrt_r1r7 = r1_r7_params(MG)
        # Apply calibrated override if provided, otherwise use MG formula
        self._Rmax_r1r7   = cfg.Rmax_r1r7 if cfg.Rmax_r1r7 is not None else Rmax_r1r7
        self._Popt_r1r7   = Popt_r1r7
        self._Pcrt_r1r7   = Pcrt_r1r7

        # Cardinal temps
        self._Tmin_emg, self._Topt_emg, self._Tmax_emg = cfg.emg_cardinals()
        Tv1 = CARDINAL_TEMPS["v1_vn"]
        self._Tmin_vn, self._Topt_vn, self._Tmax_vn = Tv1
        self._Tmin_r0r1, self._Topt_r0r1, self._Tmax_r0r1 = cfg.r0r1_cardinals()
        self._Tmin_r1r5, self._Topt_r1r5, self._Tmax_r1r5 = cfg.r1r5_cardinals()
        self._Tmin_r1r7, self._Topt_r1r7, self._Tmax_r1r7 = cfg.r1r7_cardinals()

        # rNA,max for node appearance (Fig. 13 — representative values)
        if cfg.stem_type == "semi-determinate":
            self._rNA_max = 0.42
        else:
            self._rNA_max = 0.43

    def initialize(self):
        """Reset all state. Call before each simulation run."""
        self._phase_idx   = 0
        self._phase_accum = 0.0
        self._day_num     = 0
        self._complete    = False
        self._stage_doys  = {}
        self._att_total   = 0.0
        self._ra_reached  = False
        self._att_ra      = 0.0
        self._emerged     = False
        self._node_count  = 0.0
        self._days_after_vd = 0
        self._vd_triggered  = False

    def step(self, Tmean: float, doy: int) -> SoydevDayOutput:
        """
        Advance simulation by one day.

        Args:
            Tmean : Mean daily temperature (°C)
            doy   : Day of year (1–365)

        Returns:
            SoydevDayOutput with dev_fraction and all diagnostic fields.
        """
        self._day_num += 1
        fT_val = 0.0
        fP_val = 0.0
        dl     = 0.0

        # ----------------------------------------------------------------
        # PHASE 0: Sowing → Emergence (Eq. 1, Section 2.3)
        # ----------------------------------------------------------------
        if self._phase_idx == 0:
            Tb = 5.0  # Table 2
            if not self._ra_reached:
                # Step 1: Radicle appearance at 40 °C·days (Section 2.3)
                self._att_total += max(0.0, Tmean - Tb)
                if self._att_total >= 40.0:
                    self._ra_reached = True
            else:
                # Step 2: Hypocotyl elongation, Eq. (1)
                self._att_ra += max(0.0, Tmean - Tb)
                a, b, Hmax = 0.0128, 4.57, 5.0
                HL = Hmax * (1.0 - math.exp(-(a * self._att_ra**b)))
                emg_thresh = self.cfg.sowing_depth_cm + 0.6  # Section 2.3
                self._phase_accum = min(1.0, HL / emg_thresh)
                if HL > emg_thresh:
                    self._emerged = True
                    self._stage_doys["Emergence"] = doy
                    self._advance_phase()

        # ----------------------------------------------------------------
        # PHASE 1: Emergence → V0 (temperature only, Table 2 Emg-V0 row)
        # ----------------------------------------------------------------
        elif self._phase_idx == 1:
            fT_val = fT_beta(Tmean, self._Tmin_emg, self._Topt_emg, self._Tmax_emg)
            r = self._Rmax_emg_v0 * fT_val  # Eq. (2), f(P)=1
            self._phase_accum += r
            if self._phase_accum >= 1.0:
                self._stage_doys["V0"] = doy
                self._advance_phase()

        # ----------------------------------------------------------------
        # PHASE 2: V0 → R0 (photoperiod only, solar elev 6.0°, Section 2.3)
        # f(T) = 1 because post-induction is temperature-driven,
        # but floral INDUCTION itself is photoperiod-driven (Section 2.3)
        # ----------------------------------------------------------------
        elif self._phase_idx == 2:
            dl    = daylength_hours(self.cfg.lat_deg, doy, -6.0)   # civil twilight
            fP_val= fP_beta(dl, self._Popt_v0r0, self._Pcrt_v0r0)
            r     = self._Rmax_v0r0 * fP_val  # Eq. (2), f(T)=1
            self._phase_accum += r
            if self._phase_accum >= 1.0:
                self._stage_doys["R0"] = doy
                self._advance_phase()

        # ----------------------------------------------------------------
        # PHASE 3: R0 → R1 (temperature only, post-induction, Table 2)
        # ----------------------------------------------------------------
        elif self._phase_idx == 3:
            fT_val = fT_beta(Tmean, self._Tmin_r0r1, self._Topt_r0r1, self._Tmax_r0r1)
            r = self._Rmax_r0r1 * fT_val  # Eq. (2), f(P)=1
            self._phase_accum += r
            if self._phase_accum >= 1.0:
                self._stage_doys["R1"] = doy
                self._advance_phase()

        # ----------------------------------------------------------------
        # PHASE 4: R1 → R3.5  (T*P, solar elev 0.83°, Fig. 1d, Table 2)
        # Mid-phase within R1→R5; Rmax = Rmax_R1R5 / 0.613 (Table 2 footnote)
        # ----------------------------------------------------------------
        elif self._phase_idx == 4:
            fT_val = fT_beta(Tmean, self._Tmin_r1r5, self._Topt_r1r5, self._Tmax_r1r5)
            dl     = daylength_hours(self.cfg.lat_deg, doy, -0.83)  # upper limb on horizon
            fP_val = fP_beta(dl, self._Popt_r1r5, self._Pcrt_r1r5)
            r      = self._Rmax_r3_5 * fT_val * fP_val  # Eq. (2)
            self._phase_accum += r
            if self._phase_accum >= 1.0:
                self._stage_doys["R3.5"] = doy
                self._advance_phase()

        # ----------------------------------------------------------------
        # PHASE 5: R3.5 → R5 (T*P, solar elev 0.83°, remainder of R1→R5)
        # ----------------------------------------------------------------
        elif self._phase_idx == 5:
            fT_val = fT_beta(Tmean, self._Tmin_r1r5, self._Topt_r1r5, self._Tmax_r1r5)
            dl     = daylength_hours(self.cfg.lat_deg, doy, -0.83)
            fP_val = fP_beta(dl, self._Popt_r1r5, self._Pcrt_r1r5)
            r      = self._Rmax_r1r5 * fT_val * fP_val  # Eq. (2)
            self._phase_accum += r
            if self._phase_accum >= 1.0:
                self._stage_doys["R5"] = doy
                self._advance_phase()

        # ----------------------------------------------------------------
        # PHASE 6: R5 → R7 (T*P, solar elev 0.83°, Fig. 1e, Table 2)
        # Maturity main phase runs from R1 in paper; here split at R5 for
        # better AquaCrop HI alignment. Rmax re-calibrated from R1 base.
        # ----------------------------------------------------------------
        elif self._phase_idx == 6:
            fT_val = fT_beta(Tmean, self._Tmin_r1r7, self._Topt_r1r7, self._Tmax_r1r7)
            dl     = daylength_hours(self.cfg.lat_deg, doy, -0.83)
            fP_val = fP_beta(dl, self._Popt_r1r7, self._Pcrt_r1r7)
            r      = self._Rmax_r1r7 * fT_val * fP_val  # Eq. (2)
            self._phase_accum += r
            if self._phase_accum >= 1.0:
                self._stage_doys["R7"] = doy
                self._complete = True
                self._phase_accum = 1.0

        # ----------------------------------------------------------------
        # Compute continuous global dev_fraction
        # ----------------------------------------------------------------
        df = self._compute_dev_fraction()

        # ----------------------------------------------------------------
        # V-stage node tracking (Eq. 5, 6) — runs alongside main phases
        # VD triggered at R1 (Phase 3→4 transition) per Section 2.3
        # ----------------------------------------------------------------
        if self._phase_idx >= 4 and not self._vd_triggered:
            self._vd_triggered = True
        if self._emerged and self._phase_idx in (1, 2, 3, 4, 5):
            if not self._vd_triggered:
                CF = 1.0
            else:
                CF = chronological_function(self._days_after_vd, self.cfg.stem_type)
                self._days_after_vd += 1
            fT_node = fT_beta(Tmean, *CARDINAL_TEMPS["v1_vn"])
            self._node_count += self._rNA_max * fT_node * CF  # Eq. (5)

        current_stage = self._current_stage_name()
        phase_frac = min(1.0, self._phase_accum)

        return SoydevDayOutput(
            day_num        = self._day_num,
            doy            = doy,
            current_stage  = current_stage,
            dev_fraction   = df,
            phase_fraction = phase_frac,
            is_complete    = self._complete,
            stage_dates    = dict(self._stage_doys),
            fT             = fT_val,
            fP             = fP_val,
            daylength      = dl if dl > 0 else daylength_hours(self.cfg.lat_deg, doy, -0.83),
        )

    def _advance_phase(self):
        """Move to the next phase and reset accumulator."""
        self._phase_idx   += 1
        self._phase_accum  = 0.0

    def _compute_dev_fraction(self) -> float:
        """
        Map current phase and within-phase accumulation to global DF (0→1).
        DF boundaries defined in STAGE_DF_BOUNDS above.
        """
        bounds = [
            (0.00, 0.10),   # Phase 0: Sowing → Emergence
            (0.10, 0.25),   # Phase 1: Emergence → V0
            (0.25, 0.40),   # Phase 2: V0 → R0
            (0.40, 0.55),   # Phase 3: R0 → R1
            (0.55, 0.65),   # Phase 4: R1 → R3.5
            (0.65, 0.70),   # Phase 5: R3.5 → R5
            (0.70, 1.00),   # Phase 6: R5 → R7
        ]
        if self._complete:
            return 1.0
        idx = min(self._phase_idx, len(bounds) - 1)
        lo, hi = bounds[idx]
        frac = min(1.0, max(0.0, self._phase_accum))
        return lo + frac * (hi - lo)

    def _current_stage_name(self) -> str:
        phase_map = {
            0: "Sowing→Emergence",
            1: "Emergence→V0",
            2: "V0→R0 (Floral Induction)",
            3: "R0→R1 (Post-Induction)",
            4: "R1→R3.5 (Pod Set)",
            5: "R3.5→R5 (Seed Set)",
            6: "R5→R7 (Grain Fill→Maturity)",
        }
        if self._complete:
            return "R7 (Mature)"
        return phase_map.get(self._phase_idx, "Unknown")

    @property
    def node_count(self) -> float:
        """Cumulative main stem node count. Ref: Eq. (5), (6)."""
        return self._node_count

    @property
    def stage_dates(self) -> Dict[str, int]:
        """DOY of each completed stage."""
        return dict(self._stage_doys)
