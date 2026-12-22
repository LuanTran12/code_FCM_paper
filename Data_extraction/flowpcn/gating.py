"""Fixed gates for Flow cytometry data processing and chromosome-equivalent conversion."""

from __future__ import annotations

from pathlib import Path
import warnings

import flowkit as fk
import numpy as np
import pandas as pd

#Device specific. modify if using a different flow cytometer or filter set.
FSC_CHANNEL = "FSC - 456/51 - D2"
SSC_CHANNEL = "SSC - 773/56 - A1"
ASPECT_FSC_CHANNEL = "Aspect Ratio_FSC - 456/51 - D2"
ASPECT_SSC_CHANNEL = "Aspect Ratio_SSC - 773/56 - A1"
DRAQ5_CHANNEL = "375 / 642 - 702/87 - B6"
SYTO9_CHANNEL = "488 / 594 - 528/46 - C3"
PI_CHANNEL = "532 / 561 - 702/87 - D6"

DRAQ5_BACTERIA_VERTICES = (
    (4283.213, 149796.360), (781.698, 11570.669),
    (434.470, 255.783), (3223.953, 355.555),
    (8577.639, 1920.499), (21425.394, 12366.457),
    (68890.905, 126848.167),
)
DRAQ5_SINGLET_VERTICES = (
    (1994.868, 1.001), (1356.405, 0.962), (943.206, 0.800),
    (846.771, 0.539), (1173.728, 0.284), (1994.868, 0.205),
    (3230.877, 0.269), (4751.659, 0.490), (4314.834, 0.795),
    (3230.877, 0.942),
)

REACTOR_DRAQ5_BACTERIA_VERTICES = (
    (3500.0, 55000.0), (1419.0, 12784.0),
    (1000.0, 364.0), (5715.0, 458.0),
    (15140.0, 2122.0), (37789.0, 13854.0),
    (61948.0, 94824.0),
)
REACTOR_DRAQ5_SINGLET_VERTICES = (
    (2766.310, 0.994), (1899.949, 0.956), (1329.051, 0.797),
    (1212.682, 0.532), (1640.854, 0.278), (2817.474, 0.202),
    (4537.256, 0.262), (6606.209, 0.486), (6083.268, 0.792),
    (4537.256, 0.937),
)
BACLIGHT_BACTERIA_VERTICES = (
    (6322.000, 76634.924), (898.156, 15252.604),
    (1126.000, 364.000), (5751.000, 458.000),
    (15140.000, 2122.000), (37789.000, 13854.000),
    (61984.000, 94824.000),
)


def _series(frame: pd.DataFrame, channel: str) -> pd.Series:
    values = frame[channel]
    if isinstance(values, pd.DataFrame):
        values = values.iloc[:, 0]
    return pd.to_numeric(values, errors="coerce").astype(float)


def build_draq5_gating_strategy(
    *,
    fsc_channel: str = FSC_CHANNEL,
    ssc_channel: str = SSC_CHANNEL,
    aspect_fsc_channel: str = ASPECT_FSC_CHANNEL,
    aspect_ssc_channel: str = ASPECT_SSC_CHANNEL,
    dna_channel: str = DRAQ5_CHANNEL,
    aspect_range: tuple[float, float] = (0.01, 0.99),
    bacteria_vertices=DRAQ5_BACTERIA_VERTICES,
    singlet_vertices=DRAQ5_SINGLET_VERTICES,
    bacteria_fsc_max: float = 10000,
    bacteria_ssc_min: float = 500,
    dna_fsc_min: float = 500,
    dna_signal_min: float = 1000,
) -> fk.GatingStrategy:
    """Build the four fixed-cell gates used in Methods: Flow cytometry data processing."""
    strategy = fk.GatingStrategy()
    aspect_fsc = fk.Dimension(aspect_fsc_channel, range_min=aspect_range[0], range_max=aspect_range[1])
    aspect_ssc = fk.Dimension(aspect_ssc_channel, range_min=aspect_range[0], range_max=aspect_range[1])
    strategy.add_gate(fk.gates.RectangleGate("aspect", dimensions=[aspect_fsc, aspect_ssc]), gate_path=("root",))
    fsc = fk.Dimension(fsc_channel, range_max=bacteria_fsc_max)
    ssc = fk.Dimension(ssc_channel, range_min=bacteria_ssc_min)
    strategy.add_gate(
        fk.gates.PolygonGate("bacteria", dimensions=[fsc, ssc], vertices=list(bacteria_vertices)),
        gate_path=("root", "aspect"),
    )
    strategy.add_gate(
        fk.gates.PolygonGate("singlets", dimensions=[fsc, aspect_fsc], vertices=list(singlet_vertices)),
        gate_path=("root", "aspect", "bacteria"),
    )
    strategy.add_gate(
        fk.gates.RectangleGate(
            "dna_positive",
            dimensions=[fk.Dimension(fsc_channel, range_min=dna_fsc_min), fk.Dimension(dna_channel, range_min=dna_signal_min)],
        ),
        gate_path=("root", "aspect", "bacteria", "singlets"),
    )
    return strategy


def gated_draq5_values(
    fcs_path: str | Path,
    strategy: fk.GatingStrategy | None = None,
    *,
    dna_channel: str = DRAQ5_CHANNEL,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Return gated positive DNA fluorescence and acquisition metadata."""
    sample = fk.Sample(str(fcs_path), filename_as_id=True)
    result = (strategy or build_draq5_gating_strategy(dna_channel=dna_channel)).gate_sample(sample)
    membership = result.get_gate_membership("dna_positive")
    values = _series(sample.as_dataframe(source="raw").loc[membership], dna_channel).to_numpy(float)
    values = values[np.isfinite(values) & (values > 0)]
    try:
        volume = float(sample.metadata.get("vol", np.nan))
    except (TypeError, ValueError):
        volume = np.nan
    return values, {
        "cell_count": int(result.get_gate_count("bacteria")),
        "positive_count": int(result.get_gate_count("dna_positive")),
        "volume_nl": volume,
    }


def build_pisyto9_gating_strategy(
    noise_gate: str = "syto9_and_pi",
    *,
    fsc_channel: str = FSC_CHANNEL,
    ssc_channel: str = SSC_CHANNEL,
    aspect_fsc_channel: str = ASPECT_FSC_CHANNEL,
    aspect_ssc_channel: str = ASPECT_SSC_CHANNEL,
    syto9_channel: str = SYTO9_CHANNEL,
    pi_channel: str = PI_CHANNEL,
    aspect_range: tuple[float, float] = (0.01, 0.99),
    syto9_min: float = 500,
    pi_min: float = 100,
    bacteria_vertices=BACLIGHT_BACTERIA_VERTICES,
    bacteria_fsc_max: float = 10000,
    bacteria_ssc_min: float = 500,
) -> fk.GatingStrategy:
    """Build the viability-dye noise and bacteria gates.

    ``noise_gate="syto9_and_pi"`` requires both fluorescence signals and is
    the default manuscript workflow. Use ``pi_only`` only when the SYTO9
    signal is not available for a sample.
    """
    if noise_gate not in {"syto9_and_pi", "pi_only"}:
        raise ValueError("noise_gate must be 'syto9_and_pi' or 'pi_only'.")
    strategy = fk.GatingStrategy()
    aspect_fsc = fk.Dimension(aspect_fsc_channel, range_min=aspect_range[0], range_max=aspect_range[1])
    aspect_ssc = fk.Dimension(aspect_ssc_channel, range_min=aspect_range[0], range_max=aspect_range[1])
    strategy.add_gate(fk.gates.RectangleGate("aspect", dimensions=[aspect_fsc, aspect_ssc]), gate_path=("root",))
    fluorescence = [fk.Dimension(pi_channel, range_min=pi_min)]
    if noise_gate == "syto9_and_pi":
        fluorescence.insert(0, fk.Dimension(syto9_channel, range_min=syto9_min))
    strategy.add_gate(fk.gates.RectangleGate("fluorescence_prefilter", dimensions=fluorescence), gate_path=("root", "aspect"))
    strategy.add_gate(
        fk.gates.PolygonGate(
            "bacteria",
            dimensions=[fk.Dimension(fsc_channel, range_max=bacteria_fsc_max), fk.Dimension(ssc_channel, range_min=bacteria_ssc_min)],
            vertices=list(bacteria_vertices),
        ),
        gate_path=("root", "aspect", "fluorescence_prefilter"),
    )
    return strategy


def gated_pisyto9_scatter(
    fcs_path: str | Path,
    strategy: fk.GatingStrategy | None = None,
    *,
    noise_gate: str = "syto9_and_pi",
    fsc_channel: str = FSC_CHANNEL,
    ssc_channel: str = SSC_CHANNEL,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    """Return gated FSC and SSC values and acquisition metadata."""
    sample = fk.Sample(str(fcs_path), filename_as_id=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"flowutils\.transforms")
        sample.apply_transform(fk.transforms.LogTransform(param_t=262144, param_m=4.5))
    result = (strategy or build_pisyto9_gating_strategy(noise_gate=noise_gate)).gate_sample(sample)
    gated = sample.as_dataframe(source="raw").loc[result.get_gate_membership("bacteria")]
    fsc = _series(gated, fsc_channel).to_numpy(float)
    ssc = _series(gated, ssc_channel).to_numpy(float)
    valid = np.isfinite(fsc) & np.isfinite(ssc)
    try:
        volume = float(sample.metadata.get("vol", np.nan))
    except (TypeError, ValueError):
        volume = np.nan
    return fsc[valid], ssc[valid], {"cell_count": int(result.get_gate_count("bacteria")), "volume_nl": volume}


def cell_concentration(cell_count: float, acquisition_volume_nl: float, dilution_correction: float = 1.0) -> float:
    """Convert gated events to events mL-1 using an explicit multiplicative dilution correction."""
    if acquisition_volume_nl <= 0 or dilution_correction <= 0:
        raise ValueError("Acquisition volume and dilution correction must be positive.")
    return float(cell_count / acquisition_volume_nl * 1e6 * dilution_correction)
