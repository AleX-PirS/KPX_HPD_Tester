"""Input-referred display only. Never used to choose NUM, G, GAIN or stop scans.

Nominal simulation values are not a measured transfer calibration of the complete
analogue chain. The conversion of a voltage difference is signed; an absolute
comparator DC voltage is not a collected charge.
"""
import numpy as np

ELEMENTARY_CHARGE_C = 1.602176634e-19
INJECTION_CAPACITANCE_F = 10e-15
# Values explicitly labelled on user's typical simulation graph, plus two
# approximate visually read points. Do not interpolate a nonmonotonic code curve.
NOMINAL_GAIN = {0: 80., 4: 27., 8: 24.37, 12: 15.04, 15: 10.4, 17: 17.24, 31: 8.}
GAIN_MODES = {"UHGM": (8,24.37,10000), "HGM": (17,17.24,20000),
              "LGM": (12,15.04,30000), "ULGM": (15,10.4,40000)}
INJECTION_E_PER_MV = INJECTION_CAPACITANCE_F * .001 / ELEMENTARY_CHARGE_C


def charge_context(gain_code):
    gain = NOMINAL_GAIN.get(gain_code)
    return dict(gain_code=gain_code, gain_mv_per_ke=gain,
                source="typical_CSA_simulation_approximate_from_graph" if gain_code in (0,4,31)
                else "typical_CSA_simulation_labelled" if gain is not None else "unavailable",
                injection_capacitance_ff=10., injection_capacitance_source="nominal_design_user",
                voltage_reference="noise_center_for_selected_curve; common_target_for_matrix_thresholds",
                note="Nominal CSA gain; complete analog path gain and C_inj not calibrated; not traceable ENC.")


def context_from_meta(meta):
    if "charge_context" in meta:
        return meta["charge_context"]
    code = meta.get("limits",{}).get("gain")
    return charge_context(code)


def factor(meta):
    gain = context_from_meta(meta).get("gain_mv_per_ke")
    return 1000./gain if gain is not None and np.isfinite(gain) and gain>0 else np.nan


def input_e(delta_mv):
    return np.asarray(delta_mv,dtype=float)*INJECTION_E_PER_MV


def equivalent_e(delta_mv, meta):
    return np.asarray(delta_mv,dtype=float)*factor(meta)


def finite_scalar(value):
    try:
        return float(value) if np.isfinite(float(value)) else np.nan
    except (ValueError,TypeError):
        return np.nan


def charge_columns(frame, meta, filename):
    """Add explicit derived columns; raw mV and G are unchanged."""
    f = factor(meta)
    out = frame.copy()
    # Only signed differences, widths and uncertainties. Absolute DC values
    # are not converted without an explicit reference.
    direct = {"width_mv":"enc_est_e", "median_sigma_mv":"median_enc_est_e",
              "sigma_mv":"enc_est_e", "uncertainty_mv":"uncertainty_est_e",
              "width_10_90_mv":"width_10_90_est_e", "std_mv":"std_est_e",
              "rmse_mv":"rmse_est_e", "mae_mv":"mae_est_e", "bias_mv":"bias_est_e",
              "median_abs_mv":"median_abs_est_e", "p95_mv":"p95_est_e",
              "p99_mv":"p99_est_e", "max_abs_mv":"max_abs_est_e",
              "common_mv":"common_est_e", "adjacent_rmse_mv":"adjacent_rmse_est_e"}
    for src,dst in direct.items():
        if src in out: out[dst] = out[src]*f
    if "target_mv" in out:
        for src in ("accepted_mv","center_mv","fit_mv","mean_mv","predicted_mv"):
            if src in out: out[src.removesuffix("_mv")+"_relative_target_est_e"]=(out[src]-out["target_mv"])*f
    if "gain_mv_per_mv" in out:
        out["measured_slope_mv_per_ke_nominal_cinj"]=out["gain_mv_per_mv"]*1000./INJECTION_E_PER_MV
    if filename.startswith("scurves/"):
        for src in ("amplitude_mv","applied_mv","nominal_mv"):
            if src in out: out[src.removesuffix("_mv")+"_injected_e"]=input_e(out[src])
        if "width_10_90_mv" in out:
            # Gaussian CDF only: 10--90 percent span = 2.5631 sigma.
            out["scurve_sigma_est_e"]=out["width_10_90_mv"]*f/2.5631031311
    # A scalar reference per curve is explicit in the exported analysis table.
    # Older saved examples lacking a verified noise center intentionally have no
    # charge axis; do not silently use zero volts.
    if "noise_center_mv" in out:
        for src in ("voltage_mv","v50_mv","v10_mv","v90_mv"):
            if src in out: out[src.removesuffix("_mv")+"_relative_noise_est_e"]=(out[src]-out["noise_center_mv"])*f
    if any(c.endswith("_e") for c in out.columns):
        ctx=context_from_meta(meta)
        out["charge_gain_code"]=ctx.get("gain_code")
        out["charge_gain_mv_per_ke"]=ctx.get("gain_mv_per_ke")
        out["charge_gain_source"]=ctx.get("source")
    return out

VOLTAGE_CENTERS = ("threshold","forecast","peak_center","centroid_center","strict_fit")
VOLTAGE_SPANS = ("error","width","width_positive","width_negative")


def charge_view(data, pixel_index):
    """Project one monitor snapshot, without changing arrays used by analysis."""
    f=factor(data.get("meta",{}))
    target=finite_scalar(data.get("target"))
    old=data.get("layers",{})
    layers=dict(old)
    for name in VOLTAGE_CENTERS:
        if name in old: layers[name]=(np.asarray(old[name],float)-target)*f
    for name in VOLTAGE_SPANS:
        if name in old: layers[name]=np.asarray(old[name],float)*f
    noise=finite_scalar(old["threshold"][pixel_index]) if pixel_index>=0 and "threshold" in old else np.nan
    # Prefer the independent controlled noise fit for the displayed NUM map.
    ref=noise if np.isfinite(noise) else target
    ref_label="центр шума" if np.isfinite(noise) else "цель калибровки" if np.isfinite(target) else "нет опоры"
    volts=[(finite_scalar(v)-ref)*f for v in data.get("voltage",[])]
    curves=dict(data.get("curve",{}))
    curves["samples"]=[(g,(finite_scalar(v)-ref)*f,r,c) for g,v,r,c in curves.get("samples",[])]
    for name in ("measured","forecast"):
        if curves.get(name) is not None: curves[name]=(np.asarray(curves[name],float)-target)*f
    curves["target"]=0. if np.isfinite(target) and np.isfinite(f) else np.nan
    if curves.get("signal_detail"):
        detail=dict(curves["signal_detail"])
        for name in ("v10","v50","v90"):
            detail[name]=(np.asarray(detail[name],float)-ref)*f
        curves["signal_detail"]=detail
    table=dict(data.get("reference_table",{}))
    if "center" in table: table["center"]=(np.asarray(table["center"],float)-target)*f
    stats=dict(data.get("stats",{}))
    for k in ("mean","median"):
        if k in stats: stats[k]=(finite_scalar(stats[k])-target)*f
    if "rms" in stats and "mean" in stats and "std" in stats:
        # RMS of the relative effective threshold, not the DC voltage.
        stats["rms"]=np.hypot(stats["mean"],finite_scalar(data["stats"]["std"])*f)
    for k in ("std","width"):
        if k in stats: stats[k]=finite_scalar(stats[k])*f
    return dict(data,layers=layers,curve=curves,voltage=volts,reference_table=table,stats=stats,
                target=curves["target"],display_charge=True,charge_reference=ref_label,
                charge_reference_mv=ref,charge_factor=f)
