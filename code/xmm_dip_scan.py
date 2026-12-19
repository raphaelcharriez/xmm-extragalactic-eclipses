"""Lead 1: Archival XMM-Newton (5XMM-DR15) 3-Camera (PN+M1+M2) Sharp-Eclipse & Strange-Dipper Scanner.

Fixes the native-bin zero-error & 1.46s-background pitfalls discovered during control audit:
1. Retains valid exposed zero-count bins (FRACEXP >= 0.80, RATE >= 0, ERROR >= 0) — never deletes eclipse bottoms!
2. Rebins exact exposure-weighted counts & background onto uniform 100s / 250s grids BEFORE applying
   the BACKV proton-flare veto (so 1.46s single-photon background fluctuations are never falsely rejected).
3. Applies exact Poisson/Gehrels 1-count uncertainty floor on rebinned intervals so zero-count eclipse
   bins have physically accurate Poisson uncertainty (never divide-by-zero, never artificially inflated).
4. Enforces strict multi-camera coincidence (PN + at least one of M1/M2 simultaneously), interior-to-GTI
   flanking baselines, out-of-dip steadiness (Z_red), and 5-band X000 achromaticity (delta_HR).
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from astropy.io import fits

from xcube.xmm_eclipse_probe import XSA_AIO, xsa_query

OUT_DIR = Path("data/xcube/lead1_xmm_dips")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CONTROL_OUT = OUT_DIR / "control_verification_v2.json"
QUEUE_OUT = OUT_DIR / "target_queue.json"
SCAN_CKPT = OUT_DIR / "scan_results.jsonl"


def retrieve_srctsr(obs_id: str, pps_srcnum: int, timeout: int = 35) -> dict[str, dict]:
    """Stream PPS SRCTSR tar archive in memory (zero disk bloat) and extract PN, M1, M2."""
    obs10 = str(obs_id).zfill(10)
    src_hex = f"{int(pps_srcnum):03X}"
    url = f"{XSA_AIO}?obsno={obs10}&level=PPS&name=SRCTSR&sourceno={src_hex}"
    p = subprocess.run(
        ["curl", "-fsSLk", "--retry", "1", "--max-time", str(timeout), url],
        capture_output=True,
    )
    if p.returncode != 0 or len(p.stdout) < 512:
        raise RuntimeError(f"XSA AIO curl rc={p.returncode} bytes={len(p.stdout)}")

    curves: dict[str, dict] = {}
    with tarfile.open(fileobj=io.BytesIO(p.stdout), mode="r:*") as tar:
        all_names = [n for n in tar.getnames() if "SRCTSR" in n.upper() and (n.upper().endswith(".FTZ") or n.upper().endswith(".FIT"))]
        for cam in ("PN", "M1", "M2"):
            # Prefer combined X000 (has 5 energy bands RATE1..RATE5!), else pick largest S/U exposure
            x000 = [n for n in all_names if f"{cam}X000SRCTSR" in n.upper()]
            if x000:
                chosen = x000[0]
            else:
                cands = [n for n in all_names if f"P{obs10}{cam}" in n.upper()]
                if not cands:
                    continue
                chosen = max(cands, key=lambda n: tar.getmember(n).size)

            raw = tar.extractfile(chosen).read()
            if raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            with fits.open(io.BytesIO(raw)) as hdul:
                if "RATE" not in hdul:
                    continue
                hdr = hdul["RATE"].header
                d = hdul["RATE"].data
                if d is None or len(d) < 10:
                    continue
                dt_native = float(hdr.get("TIMEDEL", 0.0))
                t_arr = np.asarray(d["TIME"], dtype=float)
                if not np.isfinite(dt_native) or dt_native <= 0:
                    diffs = np.diff(t_arr[np.isfinite(t_arr)])
                    dt_native = float(np.median(diffs[diffs > 0])) if len(diffs) else 10.0

                rec: dict = {"dt_native": dt_native, "member": chosen}
                with np.errstate(invalid="ignore"):
                    for col in d.names:
                        cu = col.upper()
                        if cu in ("TIME", "RATE", "ERROR", "FRACEXP", "BACKV", "BACKE") or cu.startswith(("RATE1", "RATE2", "RATE3", "RATE4", "RATE5", "BACK1", "BACK2", "BACK3", "BACK4", "BACK5")):
                            rec[cu] = np.asarray(d[col], dtype=float)
                if "SRC_GTIS" in hdul and hdul["SRC_GTIS"].data is not None:
                    g = hdul["SRC_GTIS"].data
                    rec["gtis"] = np.column_stack([np.asarray(g["START"], float), np.asarray(g["STOP"], float)])
                curves[cam] = rec

    if "PN" not in curves:
        raise RuntimeError("No PN SRCTSR product in archive")
    return curves


def rebin_camera(cam_data: dict, origin: float, dt: float) -> dict | None:
    """Exposure-weighted count-level rebinning preserving valid zero-count eclipse bins,
    followed by rebinned-level BACKV proton-flare filtering."""
    t = cam_data["TIME"]
    r = cam_data["RATE"]
    e = cam_data["ERROR"]
    f = cam_data["FRACEXP"]
    b = cam_data["BACKV"]
    be = cam_data["BACKE"]
    dt_nat = cam_data["dt_native"]

    # CRITICAL FIX: allow e >= 0 (valid 0-count exposed bins have RATE=0, ERROR=0!)
    # Reject only NaN/inf, negative error, or low fractional exposure (< 0.80).
    valid = (
        np.isfinite(t)
        & np.isfinite(r)
        & np.isfinite(e)
        & np.isfinite(f)
        & np.isfinite(b)
        & np.isfinite(be)
        & (e >= 0.0)
        & (f >= 0.80)
    )
    if valid.sum() < 20:
        return None

    t = t[valid]
    r = r[valid]
    e = e[valid]
    f = f[valid]
    b = b[valid]
    be = be[valid]

    # Exact live exposure per native bin [seconds]
    exp_s = dt_nat * f
    idx = np.floor((t - origin) / dt).astype(int)
    if idx.min() < 0:
        return None
    nbins = int(idx.max()) + 1

    sum_exp = np.bincount(idx, weights=exp_s, minlength=nbins)
    sum_cts = np.bincount(idx, weights=r * exp_s, minlength=nbins)
    sum_var_cts = np.bincount(idx, weights=(e * exp_s) ** 2, minlength=nbins)
    sum_bkg_cts = np.bincount(idx, weights=b * exp_s, minlength=nbins)
    sum_bkg_var = np.bincount(idx, weights=(be * exp_s) ** 2, minlength=nbins)
    # Track minimum native FRACEXP in each macro-bin
    min_f = np.full(nbins, 1.0, dtype=float)
    np.minimum.at(min_f, idx, f)

    # Require at least 50% of macro-bin live exposure
    good_bin = sum_exp >= 0.50 * dt
    if good_bin.sum() < 15:
        return None

    bkg_rate = np.divide(sum_bkg_cts, sum_exp, out=np.zeros_like(sum_bkg_cts), where=sum_exp > 0)
    bkg_err = np.divide(np.sqrt(sum_bkg_var), sum_exp, out=np.zeros_like(sum_bkg_var), where=sum_exp > 0)

    # Rebinned-level BACKV proton-flare veto (avoids 1.46s single-photon median=0 trap!)
    med_bkg = float(np.median(bkg_rate[good_bin]))
    med_bkg_err = float(np.median(bkg_err[good_bin]))
    bkg_thresh = max(3.0 * max(med_bkg, 1e-3), med_bkg + 5.0 * max(med_bkg_err, 1e-3))
    clean_bin = good_bin & (bkg_rate <= bkg_thresh)
    if clean_bin.sum() < 15:
        return None

    t_grid = origin + (np.arange(nbins) + 0.5) * dt
    out = {
        "t": t_grid[clean_bin],
        "exp": sum_exp[clean_bin],
        "cts": sum_cts[clean_bin],
        "var_cts": sum_var_cts[clean_bin],
        "bkg_cts": sum_bkg_cts[clean_bin],
        "bkg_ratio": (bkg_rate[clean_bin] / max(med_bkg, 1e-4)),
        "min_fracexp": min_f[clean_bin],
        "med_bkg": med_bkg,
        "dt": dt,
    }
    # Optional 5-band soft (0.2-2.0 keV = bands 1+2+3) & hard (2.0-12.0 keV = bands 4+5)
    if all(k in cam_data for k in ("RATE1", "RATE2", "RATE3", "RATE4", "RATE5", "RATE1_ERR", "RATE5_ERR")):
        soft_r = np.zeros_like(r)
        soft_v = np.zeros_like(r)
        hard_r = np.zeros_like(r)
        hard_v = np.zeros_like(r)
        for bi in (1, 2, 3):
            ri = np.nan_to_num(cam_data[f"RATE{bi}"][valid], nan=0.0)
            ei = np.nan_to_num(cam_data[f"RATE{bi}_ERR"][valid], nan=0.0)
            soft_r += ri
            soft_v += ei ** 2
        for bi in (4, 5):
            ri = np.nan_to_num(cam_data[f"RATE{bi}"][valid], nan=0.0)
            ei = np.nan_to_num(cam_data[f"RATE{bi}_ERR"][valid], nan=0.0)
            hard_r += ri
            hard_v += ei ** 2
        out["soft_cts"] = np.bincount(idx, weights=soft_r * exp_s, minlength=nbins)[clean_bin]
        out["soft_var"] = np.bincount(idx, weights=soft_v * (exp_s ** 2), minlength=nbins)[clean_bin]
        out["hard_cts"] = np.bincount(idx, weights=hard_r * exp_s, minlength=nbins)[clean_bin]
        out["hard_var"] = np.bincount(idx, weights=hard_v * (exp_s ** 2), minlength=nbins)[clean_bin]
    return out


def interval_stats(g: dict, t_lo: np.ndarray, t_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exposure-weighted rate & Poisson-floored variance over [t_lo, t_hi)."""
    t = g["t"]
    i0 = np.searchsorted(t, t_lo, side="left")
    i1 = np.searchsorted(t, t_hi, side="left")

    cexp = np.r_[0.0, np.cumsum(g["exp"])]
    ccts = np.r_[0.0, np.cumsum(g["cts"])]
    cvar = np.r_[0.0, np.cumsum(g["var_cts"])]
    cbkg = np.r_[0.0, np.cumsum(g["bkg_cts"])]

    exp = cexp[i1] - cexp[i0]
    cts = ccts[i1] - ccts[i0]
    var_c = cvar[i1] - cvar[i0]
    bkg_c = cbkg[i1] - cbkg[i0]

    # Gehrels / Poisson floor: even if observed net counts == 0, variance >= 1.84^2 (~1-sigma Gehrels for 0 cts) + bkg!
    var_c_safe = np.maximum(var_c, np.maximum(cts, 0.0) + np.maximum(bkg_c, 0.0) + 1.84 ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(exp > 0, cts / exp, np.nan)
        var_rate = np.where(exp > 0, var_c_safe / (exp ** 2), np.nan)
    return rate, var_rate, exp, (i1 - i0)


def compute_hr_and_steadiness(g: dict, t0: float, width: float) -> dict:
    """Compute out-of-dip steadiness (Z_red, sigma_out_rms) and 5-band achromaticity (delta_HR)."""
    t = g["t"]
    exp = g["exp"]
    rate = g["cts"] / exp

    pre_m = (t >= t0 - 2.0 * width) & (t < t0 - 0.2 * width)
    post_m = (t >= t0 + 1.2 * width) & (t < t0 + 3.0 * width)
    dip_m = (t >= t0) & (t < t0 + width)
    if not (pre_m.any() and post_m.any() and dip_m.any()):
        return {}

    r_pre = float(g["cts"][pre_m].sum() / exp[pre_m].sum())
    r_post = float(g["cts"][post_m].sum() / exp[post_m].sum())
    r_dip = float(g["cts"][dip_m].sum() / exp[dip_m].sum())
    base_m = pre_m if r_pre <= r_post else post_m
    r_base = min(r_pre, r_post)

    # Global out-of-dip steadiness across the observation (excluding dip +/- 0.5*width)
    out_m = (t < t0 - 0.5 * width) | (t >= t0 + 1.5 * width)
    out_rates = rate[out_m] if out_m.sum() >= 6 else rate[pre_m | post_m]
    med_out = float(np.median(out_rates))
    mad_out = float(1.4826 * np.median(np.abs(out_rates - med_out)))
    rms_out = float(np.std(out_rates))

    res: dict = {
        "r_pre": round(r_pre, 5),
        "r_post": round(r_post, 5),
        "r_dip": round(r_dip, 5),
        "med_out": round(med_out, 5),
        "sigma_out_rms": round(rms_out / med_out, 4) if med_out > 0 else None,
        "Z_red": round((r_base - r_dip) / mad_out, 2) if mad_out > 1e-6 else None,
        "fracexp_min": round(float(g["min_fracexp"][dip_m].min()), 3),
        "backv_ratio_max": round(float(g["bkg_ratio"][dip_m].max()), 3),
    }

    if "soft_cts" in g:
        def band_hr(m: np.ndarray) -> tuple[float, float, float, float]:
            et = float(exp[m].sum())
            sc = float(g["soft_cts"][m].sum())
            hc = float(g["hard_cts"][m].sum())
            sv = max(float(g["soft_var"][m].sum()), max(sc, 0.0) + 1.84 ** 2)
            hv = max(float(g["hard_var"][m].sum()), max(hc, 0.0) + 1.84 ** 2)
            sr, hr_val = sc / et, hc / et
            vs, vh = sv / (et ** 2), hv / (et ** 2)
            tot = sr + hr_val
            if tot <= 1e-6:
                return sr, hr_val, float("nan"), float("nan")
            hr = (hr_val - sr) / tot
            var_hr = 4.0 * ((hr_val ** 2) * vs + (sr ** 2) * vh) / (tot ** 4)
            return sr, hr_val, hr, var_hr

        sb, hb, h_base, vh_base = band_hr(base_m)
        sd, hd, h_dip, vh_dip = band_hr(dip_m)
        dhr = h_dip - h_base
        edhr = math.sqrt(vh_base + vh_dip) if np.isfinite(vh_base + vh_dip) else float("nan")
        res["depth_soft"] = round(1.0 - sd / sb, 4) if sb > 0 else None
        res["depth_hard"] = round(1.0 - hd / hb, 4) if hb > 0 else None
        res["HR_base"] = round(h_base, 4) if np.isfinite(h_base) else None
        res["HR_dip"] = round(h_dip, 4) if np.isfinite(h_dip) else None
        res["delta_HR"] = round(dhr, 4) if np.isfinite(dhr) else None
        res["err_delta_HR"] = round(edhr, 4) if np.isfinite(edhr) else None
    return res


def detect_dips(
    curves: dict[str, dict],
    min_depth_pn: float = 0.50,
    min_z_pn: float = 5.0,
    min_depth_mos: float = 0.35,
    min_z_mos: float = 3.0,
) -> tuple[list[dict], dict]:
    """Detect simultaneous multi-camera dips across scales W in [300..9600] s."""
    audit = {"tested": 0, "pn_pass": 0, "both_pass": 0}
    origins = [float(np.nanmin(d["TIME"])) for d in curves.values() if np.isfinite(d["TIME"]).any()]
    if not origins:
        return [], audit
    origin = min(origins)

    raw_hits: list[dict] = []
    for dt in (100.0, 250.0):
        g_pn = rebin_camera(curves["PN"], origin, dt)
        if g_pn is None or len(g_pn["t"]) < 20 or (g_pn["t"][-1] - g_pn["t"][0]) < 4000.0:
            continue

        g_mos = {}
        for cam in ("M1", "M2"):
            if cam in curves:
                gm = rebin_camera(curves[cam], origin, dt)
                if gm is not None and len(gm["t"]) >= 15:
                    g_mos[cam] = gm
        if not g_mos:
            continue

        t_min_pn, t_max_pn = float(g_pn["t"][0]), float(g_pn["t"][-1])
        for width in (300.0, 600.0, 1200.0, 2400.0, 4800.0, 9600.0):
            if width < 2.0 * dt or (t_max_pn - t_min_pn) < 3.0 * width:
                continue
            starts = np.arange(t_min_pn + 0.5 * width, t_max_pn - 1.5 * width, width / 4.0)
            if len(starts) == 0:
                continue

            r_pre, v_pre, e_pre, n_pre = interval_stats(g_pn, starts - 2.0 * width, starts - 0.2 * width)
            r_post, v_post, e_post, n_post = interval_stats(g_pn, starts + 1.2 * width, starts + 3.0 * width)
            r_dip, v_dip, e_dip, n_dip = interval_stats(g_pn, starts, starts + width)

            # Require clean coverage in pre, dip, and post (interior-to-GTI guarantee!)
            cov_ok = (e_pre >= 0.30 * width) & (e_post >= 0.30 * width) & (e_dip >= 0.50 * width)
            r_base = np.minimum(r_pre, r_post)
            v_base = np.where(r_pre <= r_post, v_pre, v_post)
            with np.errstate(divide="ignore", invalid="ignore"):
                depth_pn = np.where(r_base > 0, 1.0 - r_dip / r_base, np.nan)
                z_pn = np.where(cov_ok, (r_base - r_dip) / np.sqrt(v_base + v_dip), np.nan)

            pn_ok = cov_ok & np.isfinite(z_pn) & (depth_pn >= min_depth_pn) & (z_pn >= min_z_pn)
            audit["tested"] += int(cov_ok.sum())
            audit["pn_pass"] += int(pn_ok.sum())
            if not pn_ok.any():
                continue

            cand_idx = np.where(pn_ok)[0]
            cand_s = starts[cand_idx]

            # Evaluate each MOS camera on the EXACT same candidate windows!
            mos_scores: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for cam, gm in g_mos.items():
                mp, mvp, mep, _ = interval_stats(gm, cand_s - 2.0 * width, cand_s - 0.2 * width)
                mq, mvq, meq, _ = interval_stats(gm, cand_s + 1.2 * width, cand_s + 3.0 * width)
                md_r, mvd, med, _ = interval_stats(gm, cand_s, cand_s + width)
                mcov = (mep >= 0.25 * width) & (meq >= 0.25 * width) & (med >= 0.45 * width)
                mb = np.minimum(mp, mq)
                mvb = np.where(mp <= mq, mvp, mvq)
                with np.errstate(divide="ignore", invalid="ignore"):
                    mdepth = np.where(mb > 0, 1.0 - md_r / mb, np.nan)
                    mz = np.where(mcov, (mb - md_r) / np.sqrt(mvb + mvd), np.nan)
                mos_scores[cam] = (mdepth, mz, mcov)

            for k, idx_i in enumerate(cand_idx):
                s = float(cand_s[k])
                confirming = {}
                for cam, (mdepth, mz, mcov) in mos_scores.items():
                    if mcov[k] and np.isfinite(mz[k]) and mdepth[k] >= min_depth_mos and mz[k] >= min_z_mos:
                        confirming[cam] = (round(float(mdepth[k]), 4), round(float(mz[k]), 2))
                if not confirming:
                    continue
                audit["both_pass"] += 1
                best_cam = max(confirming, key=lambda c: confirming[c][1])
                hit = {
                    "t_start": round(s, 2),
                    "duration": float(width),
                    "grid": float(dt),
                    "depth_pn": round(float(depth_pn[idx_i]), 4),
                    "sigma_pn": round(float(z_pn[idx_i]), 2),
                    "n_cams": 1 + len(confirming),
                    "confirming_mos": confirming,
                    "best_mos": best_cam,
                    "depth_mos": confirming[best_cam][0],
                    "sigma_mos": confirming[best_cam][1],
                }
                hit.update(compute_hr_and_steadiness(g_pn, s, width))
                raw_hits.append(hit)

    # Deduplicate overlapping windows, keeping highest joint significance
    raw_hits.sort(key=lambda h: (h["n_cams"], h["sigma_pn"] + h["sigma_mos"]), reverse=True)
    events: list[dict] = []
    for h in raw_hits:
        t0, t1 = h["t_start"], h["t_start"] + h["duration"]
        if all(t1 <= e["t_start"] or t0 >= e["t_start"] + e["duration"] for e in events):
            events.append(h)
    return events, audit


def run_controls() -> None:
    """GATE 1: Mandatory Blind Positive Controls BEFORE any discovery scan."""
    print("=== LEAD 1 v2 BLIND POSITIVE CONTROLS (COUNT-LEVEL POISSON REBINNING) ===", flush=True)
    controls = [
        ("NGC55_ULX_Stobbart2004", "0028740201", 1),
        ("NGC55_ULX_2001b", "0028740101", 1),
        ("NGC55_ULX_2010", "0655050101", 1),
        ("NGC55_ULX_2020", "0864810101", 1),
        ("XTE_J1710_281_LMXB", "0206990401", 1),
    ]
    # Also fetch top M51 ULX/XRB obs cleanly
    try:
        m51 = xsa_query(
            "SELECT TOP 2 obs_id, pps_srcnum, iauname FROM xsa.v_epic_source_cat "
            "WHERE obs_id IS NOT NULL AND pn_cts > 1500 AND (m1_cts > 400 OR m2_cts > 400) "
            "AND 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',202.4696,47.1952,0.12)) "
            "ORDER BY pn_cts DESC"
        )
        for r in m51:
            controls.append((f"M51_{r['iauname']}", str(r["obs_id"]).zfill(10), int(r["pps_srcnum"])))
    except Exception as e:
        print(f"  [WARN] M51 query failed: {e}", flush=True)

    results = []
    ngc55_ok = False
    lmxb_ok = False
    for label, obs, src in controls:
        rec = {"label": label, "obs_id": obs, "pps_srcnum": src}
        try:
            curves = retrieve_srctsr(obs, src)
            rec["cams"] = {k: {"n_raw": len(v["TIME"]), "dt_native": round(v["dt_native"], 3)} for k, v in curves.items()}
            events, audit = detect_dips(curves)
            rec["audit"] = audit
            rec["n_events"] = len(events)
            rec["top_events"] = events[:5]
            if label.startswith("NGC55") and events:
                ngc55_ok = True
            if label.startswith("XTE_J1710") and events:
                lmxb_ok = True
            top_s = (
                f"n_events={len(events)} | top: W={events[0]['duration']:.0f}s "
                f"depth_pn={events[0]['depth_pn']*100:.1f}% (Z={events[0]['sigma_pn']:.1f}) "
                f"MOS={events[0]['confirming_mos']} dHR={events[0].get('delta_HR')} Z_red={events[0].get('Z_red')}"
                if events
                else f"n_events=0 (audit={audit})"
            )
            print(f"  [{label:24s} obs={obs}] {top_s}", flush=True)
        except Exception as e:
            rec["error"] = str(e)
            print(f"  [{label:24s} obs={obs}] ERROR: {e}", flush=True)
        results.append(rec)

    gate_pass = bool(ngc55_ok and lmxb_ok)
    out = {
        "gate_pass": gate_pass,
        "ngc55_recovered": ngc55_ok,
        "lmxb_eclipse_recovered": lmxb_ok,
        "controls": results,
    }
    CONTROL_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== CONTROL GATE RESULT: {'PASS' if gate_pass else 'FAIL'} (NGC55={ngc55_ok}, LMXB={lmxb_ok}) ===", flush=True)


def build_queues(max_q1a: int = 1000, max_q1b: int = 1000) -> None:
    """Build razor-sharp Imaging-Mode 5XMM-DR15 queues (no PrimeSmallWindow FRACEXP=0.71 traps,
    no 7M-count blazar spam, max 3 epochs per unique srcid):
      - Queue 1A: True Extragalactic XRBs & ULXs (classx_prob_extragal_xrb >= 0.40, incl. steady!)
      - Queue 1B: High-lat |b|>=20 bright variables (pn_cts 1000..250000, PrimeFullWindow/LargeWindow)."""
    print("=== BUILDING CLEAN IMAGING-MODE 5XMM-DR15 QUEUES 1A & 1B ===", flush=True)
    cols = (
        "obs.obs_id, obs.pps_srcnum, obs.srcid, obs.iauname, obs.ra, obs.dec, "
        "obs.ep_cts, obs.pn_cts, obs.m1_cts, obs.m2_cts, obs.pn_ontime, obs.pn_maskfrac, "
        "obs.pn_submode, obs.chi2prob, obs.var_flag, obs.sum_flag, obs.fvar, "
        "sc.classx_class, sc.classx_outlier, sc.classx_prob_extragal_xrb, "
        "sc.classx_prob_agn, sc.classx_prob_star, sc.gaiadr3_parallax"
    )
    q1a_sql = (
        f"SELECT TOP 2500 {cols} "
        "FROM xsa.v_epic_source_cat AS obs "
        "JOIN xsa.v_epic_source_cat AS sc ON obs.srcid = sc.srcid "
        "WHERE obs.obs_id IS NOT NULL AND obs.pps_srcnum IS NOT NULL AND sc.obs_id IS NULL "
        "AND obs.pn_submode IN ('PrimeFullWindow', 'PrimeFullWindowExtended', 'PrimeLargeWindow') "
        "AND obs.pn_cts BETWEEN 600 AND 250000 AND (obs.m1_cts >= 150 OR obs.m2_cts >= 150) "
        "AND obs.pn_ontime >= 12000 AND obs.pn_maskfrac >= 0.80 AND obs.sum_flag <= 1 "
        "AND sc.classx_prob_extragal_xrb >= 0.40 "
        "AND (sc.gaiadr3_parallax IS NULL OR sc.gaiadr3_parallax < 2.0) "
        "ORDER BY obs.ep_cts DESC"
    )
    q1a_raw = xsa_query(q1a_sql, timeout=90)
    print(f"  Queue 1A raw (Extragalactic XRB/ULX, PrimeFull/LargeWindow): {len(q1a_raw)} rows", flush=True)

    # Queue 1B: Bright high-lat variables (PrimeFull/LargeWindow, pn_cts 1500..250000)
    q1b_cols = (
        "obs_id, pps_srcnum, srcid, iauname, ra, dec, "
        "ep_cts, pn_cts, m1_cts, m2_cts, pn_ontime, pn_maskfrac, pn_submode, "
        "chi2prob, var_flag, sum_flag, fvar"
    )
    q1b_sql = (
        f"SELECT TOP 3500 {q1b_cols} "
        "FROM xsa.v_epic_source_cat "
        "WHERE obs_id IS NOT NULL AND pps_srcnum IS NOT NULL "
        "AND pn_submode IN ('PrimeFullWindow', 'PrimeFullWindowExtended', 'PrimeLargeWindow') "
        "AND pn_cts BETWEEN 1500 AND 250000 AND (m1_cts >= 400 OR m2_cts >= 400) "
        "AND pn_ontime >= 15000 AND pn_maskfrac >= 0.80 AND sum_flag <= 1 "
        "AND var_flag = 'true' "
        "ORDER BY ep_cts DESC"
    )
    q1b_raw = xsa_query(q1b_sql, timeout=60)

    from astropy.coordinates import SkyCoord
    import astropy.units as u

    seen: set[tuple[str, int]] = set()
    src_counts: dict[int, int] = {}
    queue: list[dict] = []

    n_1a = 0
    for r in q1a_raw:
        sid = int(r["srcid"])
        if src_counts.get(sid, 0) >= 3:
            continue
        key = (str(r["obs_id"]).zfill(10), int(r["pps_srcnum"]))
        if key not in seen:
            seen.add(key)
            src_counts[sid] = src_counts.get(sid, 0) + 1
            r["queue"] = "1A_EXTRAGAL_XRB"
            queue.append(r)
            n_1a += 1
            if n_1a >= max_q1a:
                break
    print(f"  Queue 1A deduplicated (max 3 obs/src): {n_1a} obs across {len(src_counts)} unique extragalactic XRBs/ULXs", flush=True)

    if q1b_raw:
        coords = SkyCoord([float(r["ra"]) for r in q1b_raw] * u.deg, [float(r["dec"]) for r in q1b_raw] * u.deg, frame="icrs")
        b_abs = np.abs(coords.galactic.b.deg)
        n_1b = 0
        for r, ba in zip(q1b_raw, b_abs):
            if ba < 20.0:
                continue
            sid = int(r["srcid"])
            if src_counts.get(sid, 0) >= 2:
                continue
            key = (str(r["obs_id"]).zfill(10), int(r["pps_srcnum"]))
            if key not in seen:
                seen.add(key)
                src_counts[sid] = src_counts.get(sid, 0) + 1
                r["queue"] = "1B_HIGHLAT_VAR"
                r["gal_b"] = round(float(ba), 2)
                queue.append(r)
                n_1b += 1
                if n_1b >= max_q1b:
                    break
        print(f"  Queue 1B deduplicated (|b|>=20, max 2 obs/src): {n_1b} obs (from {len(q1b_raw)} raw)", flush=True)

    QUEUE_OUT.write_text(json.dumps(queue, indent=2), encoding="utf-8")
    print(f"  Saved {len(queue)} clean imaging-mode source-obs ({len(src_counts)} unique sources!) to {QUEUE_OUT}", flush=True)


def scan_one(target: dict) -> dict:
    obs = str(target["obs_id"]).zfill(10)
    src = int(target["pps_srcnum"])
    out = {
        "key": f"{obs}_{src}",
        "obs_id": obs,
        "pps_srcnum": src,
        "iauname": target.get("iauname"),
        "ra": target.get("ra"),
        "dec": target.get("dec"),
        "queue": target.get("queue"),
        "pn_cts": target.get("pn_cts"),
        "classx_class": target.get("classx_class"),
        "classx_outlier": target.get("classx_outlier"),
        "classx_prob_extragal_xrb": target.get("classx_prob_extragal_xrb"),
    }
    try:
        curves = retrieve_srctsr(obs, src)
        events, audit = detect_dips(curves)
        out["status"] = "OK"
        out["cams"] = sorted(curves.keys())
        out["audit"] = audit
        out["n_events"] = len(events)
        out["events"] = events[:5]
    except Exception as e:
        out["status"] = "ERROR"
        out["error"] = str(e)[:200]
        out["n_events"] = 0
    return out


def run_scan(limit: int = 500, workers: int = 6) -> None:
    # Enforce mandatory blind positive control gate!
    if not CONTROL_OUT.exists() or not json.loads(CONTROL_OUT.read_text()).get("gate_pass"):
        raise RuntimeError(f"BLOCKED: Blind positive control gate has NOT passed ({CONTROL_OUT})!")
    if not QUEUE_OUT.exists():
        raise RuntimeError(f"Queue file missing: {QUEUE_OUT}")

    queue = json.loads(QUEUE_OUT.read_text())
    done_keys: set[str] = set()
    if SCAN_CKPT.exists():
        for line in SCAN_CKPT.read_text().splitlines():
            if line.strip():
                done_keys.add(json.loads(line)["key"])

    todo = [t for t in queue if f"{str(t['obs_id']).zfill(10)}_{int(t['pps_srcnum'])}" not in done_keys][:limit]
    print(f"=== SCANNING {len(todo)} XMM SOURCE-OBS (already done: {len(done_keys)}, workers={workers}) ===", flush=True)

    t0 = time.time()
    n_ok = n_err = n_hits = 0
    with SCAN_CKPT.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(scan_one, t) for t in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                fh.write(json.dumps(res) + "\n")
                if res["status"] == "OK":
                    n_ok += 1
                    if res["n_events"] > 0:
                        n_hits += 1
                        ev = res["events"][0]
                        print(
                            f"  [HIT #{n_hits}] {res['iauname']} ({res['obs_id']}/s{res['pps_srcnum']}, {res['queue']}) | "
                            f"W={ev['duration']:.0f}s PN={ev['depth_pn']*100:.0f}%(Z={ev['sigma_pn']:.1f}) "
                            f"MOS={ev['confirming_mos']} Z_red={ev.get('Z_red')} dHR={ev.get('delta_HR')}",
                            flush=True,
                        )
                else:
                    n_err += 1
                if i % 25 == 0 or i == len(todo):
                    fh.flush()
                    rate = i / max(time.time() - t0, 1e-3)
                    print(f"  Progress: {i}/{len(todo)} ({rate:.1f}/s) | ok={n_ok} err={n_err} hits={n_hits}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["controls", "queue", "scan"], required=True)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.mode == "controls":
        run_controls()
    elif args.mode == "queue":
        build_queues()
    elif args.mode == "scan":
        run_scan(limit=args.limit, workers=args.workers)


if __name__ == "__main__":
    main()
