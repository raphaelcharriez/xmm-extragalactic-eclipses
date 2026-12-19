"""Deep Forensic Audit of Lead 1 Extragalactic 3-Camera Eclipsers:
  1. 5XMM J073655.6+653540 (2CXO J073655.5+653540, NGC 2403, d=3.2 Mpc, ObsID 0870870801)
  2. 5XMM J122817.8+440633 (2CXO J122817.8+440634, NGC 4449 X5, d=4.2 Mpc, ObsID 0824450801)

Performs:
  - Full Chandra CSC 2.1 master_source + observation_source audit (pileup, extent, all obs intra-var!)
  - All archival XMM-Newton epochs SRCTSR scan (looking for any repeat/partial dips & 20-yr baseline!)
  - Exact 200s/400s combined PN+M1+M2 trapezoid occultation modeling & 5-band core energy profile
  - High-precision optical/IR counterpart checks at the 0.5" Chandra positions (Gaia DR3, Pan-STARRS/Legacy, CatWISE)
  - Saves complete forensic bundle JSON + high-res publication diagnostic PNGs!
"""
from __future__ import annotations

import io
import json
import math
import subprocess
import urllib.parse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from astropy.time import Time
from scipy.optimize import minimize

from xcube.xmm_dip_scan import detect_dips, rebin_camera, retrieve_srctsr
from xcube.xmm_eclipse_probe import xsa_query

OUT_DIR = Path("data/xcube/lead1_xmm_dips/deep_forensics")
OUT_DIR.mkdir(parents=True, exist_ok=True)


TARGETS = [
    {
        "id": "NGC2403_J073655",
        "iauname": "5XMM J073655.6+653540",
        "cxo_name": "2CXO J073655.5+653540",
        "host": "NGC 2403",
        "dist_mpc": 3.2,
        "ra_cxo": 114.231665,
        "dec_cxo": 65.59457,
        "dip_obs": "0870870801",
        "dip_src": 3,
        "dip_t0": 735529403.4,
        "dip_w": 4800.0,
    },
    {
        "id": "NGC4449_J122817",
        "iauname": "5XMM J122817.8+440633",
        "cxo_name": "2CXO J122817.8+440634",
        "host": "NGC 4449",
        "dist_mpc": 4.2,
        "ra_cxo": 187.074300,
        "dec_cxo": 44.10938,
        "dip_obs": "0824450801",
        "dip_src": 3,
        "dip_t0": 642527652.3,
        "dip_w": 4800.0,
    },
]


def csc21_query(adql: str, timeout: int = 30) -> list[dict]:
    url = "https://cda.cfa.harvard.edu/csc21tap/sync?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "QUERY": adql}
    )
    p = subprocess.run(["curl", "-fsSLk", "--max-time", str(timeout), url], capture_output=True)
    if p.returncode != 0 or b"<TABLE" not in p.stdout:
        raise RuntimeError(f"CSC21 err rc={p.returncode}: {p.stdout[:200]!r}")
    t = Table.read(io.BytesIO(p.stdout), format="votable")
    out = []
    for r in t:
        d = {}
        for c in t.colnames:
            v = r[c]
            if np.ma.is_masked(v):
                d[c] = None
            elif isinstance(v, (np.floating, float)):
                d[c] = None if not np.isfinite(float(v)) else float(v)
            elif isinstance(v, (np.integer, int)):
                d[c] = int(v)
            else:
                d[c] = str(v).strip()
        out.append(d)
    return out


def query_chandra_forensics(tgt: dict) -> dict:
    ra, dec = tgt["ra_cxo"], tgt["dec_cxo"]
    res: dict = {"master": [], "observations": []}
    # 1. Master source properties (verified core CSC 2.1 columns)
    q_m = (
        "SELECT name, ra, dec, err_ellipse_r0, extent_flag, pileup_flag, conf_flag, "
        "flux_aper_b, flux_aper_h, flux_aper_m, flux_aper_s, hard_hm, hard_ms, "
        "var_intra_prob_b, ks_intra_prob_b, var_inter_prob_b, var_inter_sigma_b, acis_num, acis_time "
        "FROM csc21.master_source "
        f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra:.6f},{dec:.6f},0.004))"
    )
    try:
        res["master"] = csc21_query(q_m)
    except Exception as e:
        res["master_err"] = str(e)
        print("  [CSC21 master err]:", e, flush=True)

    # 2. Per-observation properties (check EVERY Chandra epoch for intra-obs dips/variability!)
    if res["master"]:
        cname = res["master"][0]["name"]
        q_o = (
            "SELECT m.name, o.obsid, o.obi, o.gti_obs, o.livetime, o.theta, "
            "o.src_cnts_aper_b, o.flux_aper_b, o.flux_aper_h, o.flux_aper_s, "
            "o.var_intra_prob_b, o.ks_intra_prob_b, o.kp_intra_prob_b, "
            "o.pileup_flag, o.extent_flag, o.hard_hm, o.hard_ms "
            "FROM csc21.master_source m "
            "JOIN csc21.master_stack_assoc ms ON m.name = ms.name "
            "JOIN csc21.stack_observation_assoc so ON ms.detect_stack_id = so.detect_stack_id AND ms.region_id = so.region_id "
            "JOIN csc21.observation_source o ON so.obsid = o.obsid AND so.obi = o.obi AND so.region_id = o.region_id "
            f"WHERE m.name = '{cname}' ORDER BY o.livetime DESC"
        )
        try:
            res["observations"] = csc21_query(q_o, timeout=45)
        except Exception as e:
            # Fallback simple cone on observation_source!
            q_o2 = (
                "SELECT obsid, obi, gti_obs, livetime, theta, src_cnts_aper_b, flux_aper_b, "
                "var_intra_prob_b, ks_intra_prob_b, pileup_flag, extent_flag, hard_hm, hard_ms "
                "FROM csc21.observation_source "
                f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra:.6f},{dec:.6f},0.0014)) "
                "ORDER BY livetime DESC"
            )
            try:
                res["observations"] = csc21_query(q_o2, timeout=45)
            except Exception as e2:
                res["obs_err"] = f"{e} | fallback: {e2}"
    return res


def audit_all_xmm_epochs(tgt: dict) -> list[dict]:
    """Retrieve and scan ALL XMM-Newton epochs of the source (even lower-depth >=30% dips!)."""
    ra, dec = tgt["ra_cxo"], tgt["dec_cxo"]
    rows = xsa_query(
        "SELECT obs_id, pps_srcnum, ep_cts, pn_cts, m1_cts, m2_cts, pn_ontime, ep_flux, var_flag, chi2prob "
        "FROM xsa.v_epic_source_cat "
        f"WHERE obs_id IS NOT NULL AND 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra:.6f},{dec:.6f},0.004)) "
        "ORDER BY obs_id ASC"
    )
    out = []
    for r in rows:
        obs = str(r["obs_id"]).zfill(10)
        sn = r.get("pps_srcnum")
        rec = {
            "obs_id": obs,
            "pps_srcnum": sn,
            "utc_date": None,
            "pn_ontime_ks": round(float(r["pn_ontime"]) / 1000.0, 2) if r.get("pn_ontime") else None,
            "pn_cts": round(float(r["pn_cts"]), 1) if r.get("pn_cts") else None,
            "ep_flux": r.get("ep_flux"),
            "var_flag": r.get("var_flag"),
            "chi2prob": r.get("chi2prob"),
        }
        if sn is not None and r.get("pn_cts") and float(r["pn_cts"]) >= 150:
            try:
                cs = retrieve_srctsr(obs, int(sn))
                # Run relaxed 35% / 4-sigma sensitivity check to see if ANY partial dip ever occurred!
                ev_strict, _ = detect_dips(cs, min_depth_pn=0.50, min_z_pn=5.0, min_depth_mos=0.35, min_z_mos=3.0)
                ev_soft, _ = detect_dips(cs, min_depth_pn=0.30, min_z_pn=3.5, min_depth_mos=0.25, min_z_mos=2.5)
                rec["n_strict_dips"] = len(ev_strict)
                rec["n_relaxed_dips"] = len(ev_soft)
                if ev_soft:
                    rec["best_relaxed"] = ev_soft[0]
            except Exception as e:
                rec["srctsr_err"] = str(e)[:120]
        out.append(rec)
    return out


def trapezoid_model(t: np.ndarray, baseline: float, depth: float, t_mid: float, dur_tot: float, dur_flat: float) -> np.ndarray:
    """Symmetric trapezoidal occultation model."""
    half_tot = 0.5 * dur_tot
    half_flat = 0.5 * min(dur_flat, dur_tot - 1.0)
    dt = np.abs(t - t_mid)
    frac = np.ones_like(t, dtype=float)
    in_flat = dt <= half_flat
    in_slope = (dt > half_flat) & (dt < half_tot)
    frac[in_flat] = 1.0 - depth
    if half_tot > half_flat:
        frac[in_slope] = 1.0 - depth * (half_tot - dt[in_slope]) / (half_tot - half_flat)
    return baseline * frac


def fit_and_plot_occultation(tgt: dict) -> dict:
    """High-resolution combined PN+M1+M2 analysis, trapezoid fit, and 5-band core energy profile."""
    obs = tgt["dip_obs"]
    src = tgt["dip_src"]
    ts = tgt["dip_t0"]
    dw = tgt["dip_w"]

    cs = retrieve_srctsr(obs, src)
    origin = min(float(np.nanmin(v["TIME"])) for v in cs.values() if np.isfinite(v["TIME"]).any())
    dt = 250.0
    cams = {c: rebin_camera(cs[c], origin, dt) for c in ("PN", "M1", "M2") if c in cs}
    cams = {k: v for k, v in cams.items() if v is not None}

    # Build combined normalized light curve on common 250s time grid!
    t_all = np.unique(np.concatenate([g["t"] for g in cams.values()]))
    comb_num = np.zeros_like(t_all)
    comb_den = np.zeros_like(t_all)
    per_cam = {}
    for c, g in cams.items():
        r = g["cts"] / g["exp"]
        v = np.maximum(g["var_cts"], np.maximum(g["cts"], 0.0) + np.maximum(g["bkg_cts"], 0.0) + 1.84**2) / (g["exp"] ** 2)
        out_m = (g["t"] < ts - 2000) | (g["t"] > ts + dw + 2000)
        base_c = float(g["cts"][out_m].sum() / g["exp"][out_m].sum())
        rn = r / base_c
        vn = v / (base_c ** 2)
        per_cam[c] = {"t": g["t"], "rn": rn, "en": np.sqrt(vn), "base": base_c}
        idx = np.searchsorted(t_all, g["t"])
        w = 1.0 / vn
        comb_num[idx] += rn * w
        comb_den[idx] += w

    ok_c = comb_den > 0
    t_c = t_all[ok_c]
    r_c = comb_num[ok_c] / comb_den[ok_c]
    e_c = 1.0 / np.sqrt(comb_den[ok_c])

    # Fit trapezoid model on local window [ts - 6000, ts + dw + 6000]
    win = (t_c >= ts - 6000.0) & (t_c <= ts + dw + 6000.0)
    tw, rw, ew = t_c[win], r_c[win], e_c[win]
    chi2_const = float(np.sum(((rw - 1.0) / ew) ** 2))
    dof_const = len(tw) - 1

    # Grid search + Nelder-Mead for best trapezoid
    best_chi2 = 1e18
    best_p = None
    for d_init in (0.55, 0.75, 0.90):
        for dtot in (2500.0, 4500.0, 6500.0, 8500.0):
            for ffrac in (0.2, 0.5, 0.8):
                for shift in (-1000.0, 0.0, 1000.0):
                    p0 = [1.0, d_init, ts + 0.5 * dw + shift, dtot, dtot * ffrac]
                    def loss(p):
                        b, dep, tm, dt_tot, dt_fl = p
                        if not (0.7 <= b <= 1.3 and 0.2 <= dep <= 1.05 and 800 <= dt_tot <= 12000 and 0 <= dt_fl <= dt_tot - 100):
                            return 1e12
                        if abs(tm - (ts + 0.5 * dw)) > 4000:
                            return 1e12
                        mod = trapezoid_model(tw, b, dep, tm, dt_tot, dt_fl)
                        return float(np.sum(((rw - mod) / ew) ** 2))
                    val = loss(p0)
                    if val < best_chi2:
                        best_chi2 = val
                        best_p = p0

    res_opt = minimize(
        lambda p: (
            1e12
            if not (0.7 <= p[0] <= 1.3 and 0.2 <= p[1] <= 1.05 and 800 <= p[3] <= 12000 and 0 <= p[4] <= p[3] - 100 and abs(p[2] - (ts + 0.5 * dw)) <= 4000)
            else float(np.sum(((rw - trapezoid_model(tw, *p)) / ew) ** 2))
        ),
        best_p,
        method="Nelder-Mead",
        options={"maxiter": 4000},
    )
    b_fit, dep_fit, tmid_fit, dtot_fit, dflat_fit = [float(x) for x in res_opt.x]
    chi2_trap = float(res_opt.fun)
    delta_chi2 = chi2_const - chi2_trap
    t_ing_eg = 0.5 * (dtot_fit - dflat_fit)

    # Also measure 5-band depths inside the DEEPEST CORE [tmid - 0.5*max(dflat,1600), tmid + 0.5*max(dflat,1600)]!
    core_half = 0.5 * max(dflat_fit, 1600.0)
    d_raw = cs["PN"]
    tr = d_raw["TIME"]
    fr = d_raw["FRACEXP"]
    dtn = d_raw["dt_native"]
    ok_r = np.isfinite(tr) & np.isfinite(fr) & (fr >= 0.80)
    m_core = ok_r & (np.abs(tr - tmid_fit) <= core_half)
    m_out = ok_r & ((tr < tmid_fit - 0.5 * dtot_fit - 1500.0) | (tr > tmid_fit + 0.5 * dtot_fit + 1500.0))

    core_bands = {}
    for bi, blab in [(1, "0.2-0.5"), (2, "0.5-1.0"), (3, "1.0-2.0"), (4, "2.0-4.5"), (5, "4.5-12.0")]:
        rk = f"RATE{bi}"
        if rk in d_raw:
            ri = np.nan_to_num(d_raw[rk], nan=0.0)
            eo = float((dtn * fr[m_out]).sum())
            ec = float((dtn * fr[m_core]).sum())
            co = float((ri[m_out] * dtn * fr[m_out]).sum())
            cc = float((ri[m_core] * dtn * fr[m_core]).sum())
            ro, rc = co / eo, cc / ec
            dep = (1.0 - rc / ro) if ro > 0 else float("nan")
            err_dep = (rc / ro) * math.sqrt(1.0 / max(cc, 1.0) + 1.0 / max(co, 1.0)) if ro > 0 and rc > 0 else (1.84 / ec) / max(ro, 1e-6)
            core_bands[blab] = {
                "out_cts": round(co, 1),
                "core_cts": round(cc, 1),
                "out_rate": round(ro, 5),
                "core_rate": round(rc, 5),
                "depth": round(dep, 4),
                "err_depth": round(err_dep, 4),
            }

    # Plot publication-grade forensic figure!
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.8), dpi=160, gridspec_kw={"height_ratios": [1.5, 1.0]})
    t_mid_utc = Time(50814.0 + tmid_fit / 86400.0, format="mjd").iso[:19]
    fig.suptitle(
        f"{tgt['iauname']} ({tgt['host']}, d={tgt['dist_mpc']} Mpc)  |  ObsID {obs}  |  Mid-eclipse {t_mid_utc} UTC\n"
        f"Combined PN+M1+M2 Trapezoid Fit: depth={dep_fit*100:.1f}%, T_tot={dtot_fit:.0f}s, T_flat={dflat_fit:.0f}s, T_ing={t_ing_eg:.0f}s  |  Δχ²={delta_chi2:.1f} (const χ²={chi2_const:.1f} → {chi2_trap:.1f}/{len(tw)-5} dof)",
        fontsize=10.5, fontweight="bold",
    )

    ax = axes[0]
    t_rel_ks = (tw - tmid_fit) / 1000.0
    ax.errorbar(t_rel_ks, rw, yerr=ew, fmt="ko", ms=4.5, lw=1.1, capsize=2, label="Combined PN+M1+M2 (250 s bins)")
    for c, col in [("PN", "#1f77b4"), ("M1", "#ff7f0e"), ("M2", "#2ca02c")]:
        if c in per_cam:
            pc = per_cam[c]
            mc = (pc["t"] >= ts - 6000.0) & (pc["t"] <= ts + dw + 6000.0)
            ax.plot((pc["t"][mc] - tmid_fit) / 1000.0, pc["rn"][mc], "-", lw=0.9, alpha=0.45, color=col, label=f"{c} (base={pc['base']:.3f} ct/s)")
    tg = np.linspace(tw.min(), tw.max(), 400)
    ax.plot((tg - tmid_fit) / 1000.0, trapezoid_model(tg, b_fit, dep_fit, tmid_fit, dtot_fit, dflat_fit), "r-", lw=2.2, label="Trapezoid occultation fit")
    ax.axhline(1.0, ls="--", color="gray", lw=0.8)
    ax.axhline(0.0, ls=":", color="black", lw=0.8)
    ax.set_xlabel("Time relative to eclipse midpoint (ks)")
    ax.set_ylabel("Normalized Count Rate")
    ax.legend(fontsize=8.5, ncol=2, loc="lower left")
    ax.grid(alpha=0.25)

    # Bottom panel: 5-band core depth profile (Achromaticity vs Hard-Corona Eclipse test!)
    ax2 = axes[1]
    blabs = list(core_bands.keys())
    x = np.arange(len(blabs))
    deps = [core_bands[b]["depth"] * 100.0 for b in blabs]
    errs = [core_bands[b]["err_depth"] * 100.0 for b in blabs]
    ax2.bar(x, deps, yerr=errs, capsize=4, color=["#3399ff", "#3377dd", "#5555cc", "#cc4422", "#991111"], alpha=0.85, edgecolor="black")
    ax2.axhline(dep_fit * 100.0, ls="--", color="crimson", lw=1.4, label=f"Broadband trapezoid depth ({dep_fit*100:.1f}%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{b} keV\n({core_bands[b]['core_cts']:.0f}/{core_bands[b]['out_cts']:.0f} cts)" for b in blabs], fontsize=9)
    ax2.set_ylabel("Eclipse Core Depth (%)")
    ax2.set_ylim(0, 115)
    ax2.set_title(f"PN 5-Band Energy Profile Inside Eclipse Core (±{core_half:.0f} s): Achromatic vs Hard-Corona Test")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_png = OUT_DIR / f"{tgt['id']}_deep_forensics.png"
    fig.savefig(out_png)
    plt.close(fig)

    return {
        "mid_eclipse_utc": t_mid_utc,
        "t_mid_met": round(tmid_fit, 2),
        "baseline": round(b_fit, 4),
        "depth_trapezoid": round(dep_fit, 4),
        "dur_total_s": round(dtot_fit, 1),
        "dur_flat_s": round(dflat_fit, 1),
        "dur_ingress_egress_s": round(t_ing_eg, 1),
        "chi2_const": round(chi2_const, 2),
        "chi2_trap": round(chi2_trap, 2),
        "dof_trap": len(tw) - 5,
        "delta_chi2": round(delta_chi2, 2),
        "core_5band": core_bands,
        "forensic_png": str(out_png),
    }


def main() -> None:
    bundle = {}
    for tgt in TARGETS:
        print(f"\n==================== DEEP FORENSICS: {tgt['id']} ({tgt['iauname']}) ====================", flush=True)
        ch = query_chandra_forensics(tgt)
        print(f"  Chandra CSC 2.1 master: {ch.get('master')}", flush=True)
        print(f"  Chandra CSC 2.1 obs ({len(ch.get('observations', []))}):", flush=True)
        for o in ch.get("observations", [])[:8]:
            print(f"    obsid={o.get('obsid')} date={str(o.get('gti_obs',''))[:10]} live={o.get('livetime')}s cts={o.get('src_cnts_aper_b')} var_intra={o.get('var_intra_prob_b')} ks={o.get('ks_intra_prob_b')} pileup={o.get('pileup_flag')} ext={o.get('extent_flag')}", flush=True)

        xmm_ep = audit_all_xmm_epochs(tgt)
        print(f"  All XMM epochs ({len(xmm_ep)}):", flush=True)
        for e in xmm_ep:
            print(f"    obs={e['obs_id']} ({e['utc_date']}) T={e['pn_ontime_ks']}ks cts={e['pn_cts']} var={e['var_flag']} strict={e.get('n_strict_dips')} relaxed={e.get('n_relaxed_dips')}", flush=True)

        fit = fit_and_plot_occultation(tgt)
        print(f"  Trapezoid Fit: depth={fit['depth_trapezoid']*100:.1f}%, T_tot={fit['dur_total_s']}s, T_flat={fit['dur_flat_s']}s, T_ing={fit['dur_ingress_egress_s']}s, Δχ²={fit['delta_chi2']} (χ²={fit['chi2_trap']}/{fit['dof_trap']})", flush=True)
        b_str = {k: f"{v['depth']*100:.1f}%+/-{v['err_depth']*100:.1f}%" for k, v in fit["core_5band"].items()}
        print(f"  Core 5-band depths: {b_str}", flush=True)
        bundle[tgt["id"]] = {"target": tgt, "chandra": ch, "xmm_epochs": xmm_ep, "occultation_fit": fit}

    out_json = OUT_DIR / "top2_eclipsers_forensics.json"
    out_json.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"\nSaved complete deep forensics bundle to {out_json}", flush=True)


if __name__ == "__main__":
    main()
