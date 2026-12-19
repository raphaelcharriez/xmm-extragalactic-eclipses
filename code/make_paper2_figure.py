"""Generate publication-grade 4-panel Figure 1 for Paper #2:
'Two Unreported Extragalactic X-Ray Occultations in 5XMM-DR15: A Multi-Mission Eclipsing ULX
in NGC 4449 and a One-Off Achromatic Double-Trough Event in NGC 2403'

Panels:
  (A) NGC 4449 X5 (5XMM J122817.8+440633, ObsID 0824450801, 2018-05-12): PN+M1+M2 combined light curve + trapezoid fit + flat sibling control
  (B) NGC 4449 X5 Multi-Mission Confirmation: Chandra ObsID 10875 (2009-03-07, 0.5" PSF, r<=2.5") Hard (2-7 keV) & Soft (0.5-1.2 keV) egress + flat sibling
  (C) NGC 2403 J073655 (5XMM J073655.6+653540, ObsID 0870870801, 2021-04-23): PN+M1+M2 double-trough occultation + flat sibling NGC 2403 X-1
  (D) 5-Band (0.2-12 keV) Core Depth Comparison: Achromatic NGC 2403 J073655 vs Hard-Corona/Soft-Nebula NGC 4449 X5 (XMM + Chandra!)
"""
from __future__ import annotations

import gzip
import io
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

from xcube.xmm_deep_forensics import trapezoid_model
from xcube.xmm_dip_scan import rebin_camera, retrieve_srctsr

PAPER2_DIR = Path("data/xcube/paper2_xmm_eclipses")
PAPER2_DIR.mkdir(parents=True, exist_ok=True)
OUT_PNG = PAPER2_DIR / "fig1_extragalactic_eclipses.png"


def combined_3cam_curve(obs: str, src: int, t_mid: float, dt: float = 250.0, half_win: float = 8500.0):
    cs = retrieve_srctsr(obs, src)
    origin = min(float(np.nanmin(v["TIME"])) for v in cs.values() if np.isfinite(v["TIME"]).any())
    cams = {c: rebin_camera(cs[c], origin, dt) for c in ("PN", "M1", "M2") if c in cs}
    cams = {k: v for k, v in cams.items() if v is not None}

    t_all = np.unique(np.concatenate([g["t"] for g in cams.values()]))
    num = np.zeros_like(t_all)
    den = np.zeros_like(t_all)
    for c, g in cams.items():
        r = g["cts"] / g["exp"]
        v = np.maximum(g["var_cts"], np.maximum(g["cts"], 0.0) + np.maximum(g["bkg_cts"], 0.0) + 1.84**2) / (g["exp"] ** 2)
        out_m = (g["t"] < t_mid - 4500.0) | (g["t"] > t_mid + 4500.0)
        base = float(g["cts"][out_m].sum() / g["exp"][out_m].sum())
        rn = r / base
        vn = v / (base ** 2)
        idx = np.searchsorted(t_all, g["t"])
        w = 1.0 / vn
        num[idx] += rn * w
        den[idx] += w

    ok = den > 0
    tc = t_all[ok]
    rc = num[ok] / den[ok]
    ec = 1.0 / np.sqrt(den[ok])
    m = np.abs(tc - t_mid) <= half_win
    return (tc[m] - t_mid) / 1000.0, rc[m], ec[m]


def sibling_pn_curve(obs: str, src: int, t_mid: float, dt: float = 500.0, half_win: float = 8500.0):
    cs = retrieve_srctsr(obs, src)
    origin = float(np.nanmin(cs["PN"]["TIME"]))
    g = rebin_camera(cs["PN"], origin, dt)
    r = g["cts"] / g["exp"]
    out_m = (g["t"] < t_mid - 4500.0) | (g["t"] > t_mid + 4500.0)
    base = float(g["cts"][out_m].sum() / g["exp"][out_m].sum())
    m = np.abs(g["t"] - t_mid) <= half_win
    return (g["t"][m] - t_mid) / 1000.0, r[m] / base


def fetch_chandra_10875_curves():
    url = "https://heasarc.gsfc.nasa.gov/FTP/chandra/data/byobsid/5/10875/primary/acisf10875N004_evt2.fits.gz"
    p = subprocess.run(["curl", "-fsSLk", "--max-time", "90", url], capture_output=True)
    if p.returncode != 0 or len(p.stdout) < 10000:
        raise RuntimeError(f"Chandra 10875 download failed rc={p.returncode}")
    with fits.open(io.BytesIO(gzip.decompress(p.stdout))) as hdul:
        ev = hdul["EVENTS"].data
        hdr = hdul["EVENTS"].header
        xcol = ev.columns.names.index("x") + 1
        ycol = ev.columns.names.index("y") + 1
        x, y, t, en = np.asarray(ev["x"], float), np.asarray(ev["y"], float), np.asarray(ev["time"], float), np.asarray(ev["energy"], float)
        t_min, t_max = float(t.min()), float(t.max())
        edges = np.arange(t_min, t_max, 2000.0)
        centers_ks = (0.5 * (edges[:-1] + edges[1:]) - t_min) / 1000.0

        def extract(ra0: float, dec0: float):
            x0 = hdr[f"TCRPX{xcol}"] + (ra0 - hdr[f"TCRVL{xcol}"]) * np.cos(np.radians(hdr[f"TCRVL{ycol}"])) / hdr[f"TCDLT{xcol}"]
            y0 = hdr[f"TCRPX{ycol}"] + (dec0 - hdr[f"TCRVL{ycol}"]) / hdr[f"TCDLT{ycol}"]
            rp = np.hypot(x - x0, y - y0)
            m8 = (rp <= 8.0) & (en >= 500) & (en <= 7000)
            x0, y0 = float(np.median(x[m8])), float(np.median(y[m8]))
            rp = np.hypot(x - x0, y - y0)
            ms = rp <= 5.0
            h_soft, _ = np.histogram(t[ms & (en >= 500) & (en < 1200)], bins=edges)
            h_hard, _ = np.histogram(t[ms & (en >= 2000) & (en <= 7000)], bins=edges)
            h_all, _ = np.histogram(t[ms & (en >= 500) & (en <= 7000)], bins=edges)
            return h_soft, h_hard, h_all

        s_soft, s_hard, s_all = extract(187.07430, 44.10938)
        _, _, sib_all = extract(187.03917, 44.08583)
    return centers_ks, s_soft, s_hard, s_all, sib_all


def main() -> None:
    forensics = json.loads(Path("data/xcube/lead1_xmm_dips/deep_forensics/top2_eclipsers_forensics.json").read_text())
    ref = json.loads(Path("data/xcube/lead1_xmm_dips/deep_forensics/referee_audit_top2.json").read_text())

    f4449 = forensics["NGC4449_J122817"]["occultation_fit"]
    f2403 = forensics["NGC2403_J073655"]["occultation_fit"]

    print("Fetching XMM & Chandra light curves for Figure 1...", flush=True)
    t44, r44, e44 = combined_3cam_curve("0824450801", 3, f4449["t_mid_met"], dt=250.0, half_win=8500.0)
    ts44, rs44 = sibling_pn_curve("0824450801", 2, f4449["t_mid_met"], dt=500.0, half_win=8500.0)

    t24, r24, e24 = combined_3cam_curve("0870870801", 3, f2403["t_mid_met"], dt=250.0, half_win=8500.0)
    ts24, rs24 = sibling_pn_curve("0870870801", 1, f2403["t_mid_met"], dt=500.0, half_win=8500.0)

    tc_ks, c_soft, c_hard, c_all, c_sib = fetch_chandra_10875_curves()

    plt.rcParams.update({"font.size": 9.5, "axes.linewidth": 0.9})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=300)

    # Panel A: NGC 4449 X5 XMM-Newton 2018-05-12
    ax = axes[0, 0]
    ax.axvspan(-f4449["dur_flat_s"] / 2000.0, f4449["dur_flat_s"] / 2000.0, color="#d62728", alpha=0.10)
    ax.errorbar(t44, r44, yerr=e44, fmt="ko", ms=3.8, lw=0.9, capsize=1.8, label="NGC 4449 X5 (PN+M1+M2, 250 s)")
    tg = np.linspace(-8.5, 8.5, 400)
    mod44 = trapezoid_model(tg * 1000.0, f4449["baseline"], f4449["depth_trapezoid"], 0.0, f4449["dur_total_s"], f4449["dur_flat_s"])
    ax.plot(tg, mod44, color="#d62728", lw=2.0, label=f"Trapezoid fit (T_tot={f4449['dur_total_s']/1000:.1f} ks, Δχ²={f4449['delta_chi2']:.0f})")
    ax.plot(ts44, rs44 + 0.72, "s-", ms=2.8, lw=1.0, color="#2ca02c", alpha=0.85, label="Same-CCD sibling J122809 (+0.72)")
    ax.axhline(1.72, ls=":", color="#2ca02c", lw=0.7, alpha=0.6)
    ax.axhline(1.0, ls="--", color="gray", lw=0.8)
    ax.axhline(0.0, ls=":", color="black", lw=0.7)
    ax.set_xlim(-8.5, 8.5)
    ax.set_ylim(-0.12, 2.25)
    ax.set_xlabel("Time relative to mid-eclipse (ks)")
    ax.set_ylabel("Normalized Count Rate")
    ax.set_title("(A) NGC 4449 X5 — XMM-Newton ObsID 0824450801 (2018-05-12)", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.8, loc="upper right", framealpha=0.92)
    ax.grid(alpha=0.22)

    # Panel B: NGC 4449 X5 Chandra 2009-03-07 Multi-Mission Confirmation!
    ax = axes[0, 1]
    steady_m = tc_ks >= 12.0
    bh = float(np.mean(c_hard[steady_m]))
    bs = float(np.mean(c_soft[steady_m]))
    bsib = float(np.mean(c_sib[steady_m]))
    ax.axvspan(0.0, 6.0, color="#d62728", alpha=0.12, label="Chandra eclipse egress (0–6 ks)")
    ax.errorbar(tc_ks, c_hard / bh, yerr=np.sqrt(np.maximum(c_hard, 1.0)) / bh, fmt="o-", ms=4.0, lw=1.3, color="#b22222", capsize=1.8, label="Hard 2–7 keV (87.2% drop, r≤2.5\")")
    ax.errorbar(tc_ks, c_soft / bs, yerr=np.sqrt(np.maximum(c_soft, 1.0)) / bs, fmt="^-", ms=3.8, lw=1.1, color="#1f77b4", alpha=0.85, capsize=1.6, label="Soft 0.5–1.2 keV (39.3% drop, <50 pc)")
    ax.plot(tc_ks, c_sib / bsib + 0.85, "s-", ms=2.8, lw=1.0, color="#2ca02c", alpha=0.85, label="Same-CCD sibling J122809 (+0.85)")
    ax.axhline(1.85, ls=":", color="#2ca02c", lw=0.7, alpha=0.6)
    ax.axhline(1.0, ls="--", color="gray", lw=0.8)
    ax.axhline(0.0, ls=":", color="black", lw=0.7)
    ax.set_xlim(0, 58)
    ax.set_ylim(-0.12, 2.38)
    ax.set_xlabel("Time since Chandra ObsID 10875 start (ks)")
    ax.set_ylabel("Normalized Count Rate (2 ks bins)")
    ax.set_title("(B) NGC 4449 X5 — Chandra ObsID 10875 (2009-03-07, 0.5\" PSF)", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.6, loc="lower right", framealpha=0.94)
    ax.grid(alpha=0.22)

    # Panel C: NGC 2403 J073655 XMM-Newton 2021-04-23 Double-Trough Occultation!
    ax = axes[1, 0]
    ax.axvspan(-2.6, -0.4, color="#1f77b4", alpha=0.12, label="Trough 1 (80–95%) & Trough 2 (52–75%)")
    ax.axvspan(1.1, 3.0, color="#1f77b4", alpha=0.12)
    ax.errorbar(t24, r24, yerr=e24, fmt="ko", ms=3.8, lw=0.9, capsize=1.8, label="NGC 2403 J073655 (PN+M1+M2, 250 s)")
    mod24 = trapezoid_model(tg * 1000.0, f2403["baseline"], f2403["depth_trapezoid"], 0.0, f2403["dur_total_s"], f2403["dur_flat_s"])
    ax.plot(tg, mod24, color="#1f77b4", lw=1.8, ls="--", label=f"Trapezoid envelope (T_tot={f2403['dur_total_s']/1000:.1f} ks, Δχ²={f2403['delta_chi2']:.0f})")
    ax.plot(ts24, rs24 + 0.72, "s-", ms=2.8, lw=1.0, color="#2ca02c", alpha=0.85, label="Same-CCD sibling NGC 2403 X-1 (+0.72)")
    ax.axhline(1.72, ls=":", color="#2ca02c", lw=0.7, alpha=0.6)
    ax.axhline(1.0, ls="--", color="gray", lw=0.8)
    ax.axhline(0.0, ls=":", color="black", lw=0.7)
    ax.set_xlim(-8.5, 8.5)
    ax.set_ylim(-0.15, 2.25)
    ax.set_xlabel("Time relative to occultation midpoint (ks)")
    ax.set_ylabel("Normalized Count Rate")
    ax.set_title("(C) NGC 2403 J073655 — XMM-Newton ObsID 0870870801 (2021-04-23)", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.8, loc="upper right", framealpha=0.92)
    ax.grid(alpha=0.22)

    # Panel D: 5-Band Core Eclipse Depth Comparison (NGC 2403 Achromatic vs NGC 4449 Hard-Corona/Soft-Nebula!)
    ax = axes[1, 1]
    bands = ["0.2-0.5", "0.5-1.0", "1.0-2.0", "2.0-4.5", "4.5-12.0"]
    x = np.arange(len(bands))
    w = 0.34
    d24 = [f2403["core_5band"][b]["depth"] * 100.0 for b in bands]
    e24b = [f2403["core_5band"][b]["err_depth"] * 100.0 for b in bands]
    d44 = [f4449["core_5band"][b]["depth"] * 100.0 for b in bands]
    e44b = [f4449["core_5band"][b]["err_depth"] * 100.0 for b in bands]

    ax.bar(x - w / 2, d24, width=w, yerr=e24b, capsize=3, color="#1f77b4", alpha=0.85, edgecolor="black", lw=0.7, label="NGC 2403 J073655 (XMM PN: achromatic)")
    ax.bar(x + w / 2, d44, width=w, yerr=e44b, capsize=3, color="#d62728", alpha=0.85, edgecolor="black", lw=0.7, label="NGC 4449 X5 (XMM PN: hard-core eclipse)")

    # Overlay Chandra 2.5" PSF 3-band points for NGC 4449 X5!
    cb = ref["ngc4449_chandra"]["10875"]["bands"]
    ax.plot(
        [1 + w / 2, 2 + w / 2, 3.25 + w / 2],
        [cb["0.5-1.2"]["depth_pct"], cb["1.2-2.0"]["depth_pct"], cb["2.0-7.0"]["depth_pct"]],
        "D", ms=7.0, color="#ffd700", markeredgecolor="black", markeredgewidth=1.0, zorder=10,
        label="NGC 4449 X5 Chandra 2009 (r≤2.5\" PSF)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\nkeV" for b in bands], fontsize=8.8)
    ax.set_ylabel("Eclipse / Occultation Core Depth (%)")
    ax.set_ylim(0, 112)
    ax.set_title("(D) Multi-Band Core Depth: Achromatic vs. Hard-Corona/Soft-Nebula", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.8, loc="upper left", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved publication Figure 1 -> {OUT_PNG} ({OUT_PNG.stat().st_size/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
