"""Verify exact ESA XSA 5XMM-DR15 columns, AIO SRCTSR FITS schema, and CfA VizieR HECATE/GLADE+ schemas."""
from __future__ import annotations

import gzip
import io
import json
import subprocess
import tarfile
import urllib.parse

from astropy.io import fits
from astropy.table import Table

XSA_TAP = "https://nxsa.esac.esa.int/tap-server/tap/sync"
XSA_AIO = "https://nxsa.esac.esa.int/nxsa-sl/servlet/data-action-aio"


def xsa_query(adql: str, timeout: int = 25) -> list[dict]:
    url = XSA_TAP + "?" + urllib.parse.urlencode({
        "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql
    })
    p = subprocess.run(["curl", "-fsSLk", "--max-time", str(timeout), url], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"XSA curl rc={p.returncode}: {p.stderr[:200]}")
    js = json.loads(p.stdout)
    cols = [m["name"] for m in js.get("metadata", [])]
    return [dict(zip(cols, r)) for r in js.get("data", [])]


def main() -> None:
    print("=== 1. xsa.v_epic_source_cat KEY COLUMNS ===", flush=True)
    cols = [c["column_name"] for c in xsa_query(
        "SELECT column_name FROM TAP_SCHEMA.columns WHERE table_name = 'xsa.v_epic_source_cat'"
    )]
    print(f"Total cols: {len(cols)}", flush=True)
    keys = [c for c in cols if any(k in c.lower() for k in [
        "obs", "src", "iauname", "ra", "dec", "cts", "flux", "chi", "var", "time", "flag", "class", "pn_", "m1_", "m2_", "ep_", "sc_"
    ]) and not any(b in c.lower() for b in ["_1_", "_2_", "_3_", "_4_", "_5_", "_9_", "err", "hr", "offax", "det_ml", "extent", "rate"])]
    print("Filtered cols:", keys[:120], flush=True)

    print("\n=== 2. LIVE TEST ON NGC 55 ULX (DIPPER CONTROL) ===", flush=True)
    # Pick columns that exist
    want = [c for c in [
        "obs_id", "pps_srcnum", "srcid", "iauname", "ra", "dec",
        "ep_cts", "pn_cts", "m1_cts", "m2_cts",
        "pn_ontime", "m1_ontime", "m2_ontime", "pn_maskfrac", "m1_maskfrac", "m2_maskfrac",
        "chi2prob", "var_flag", "sum_flag", "fvar", "classx_class", "classx_outlier",
        "gaiadr3_parallax"
    ] if c in cols]
    print("Matched cols:", want, flush=True)
    q = (
        f"SELECT TOP 5 {', '.join(want)} FROM xsa.v_epic_source_cat "
        "WHERE obs_id IS NOT NULL "
        "AND 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',3.8708,-39.2219,0.05)) "
        "AND pn_cts > 500 AND m1_cts > 200 ORDER BY ep_cts DESC"
    )
    rows = xsa_query(q)
    for r in rows[:3]:
        print(" ", r, flush=True)

    if rows:
        obs_id = str(rows[0]["obs_id"]).zfill(10)
        src_num = int(rows[0]["pps_srcnum"])
        src_hex = f"{src_num:03X}"
        print(f"\n=== 3. LIVE AIO SRCTSR TEST: obs_id={obs_id}, pps_srcnum={src_num} (hex {src_hex}) ===", flush=True)
        for params in [
            {"obsno": obs_id, "level": "PPS", "name": "SRCTSR", "sourceno": src_hex},
            {"obsno": obs_id, "level": "PPS", "name": "SRCTSR", "instname": "PN", "sourceno": src_hex},
            {"obsno": obs_id, "level": "PPS", "name": "SRCTSR"},
        ]:
            url = XSA_AIO + "?" + urllib.parse.urlencode(params)
            p = subprocess.run(["curl", "-fsSLk", "--max-time", "30", url], capture_output=True)
            print(f"  params={params} -> rc={p.returncode}, bytes={len(p.stdout)}, head={p.stdout[:30]!r}", flush=True)
            if p.returncode == 0 and len(p.stdout) > 500:
                try:
                    with tarfile.open(fileobj=io.BytesIO(p.stdout), mode="r:*") as tf:
                        names = tf.getnames()
                        print(f"    TAR members ({len(names)}): {names[:10]}", flush=True)
                        for m in names:
                            if "SRCTSR" in m.upper() and (m.endswith(".FTZ") or m.endswith(".FIT")):
                                raw = tf.extractfile(m).read()
                                if raw[:2] == b"\x1f\x8b":
                                    raw = gzip.decompress(raw)
                                with fits.open(io.BytesIO(raw)) as hdul:
                                    print(f"    FITS {m}: HDUs={[(h.name, getattr(h,'columns',None) and h.columns.names) for h in hdul]}", flush=True)
                                    if len(hdul) > 1 and "RATE" in hdul[1].columns.names:
                                        d = hdul[1].data
                                        print(f"      rows={len(d)}, dt={float(d['TIME'][1]-d['TIME'][0]):.1f}s, RATE med={float(d['RATE'].mean()):.3f}, FRACEXP min/med={float(d['FRACEXP'].min()):.2f}/{float(d['FRACEXP'].mean()):.2f}", flush=True)
                                if "PNS" in m or "M1S" in m:
                                    continue
                                break
                    break
                except Exception as e:
                    print(f"    not tar ({e}), trying direct FITS...", flush=True)
                    with fits.open(io.BytesIO(p.stdout)) as hdul:
                        print(f"    DIRECT FITS: HDUs={[(h.name, getattr(h,'columns',None) and h.columns.names) for h in hdul]}", flush=True)
                    break

    print("\n=== 4. CfA VIZIER HECATE (J/MNRAS/506/1896) & GLADE+ (VII/281) SCHEMA ===", flush=True)
    for cat in ["J/MNRAS/506/1896/hecate", "J/MNRAS/506/1896", "VII/281/glade2"]:
        url = f"https://vizier.cfa.harvard.edu/viz-bin/votable?-source={urllib.parse.quote(cat)}&-out.max=2&-out.all=1"
        p = subprocess.run(["curl", "-fsSLk", "--max-time", "20", url], capture_output=True)
        if p.returncode == 0 and len(p.stdout) > 200:
            try:
                t = Table.read(io.BytesIO(p.stdout), format="votable")
                print(f"  {cat}: {len(t)} rows, cols({len(t.colnames)})={t.colnames[:25]}", flush=True)
            except Exception as e:
                print(f"  {cat}: parse err {e}", flush=True)
        else:
            print(f"  {cat}: curl rc={p.returncode}", flush=True)


if __name__ == "__main__":
    main()
