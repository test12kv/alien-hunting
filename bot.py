def lookup_star_catalogs(target_name, ra=None, dec=None):
    """Query NASA TOI, TESS EBs, ASAS-SN, Gaia DR3, LIVE AAVSO VSX, and SIMBAD."""
    notes = []
    upper = target_name.upper().strip()
    tic_num = upper.replace("TIC", "").strip() if upper.startswith("TIC") else None

    coord = None
    if ra is not None and dec is not None:
        try:
            coord = SkyCoord(float(ra), float(dec), unit="deg")
            ra_deg, dec_deg = float(ra), float(dec)
        except Exception:
            coord = None

    print(f"    [Lookup] {target_name} @ ra={ra}, dec={dec}")

    # 1. NASA Exoplanet Archive (TOIs / Confirmed Planets)
    if tic_num and tic_num.isdigit():
        try:
            url = (
                "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
                f"?query=select+toi,tfopwg_disp,pl_orbper+from+toi+where+tid={tic_num}&format=json"
            )
            r = requests.get(url, timeout=12)
            if r.status_code == 200 and r.json():
                d = r.json()[0]
                disp = d.get("tfopwg_disp", "?")
                per = d.get("pl_orbper")
                per_str = f", P={float(per):.2f}d" if per else ""
                notes.append(f"TOI-{d.get('toi')} ({disp}{per_str})")
        except Exception as e:
            print(f"    [Lookup TOI err] {e}")

    # 2. LIVE AAVSO VSX API (radius in degrees: 15 arcsec = 0.0042 deg)
    if coord is not None:
        try:
            r = requests.get(
                "https://www.aavso.org/vsx/index.php",
                params={
                    "view": "api.list",
                    "ra": f"{ra_deg:.6f}",
                    "dec": f"{dec_deg:.6f}",
                    "radius": "0.0042",
                    "format": "json",
                },
                timeout=12,
            )
            if r.status_code == 200:
                objs = r.json().get("VSXObjects", {}).get("VSXObject", [])
                if isinstance(objs, dict):
                    objs = [objs]
                if objs:
                    best = min(
                        objs,
                        key=lambda o: coord.separation(SkyCoord(float(o["RA2000"]), float(o["Declination2000"]), unit="deg")).arcsec,
                    )
                    sep = coord.separation(SkyCoord(float(best["RA2000"]), float(best["Declination2000"]), unit="deg")).arcsec
                    p_val = best.get("Period")
                    per_str = f", P={float(p_val):.2f}d" if p_val else ""
                    notes.append(f"VSX: {best.get('Name')} [{best.get('VariabilityType', '?')}{per_str}, {sep:.1f}\"]")
        except Exception as e:
            print(f"    [Lookup VSX err] {e}")

    if coord is not None:
        # 3. TESS EB Catalog (Prsa+ 2022) via coordinate cone search (avoids TIC string/int mismatch)
        try:
            rows = _tap_query(
                VIZIER_TAP,
                f"SELECT TOP 1 * FROM \"J/ApJS/258/16/tess-ebs\" WHERE 1=CONTAINS(POINT('ICRS', RAJ2000, DEJ2000), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, 0.0028))",
            )
            if rows:
                row = rows[0]
                per_val = next((row.get(k) for k in ("Per", "Period", "P0") if row.get(k) is not None), None)
                per_str = f" (P={float(per_val):.2f}d)" if per_val is not None else ""
                notes.append(f"TESS EB{per_str}")
        except Exception as e:
            print(f"    [Lookup TESS-EB err] {e}")

        # 4. TESS Ten Thousand EB Catalog (Kostov+ 2025)
        try:
            rows = _tap_query(
                VIZIER_TAP,
                f"SELECT TOP 1 * FROM \"J/ApJS/279/50/table2\" WHERE 1=CONTAINS(POINT('ICRS', RAJ2000, DEJ2000), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, 0.0028))",
            )
            if rows:
                notes.append("TESS-10k EB")
        except Exception as e:
            print(f"    [Lookup TESS-10k err] {e}")

        # 5. ASAS-SN Variable Stars (II/366/catalog)
        try:
            rows = _tap_query(
                VIZIER_TAP,
                f"SELECT TOP 3 * FROM \"II/366/catalog\" WHERE 1=CONTAINS(POINT('ICRS', RAJ2000, DEJ2000), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, 0.0028))",
            )
            if rows:
                row = rows[0]
                a_id = row.get("ASASSN-V") or row.get("Name") or "ASAS-SN"
                a_type = row.get("Type") or "?"
                p_val = row.get("Per")
                per_str = f", P={float(p_val):.2f}d" if p_val is not None else ""
                notes.append(f"ASAS-SN: {a_id} [{a_type}{per_str}]")
        except Exception as e:
            print(f"    [Lookup ASAS-SN err] {e}")

        # 6. Gaia DR3 Eclipsing Binaries (I/358/veb) & Variables (I/358/vclassre)
        try:
            rows = _tap_query(
                VIZIER_TAP,
                f"SELECT TOP 1 * FROM \"I/358/veb\" WHERE 1=CONTAINS(POINT('ICRS', RA_ICRS, DE_ICRS), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, 0.0015))",
            )
            if rows:
                f_val = rows[0].get("Freq")
                per_str = f" (P={1.0 / float(f_val):.2f}d)" if f_val and float(f_val) > 0 else ""
                notes.append(f"Gaia DR3 EB{per_str}")
            else:
                rows2 = _tap_query(
                    VIZIER_TAP,
                    f"SELECT TOP 1 * FROM \"I/358/vclassre\" WHERE 1=CONTAINS(POINT('ICRS', RA_ICRS, DE_ICRS), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, 0.0015))",
                )
                if rows2:
                    notes.append(f"Gaia DR3 Var [{rows2[0].get('Class', '?')}]")
        except Exception as e:
            print(f"    [Lookup Gaia err] {e}")

        # 7. SIMBAD (direct TAP cone search, sorted by closest match)
        try:
            rows = _tap_query(
                SIMBAD_TAP,
                f"SELECT TOP 5 main_id, otype, ra, dec FROM basic WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, 0.0028))",
            )
            if rows:
                best = min(
                    rows,
                    key=lambda rw: coord.separation(SkyCoord(float(rw["ra"]), float(rw["dec"]), unit="deg")).arcsec,
                )
                otype = str(best.get("otype") or "").strip()
                if otype and otype not in ("--", "nan", "*"):
                    notes.append(f"SIMBAD: {best.get('main_id')} [{otype}]")
        except Exception as e:
            print(f"    [Lookup SIMBAD err] {e}")

    return " | ".join(notes) if notes else "UNCATALOGED / UNKNOWN!"


if __name__ == "__main__":
    run_cycle()
