"""Transcribe the supplied tables and retain a hash-checked source inventory."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import exp, pi
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree
from zipfile import ZipFile

RUN = Path(__file__).resolve().parent
SOURCES = {
    "hartono": ("5VGPDVGB", "L7SKR73P", "c085678a27172f0f9875d194cda6de18403753743fdf97a76b49384857bec196", "10.1021/je401081e", "PDF p. 6 (printed p. 1813), Tables 10 and 11"),
    "hartono_si": ("MTGKTMAL", "582BLNR4", "8a46e75b131f7b2e296956add89e65548392af0ba027d3db626707574dc38ce0", "10.1021/je401081e", "PDF pp. 9–10, Tables S1 and S2"),
    "wong": ("S5ZNG53C", "KRAEQGSG", "b74d560988d35c272e3343f9425f3d4ed7e1acbfbbc1f138f7c9812edb0022d5", "10.1016/j.jngse.2016.10.029", "PDF pp. 3, 5–6, §2.2, Table 3 and Eq. 9"),
    "luo": ("RPQNUEG3", "Y5EJSMXP", "ffe555f4afdab14fc5f8021c158b143850a2234d18b529570d6292232d05b11f", "10.1016/j.ces.2014.10.013", "PDF pp. 2–5, Eqs. 5–9, 15–16 and §3.1–3.2"),
    "luo_si": ("RPQNUEG3", None, "30a5ee97347130b931ddfc4cd861d54bbbd580e1a648374355daccc8b6faf629", "10.1016/j.ces.2014.10.013", "OOXML word/document.xml, Tables 1–3"),
    "conway": ("RMRTFAC8", "BUFM7SJA", "bb421cd2ae52d0d97b99fa13eea4d3ef9ec3627d37846b9c30f10259ea8d05c4", "10.1016/j.ces.2014.12.053", "PDF pp. 4 and 7 (pp. 449, 452), §2.2 and Fig. 6"),
    "conway_si": ("RMRTFAC8", None, "90743ba4bac3f97be3a2d1ad3a748fdf63e1e360e884b05f71efd90b15577862", "10.1016/j.ces.2014.12.053", "PDF pp. 2–7, Table S2; pp. 7–8, Table S3"),
    "putta": ("VR43Z4ZX", "BSUB8BSF", "fac3789d1ff6baa53e226638a2505ee3f3ff10433e4af89ef0a8e27785771e99", "10.1016/j.ijggc.2016.08.009", "PDF pp. 3 and 8 (printed pp. 340 and 345), §2 and §4.2"),
    "versteeg": (None, "RBJRWHQZ", "a844567b8aa74a75f2c4cb81f80215a4e8920e65ccf9fc6d4692793addd0bdc5", "10.1021/je00051a011", "PDF p. 2 (printed p. 30), Eqs. 4–6"),
}
DOWNLOADS = {"luo_si": "1-s2.0-S0009250914005818-mmc1.doc", "conway_si": "1-s2.0-S0009250914007726-mmc1.pdf"}
DECIMAL = r"\d+\.\d+"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def csv_out(path, rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pages(path):
    return subprocess.check_output(["pdftotext", "-layout", path, "-"], text=True, timeout=15).split("\f")


def hartono(main, si):
    """Use the main table's column positions and the SI's within-condition order."""
    page = pages(main)[5]
    supplements = pages(si)
    result = []
    for wt, table, supplement, pdf_page, expected in [(6.2, 10, "S1", 9, 39), (30, 11, "S2", 10, 23)]:
        right_column = "\n".join(line[80:] for line in page.splitlines())
        body = re.split(r"\n\s+a\n", right_column.split(f"Table {table}.", 1)[1], maxsplit=1)[0]
        lines = body.splitlines()
        header = next(line for line in lines if "(0.0000)" in line)
        centers = [m.start() + len(m.group()) / 2 for m in re.finditer(r"\(0\.\d{4}\)", header)]
        loadings = [0, .1, .2, .36, .47] if table == 10 else [0, .2, .4, .5]
        x_feed = [m.group()[1:-1] for m in re.finditer(r"\(0\.\d{4}\)", header)]
        entries = defaultdict(list)
        for line in lines[lines.index(header) + 1:]:
            # The left column is running text. The 4.79 followed by superscript 10 is
            # Browning–Weiland's cited comparison at 25.2 °C, with no SI counterpart.
            temperature = re.search(r"^\s+(\d{2}(?:\.\d)?)\s{2,}", line)
            if not temperature:
                continue
            for m in re.finditer(r"\d+\.\d{2}\b", line[temperature.end():]):
                start = temperature.end() + m.start()
                column = min(range(len(centers)), key=lambda index: abs(start + 2 - centers[index]))
                entries[float(temperature[1]), loadings[column]].append(m.group())
        seen = defaultdict(int)
        row_count = 0
        for line in supplements[pdf_page - 1].splitlines():
            if match := re.search(r"Loading = (\d\.\d+)", line):
                loading = float(match[1])
            if not (match := re.fullmatch(rf"\s+({DECIMAL})\s+({DECIMAL})\s+({DECIMAL})\s*", line)):
                continue
            temperature, p, x = match.groups()
            key = (float(temperature), loading)
            repeat = seen[key]
            kh = entries[key][repeat]
            seen[key] += 1
            row_count += 1
            ratio = exp(240 / (float(temperature) + 273.15)) / 3.04
            hx_n2o = float(p) * 1e7 / float(x)
            result.append(dict(row_id=f"H-{supplement}-{row_count:02}", table=table, main_pdf_page=6,
                               si_table=supplement, si_pdf_page=pdf_page, repeat=repeat + 1,
                               unloaded_mea_mass_pct=wt, temperature_C=temperature, loading_mol_mol=loading,
                               apparent_co2_x_printed=x_feed[loadings.index(loading)], p_n2o_kPa=p,
                               x_n2o_times_10000=x, kh_n2o_kPa_m3_mol=kh,
                               hx_n2o_Pa=hx_n2o, analogy_co2_over_n2o=ratio,
                               hx_co2_analogy_Pa=hx_n2o * ratio, hc_co2_analogy_Pa_m3_mol=float(kh) * 1000 * ratio,
                               implied_apparent_density_mol_m3=hx_n2o / (1000 * float(kh))))
        assert row_count == expected and all(len(values) == seen[key] for key, values in entries.items())
    return result


def wong(path):
    body = pages(path)[4].split("Table 3\n", 1)[1]
    rows = []
    for line in body.splitlines():
        match = re.fullmatch(rf"\s*(?:({DECIMAL})\s+)?({DECIMAL})\s+({DECIMAL})\s+±\s+({DECIMAL})\s+"
                             rf"({DECIMAL})\s+({DECIMAL})\s+(\d+)\s*", line)
        if not match:
            continue
        t, p, c, u, loading, ionic, h = match.groups()
        if t:
            temperature = t
        # Eq. 9 is pressure divided by concentration. Check the full
        # rounding intervals of the three printed columns.
        pressure = float(p) * 100
        concentration = float(c)
        reconstructed = pressure / concentration
        assert (pressure - 5) / (concentration + .0005) - .5 <= int(h)
        assert int(h) <= (pressure + 5) / (concentration - .0005) + .5
        rows.append(dict(row_id=f"W-T3-{len(rows) + 1:02}", table=3, pdf_page=5, unloaded_mea_mass_pct=30,
                         temperature_K=temperature, p_co2_bar=p, c_co2_mol_L=c, c_uncertainty_mol_L=u,
                         naclo4_internal_reference_mol_kg_as_reported=.517,
                         loading_mol_mol=loading, ionic_strength_mol_kg=ionic, h_printed=h,
                         h_pressure_reconstructed_Pa_m3_mol=reconstructed))
    assert len(rows) == 29
    return rows


def luo(path):
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with ZipFile(path) as archive:
        document = ElementTree.fromstring(archive.read("word/document.xml"))
    fields = ("temperature_C", "loading_mol_mol", "kl_times_1e5_m_s", "kg_times_1e2_m_s",
              "h_co2_printed", "d_co2_times_1e9_m2_s", "lmp_co2_kPa", "lmp_star_co2_kPa",
              "flux_times_1e3_mol_m2_s", "overall_KG_times_1e3_mol_m2_s_kPa", "kobs_times_1e_minus4_s_inv")
    rows = []
    for index, table in enumerate(document.iter(w + "tbl"), 1):
        count = 0
        for xml_row, row in enumerate(table.findall(w + "tr"), 1):
            values = ["".join(part.text or "" for part in cell.iter(w + "t")).strip()
                      for cell in row.findall(w + "tc")]
            if xml_row < 3 or not any(values):
                continue
            record = dict(zip(fields, values, strict=True))
            p, j, k = map(float, (record["lmp_co2_kPa"], record["flux_times_1e3_mol_m2_s"],
                                  record["overall_KG_times_1e3_mol_m2_s_kPa"]))
            defect = j - k * p
            rounding = .005 * (1 + k + p + .005)
            count += 1
            rows.append(dict(row_id=f"L-T{index}-{count:03}", si_table=index, xml_row=xml_row,
                             apparatus="WWC" if index < 3 else "SDC", nominal_mea_mol_L=1 if index == 1 else 5,
                             wetted_area_m2=.0017 if index < 3 else None,
                             source_eq5_defect_mmol_m2_s=defect,
                             source_eq5_rounding_bound_mmol_m2_s=rounding,
                             source_eq5_consistent=abs(defect) <= rounding, **record))
        assert count == (55, 72, 100)[index - 1]
    return rows


def conway(path):
    rows = []
    coamine = None
    pending_df = None
    for page, text in enumerate(pages(path), 1):
        text = text.split("Table S2.", 1)[-1] if page == 2 else text
        if not 2 <= page <= 7:
            continue
        for raw in text.split("Table S3.", 1)[0].splitlines():
            if not raw.strip():
                continue
            indent = len(raw) - len(raw.lstrip())
            if pending_df is not None and indent >= 40 and (match := re.fullmatch(rf"\s*({DECIMAL})\s*", raw)):
                rows.append(dict(row_id=f"C-S2-{len(rows) + 1:03}", si_table="S2", si_pdf_page=page,
                                 temperature_C=40, mea_mol_L=mea, coamine=coamine, coamine_mol_L=second,
                                 loading_mol_co2_per_mol_total_amine=loading, driving_force_reported_Pa=pending_df,
                                 flux_mmol_m2_s=match[1], wetted_area_m2=pi * .0821 * .0127, kg=None, kl=None))
                pending_df = None
                continue
            pending_df = None
            line = raw
            if match := re.search(r"\[MEA\]\s+\[(AMP|DMEA|DEEA)\]", line):
                coamine = match[1]
                continue
            if match := re.match(rf"\s*({DECIMAL})(?:\s*M)?\s+({DECIMAL})(?:\s*M)?\s+({DECIMAL}.*)", line):
                mea, second, line = match.groups()
            if match := re.fullmatch(rf"\s*({DECIMAL})(?:\s+(\d+)\s+({DECIMAL}))?\s*", line):
                loading = match[1]
                line = f"{match[2]} {match[3]}" if match[2] else ""
            if match := re.fullmatch(rf"\s*(\d+)\s+({DECIMAL})\s*", line):
                rows.append(dict(row_id=f"C-S2-{len(rows) + 1:03}", si_table="S2", si_pdf_page=page,
                                 temperature_C=40, mea_mol_L=mea, coamine=coamine, coamine_mol_L=second,
                                 loading_mol_co2_per_mol_total_amine=loading, driving_force_reported_Pa=match[1],
                                 flux_mmol_m2_s=match[2], wetted_area_m2=pi * .0821 * .0127, kg=None, kl=None))
            elif match := re.fullmatch(r"\s*(\d+)\s*", line):
                pending_df = match[1]
    assert len(rows) == 194 and {row["coamine"] for row in rows} == {"AMP", "DMEA", "DEEA"}
    assert all(float(row["coamine_mol_L"]) > 0 for row in rows)
    assert any(row["mea_mol_L"] == "2.0" and row["coamine"] == "DMEA" and row["coamine_mol_L"] == "4.0" for row in rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zotero-storage", type=Path, default=Path.home() / "Zotero/storage")
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--output", type=Path, default=RUN / "inputs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    receipts = {}
    paths = {}
    for name, (parent, key, checksum, doi, locator) in SOURCES.items():
        path = next((args.zotero_storage / key).glob("*.pdf")) if key else args.downloads / DOWNLOADS[name]
        if digest(path) != checksum:
            raise ValueError(f"Source content changed: {path}")
        paths[name] = path
        receipts[name] = dict(zotero_item_key=parent, zotero_attachment_key=key, doi=doi,
                              filename=path.name, sha256=checksum, locator=locator)
    for name, rows in {
        "hartono": hartono(paths["hartono"], paths["hartono_si"]),
        "wong": wong(paths["wong"]),
        "luo": luo(paths["luo_si"]),
        "conway_s2_blends": conway(paths["conway_si"]),
    }.items():
        csv_out(args.output / f"{name}.csv", rows)
        print(f"{name}: {len(rows)} source rows")
    receipts["luo_wwc_characterization"] = dict(
        doi="10.1016/j.ces.2012.07.001",
        locator="Printed p. 35, §3.1, WWC total contact area 0.0017 m²",
        url="https://www.academia.edu/118463881/Comparative_kinetics_of_carbon_dioxide_absorption_in_unloaded_aqueous_monoethanolamine_solutions_using_wetted_wall_and_string_of_discs_columns",
    )
    (args.output / "sources.json").write_text(json.dumps(receipts, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
