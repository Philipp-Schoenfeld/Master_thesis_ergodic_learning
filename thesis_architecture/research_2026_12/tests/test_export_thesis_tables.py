"""Unit and integration tests for export_thesis_tables.py (pure CPU, stdlib only)."""

from __future__ import annotations

import pathlib
import re
import shutil
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
RESEARCH_MOD_DIR = REPO_ROOT / "thesis_architecture"
if str(RESEARCH_MOD_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_MOD_DIR))

from research_2026_12 import export_thesis_tables as ett  # noqa: E402


RESEARCH_DIR = REPO_ROOT / "Kontext/2026-12-19_autonome_forschung"


def test_tex_escape_and_formatting():
    escaped = ett.tex_escape("dit630_c1 & 50% ≤ 1×10^2")
    assert r"\_" in escaped
    assert r"\&" in escaped
    assert r"\%" in escaped
    assert r"$\le$" in escaped
    assert r"$\times$" in escaped
    assert ett.fmt_num(-0.0001, digits=2, signed=True) == "$0.00$"
    assert ett.fmt_p(8.34e-7).startswith("$8.3\\times 10^{-7}$")
    assert ett.fmt_p(0.0438) == "0.044"


def test_export_all_tables_and_number_traceability(tmp_path: pathlib.Path):
    out_dir = tmp_path / "latex_tables"
    checklist = tmp_path / "checklist.md"
    manifest = ett.export_all(
        research_dir=RESEARCH_DIR,
        out_dir=out_dir,
        checklist_path=checklist,
        compile_check=False,
    )
    assert manifest["n_tables"] == 11
    assert len(manifest["sources"]) >= 18
    assert checklist.exists()
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "preview_all_tables.tex").exists()

    # Check every table has clean booktabs structure and no raw unescaped _ in plain text
    for fname in manifest["tables"]:
        text = (out_dir / fname).read_text(encoding="utf-8")
        assert r"\begin{table}" in text
        assert r"\toprule" in text
        assert r"\bottomrule" in text
        assert r"\label{tab:" in text

    # Cross-check canonical reviewed numbers against generated LaTeX
    t_rq1 = (out_dir / "tab_rq1_val_recovery.tex").read_text(encoding="utf-8")
    assert "30.5" in t_rq1  # igreedy AK RMDT90
    assert "32.4" in t_rq1  # gpmi1 RBF RMDT90
    assert "31.1" in t_rq1  # tsp_ucb AK RMDT90

    t_rq2 = (out_dir / "tab_rq2_raw_and_anytime.tex").read_text(encoding="utf-8")
    assert "0.08 / 0.07" in t_rq2  # dit630 vs ray VAL / CONF25
    assert "2.34" in t_rq2  # old500 vs tsp_fill CONF25

    t_ood = (out_dir / "tab_rq2_ood_and_tours16.tex").read_text(encoding="utf-8")
    assert "0.80" in t_ood  # dit630 vs tours16 stress126 K=25
    assert "0.83" in t_ood  # dit630 vs tours16 stress126 K=100
    assert "96\\%" in t_ood  # tours16 obstacles feasibility

    t_b = (out_dir / "tab_part_b_confirmation.tex").read_text(encoding="utf-8")
    rows_b = [ln for ln in t_b.splitlines() if ln.endswith(r"\\") and "ratio" not in ln]
    assert len(rows_b) == 10
    assert sum("& A better" in ln for ln in rows_b) == 2
    assert sum("& Open" in ln for ln in rows_b) == 8
    assert r"\textbf{0.76} [0.71, 0.87] & 16/20 & 0.022 & A better" in t_b
    assert r"\textbf{0.63} [0.59, 0.75] & 19/20" in t_b
    assert r"0.82 [0.66, 1.10] & 35/60 & 1.000 & Open" in t_b
    assert r"independently reviewed (review \#185)" in t_b

    t_lit = (out_dir / "tab_literature_core_matrix.tex").read_text(encoding="utf-8")
    cited = set(re.findall(r"\\cite\{([^}]+)\}", t_lit))
    assert len(cited) == 25
    master_keys = ett.extract_bib_keys(RESEARCH_DIR / "13_thesis_master.bib")
    assert cited.issubset(master_keys)
    assert "21/25" in t_lit


def test_prefreeze_audit_synthetic_broken_and_stale(tmp_path: pathlib.Path):
    (tmp_path / "99_abschlussbericht.md").write_text(
        "Link [missing](does_not_exist.md). Seit dem 01.01. rechnet S7. G: ist mit 0,25 GiB praktisch voll.\n",
        encoding="utf-8",
    )
    (tmp_path / "13_thesis_master.bib").write_text(
        "@article{foo2026,\n  title={Test}\n}\n", encoding="utf-8"
    )
    mat_dir = tmp_path / "literature_second_pass"
    mat_dir.mkdir()
    (mat_dir / "core_papers_matrix.csv").write_text(
        "bib_key,year,venue,cluster,read_depth,claim,baselines,metrics,tests,prior_benefit_evidence,adopt_or_limit,url\n"
        "foo2026,2026,arXiv,c,full_text,x,y,z,t,p,a,u\n"
        "bar2026,2026,arXiv,c,full_text,x,y,z,t,p,a,u\n",
        encoding="utf-8",
    )
    au = ett.audit_prefreeze_consistency(tmp_path)
    assert len(au["broken_links"]) == 1
    assert au["broken_links"][0]["target"] == "does_not_exist.md"
    stale_ids = {s["id"] for s in au["stale_findings"]}
    assert "99_s7_running" in stale_ids
    assert "99_drive_g_full" in stale_ids
    assert au["missing_core_bib_keys"] == ["bar2026"]


def test_find_row_rejects_missing_and_ambiguous_rows():
    rows = [{"a": "x", "v": "1"}, {"a": "x", "v": "2"}, {"a": "y", "v": "3"}]
    assert ett._find_row(rows, lambda r: r["a"] == "y", "y")["v"] == "3"
    with pytest.raises(KeyError):
        ett._find_row(rows, lambda r: r["a"] == "z", "z")
    with pytest.raises(ValueError, match="Ambiguous"):
        ett._find_row(rows, lambda r: r["a"] == "x", "x")


def test_part_b_table_rejects_incomplete_family(tmp_path: pathlib.Path):
    dst = tmp_path / "prior_advantages/part_b_conf"
    shutil.copytree(RESEARCH_DIR / "prior_advantages/part_b_conf", dst)
    primary = dst / "t1_f_b1_primary.csv"
    lines = primary.read_text(encoding="utf-8-sig").splitlines()
    primary.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="complete F-B1 family"):
        ett.build_tab_part_b_confirmation(tmp_path, set())


def test_prefreeze_audit_status_follows_counts():
    audit = {
        "n_reports_scanned": 3,
        "total_relative_links": 9,
        "broken_links": [],
        "stale_findings": [],
        "master_bib_entries": 5,
        "missing_core_bib_keys": [],
        "w8_cluster_tsv_rows": 15,
    }
    good = ett.build_tab_prefreeze_audit(audit)
    assert "& Clean" in good and "All core keys present" in good
    assert r"Matches \texttt{--array=0-14\%3}" in good
    bad = ett.build_tab_prefreeze_audit(
        {**audit, "broken_links": [{}], "missing_core_bib_keys": ["k"], "w8_cluster_tsv_rows": 9}
    )
    assert "& Clean" not in bad and "Matches" not in bad
    assert "Fix broken links" in bad and "1 missing core keys" in bad and "Expected 15 rows" in bad


@pytest.mark.skipif(
    shutil.which("pdflatex") is None or shutil.which("bibtex") is None,
    reason="pdflatex and bibtex required for LaTeX compilation check",
)
def test_pdflatex_compile_all_tables(tmp_path: pathlib.Path):
    out_dir = tmp_path / "latex_tables"
    manifest = ett.export_all(
        research_dir=RESEARCH_DIR,
        out_dir=out_dir,
        checklist_path=tmp_path / "checklist.md",
        compile_check=True,
    )
    cc = manifest["compile_check"]
    assert cc["ran"] is True
    assert cc["ok"] is True, f"Compile check failed: {cc}"
    assert cc["undefined_citations"] == []
    assert cc["undefined_references"] == []
    assert cc["bibtex_warnings"] == []
    assert cc["pdf_bytes"] > 10_000


@pytest.mark.skipif(
    shutil.which("pdflatex") is None or shutil.which("bibtex") is None,
    reason="pdflatex and bibtex required for full bibliography compilation check",
)
def test_pdflatex_compile_entire_master_bib(tmp_path: pathlib.Path):
    import subprocess

    shutil.copy2(RESEARCH_DIR / "13_thesis_master.bib", tmp_path / "13_thesis_master.bib")
    (tmp_path / "allbib.tex").write_text(
        r"\documentclass{article}" + "\n"
        r"\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}" + "\n"
        r"\usepackage{amsmath,amssymb}" + "\n"
        r"\providecommand{\url}[1]{\texttt{#1}}" + "\n"
        r"\begin{document}\nocite{*}\bibliographystyle{plain}\bibliography{13_thesis_master}\end{document}" + "\n",
        encoding="utf-8",
    )
    for cmd in [
        ["pdflatex", "--disable-installer", "-interaction=nonstopmode", "-halt-on-error", "allbib.tex"],
        ["bibtex", "allbib"],
        ["pdflatex", "--disable-installer", "-interaction=nonstopmode", "-halt-on-error", "allbib.tex"],
    ]:
        proc = subprocess.run(
            cmd,
            cwd=str(tmp_path),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=45,
            check=False,
        )
        assert proc.returncode == 0, f"{cmd[0]} failed: {proc.stdout[-800:]}"
    blg = (tmp_path / "allbib.blg").read_text(encoding="utf-8", errors="replace")
    bib_warnings = [ln for ln in blg.splitlines() if "Warning--" in ln]
    assert bib_warnings == [], f"Unexpected BibTeX warnings: {bib_warnings}"
    assert (tmp_path / "allbib.pdf").stat().st_size > 20_000
