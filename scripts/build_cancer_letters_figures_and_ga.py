#!/usr/bin/env python3
"""
Export Elsevier Cancer Letters Standalone High-Resolution Figures (300 DPI TIFF + Vector PDF)
and Programmatic Vector Graphical Abstract (`build_cancer_letters_figures_and_ga.py`).
  - Strips baked-in 'Figure N | ...' suptitles from Figs. 1-5 (Elsevier puts titles in Figure Legends).
  - Exports individual 300 DPI LZW-compressed .tif and vector .pdf files into cancer_letters_submission/figures/.
  - Draws a clean programmatic Matplotlib vector Graphical Abstract (zero generative AI imagery).
"""

import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

BASE_DIR = "."
SUB_DIR = os.path.join(BASE_DIR, "cancer_letters_submission")
FIG_DIR = os.path.join(SUB_DIR, "04_Figures_HighRes")
ART_DIR = "./figures_output"
os.makedirs(FIG_DIR, exist_ok=True)

sys.path.insert(0, BASE_DIR)
import generate_ng_manuscript1_figures_1_to_5 as fgen


def export_clean_elsevier_figures():
    """
    Monkey-patch plt.savefig and Figure.suptitle briefly so each build_figN()
    emits a clean Elsevier submission graphic (no baked-in 'Figure N | ...' caption line)
    as both 300 DPI LZW TIFF and vector PDF!
    """
    orig_savefig = plt.savefig
    orig_suptitle = plt.Figure.suptitle

    # Map artifact PNG basenames to clean Elsevier filenames
    name_map = {
        "fig1_ng_isochromosome_polarity_metastasis.png": "Figure_1",
        "fig2_ng_9p_loss_high_tmb_ici_mtap.png": "Figure_2",
        "fig3_ng_tp53_allelic_dichotomy_wgd_mediation.png": "Figure_3",
        "fig4_ng_depmap_codependency_and_actionability.png": "Figure_4",
        "fig5_ng_cellgemma_virtual_trials_calibration.png": "Figure_5",
    }

    def silent_suptitle(self, *args, **kwargs):
        # Omit top 'Figure N | ...' banner for clean Elsevier standalone figure files
        return None

    def dual_savefig(fname, *args, **kwargs):
        base = os.path.basename(str(fname))
        stem = name_map.get(base)
        if stem:
            pdf_path = os.path.join(FIG_DIR, f"{stem}.pdf")
            tif_path = os.path.join(FIG_DIR, f"{stem}.tif")
            tmp_png = os.path.join(FIG_DIR, f"_{stem}_tmp.png")
            # Save vector PDF directly
            orig_savefig(pdf_path, format="pdf", facecolor="white", bbox_inches="tight", pad_inches=0.18)
            # Save 300 DPI raster and convert cleanly to LZW-compressed 300 DPI TIFF
            orig_savefig(tmp_png, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.18)
            with Image.open(tmp_png) as im:
                im_rgb = im.convert("RGB")
                im_rgb.save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(300, 300))
            os.remove(tmp_png)
            print(f"  Exported {stem}.tif (300 DPI LZW) + {stem}.pdf (vector)", flush=True)
        else:
            orig_savefig(fname, *args, **kwargs)

    plt.Figure.suptitle = silent_suptitle
    plt.savefig = dual_savefig
    try:
        fgen.build_fig1()
        fgen.build_fig2()
        fgen.build_fig3()
        fgen.build_fig4()
        fgen.build_fig5()
    finally:
        plt.Figure.suptitle = orig_suptitle
        plt.savefig = orig_savefig


def build_graphical_abstract():
    """
    Programmatic vector Graphical Abstract (100% matplotlib — zero generative AI imagery).
    Aspect ratio: 13.6 x 5.8 in (300 DPI -> 4080 x 1740 px; crisp landscape Elsevier standard).
    """
    fig, ax = plt.subplots(figsize=(13.6, 5.8), facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    # Top sleek banner
    ax.text(
        50, 40.3,
        "Panel-NGS Chromosomal & TP53 Stratification Guides Precision Immunotherapy, PRMT5, and Mitotic-Motor Trials",
        ha="center", va="center", fontsize=12.4, fontweight="bold", color="#0f172a"
    )
    ax.text(
        50, 38.2,
        "43,718 Human Tumors & Models (TCGA · MSK-MET · MSK-ICI · METABRIC · CPTAC · Broad DepMap 24Q4)  |  Stratifies 52.4% of Advanced Solid Tumors",
        ha="center", va="center", fontsize=8.8, color="#475569"
    )

    def draw_box(x, y, w, h, fc, ec, lw=1.6, radius=1.1):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.35,rounding_size={radius}",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(box)

    def draw_arrow(x1, y1, x2, y2, color="#334155"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=7,head_width=4.2",
            color=color, linewidth=2.0, connectionstyle="arc3,rad=0.0", zorder=3
        )
        ax.add_patch(arr)

    # Column 1: Routine Clinical Panel NGS Input Box (Left)
    draw_box(1.8, 7.5, 20.8, 27.5, fc="#f8fafc", ec="#1e293b", lw=1.8)
    draw_box(2.8, 30.8, 18.8, 3.2, fc="#0f172a", ec="#0f172a", lw=1.0, radius=0.6)
    ax.text(12.2, 32.4, "ROUTINE PANEL NGS", ha="center", va="center", fontsize=9.2, fontweight="bold", color="white", zorder=4)
    ax.text(12.2, 28.6, "MSK-IMPACT · FoundationOne\nTempus xT · WES / FACETS", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#334155")

    # 3 measured metrics pills inside Column 1
    pills = [
        (21.6, "1. Arm-Level CNA Polarity", "8p−/8q+  ·  5p+/5q−  ·  Chr 9p", "#fef2f2", "#dc2626"),
        (15.4, "2. Global Ploidy & FGA", "WGD+ vs. Diploid  ·  FGA ≥ 0.20", "#f0fdfa", "#0f766e"),
        (9.2,  "3. TP53 Allelic Class & TMB", "Truncating vs. Missense  ·  TMB ≥ 10", "#eff6ff", "#1d4ed8"),
    ]
    for py, ptitle, psub, pfc, pec in pills:
        draw_box(3.0, py, 18.4, 4.4, fc=pfc, ec=pec, lw=1.1, radius=0.7)
        ax.text(12.2, py + 2.9, ptitle, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0f172a", zorder=4)
        ax.text(12.2, py + 1.2, psub, ha="center", va="center", fontsize=7.2, color="#334155", zorder=4)

    # Column 2 (Genomic State & Causal Evidence) + Column 3 (Therapeutic Trial Action)
    arms = [
        {
            "y": 26.8, "h": 8.2,
            "c_fc": "#fef2f2", "c_ec": "#b91c1c", "badge": "ARM 1 · 9p / MTAP LOSS (40.9% MSK-MET)",
            "c_body": "• High-TMB ≥10 ICI mortality 2× (HR = 2.02, P = 0.0018;\n   24-mo OS 50.8% vs. 72.7%)\n• Causal DepMap MTAP→PRMT5 (FE P = 1.3×10⁻¹⁴)\n• Intensifies (IRDS−STING1)×RT resistance (P = 0.021)",
            "r_fc": "#fff1f2", "r_ec": "#991b1b", "r_title": "MTA-Coop PRMT5i + ICI",
            "r_body": "BMS-986504 (MRTX1719) / AMG 193\nAvoid PD-1 monotherapy in 9p-del TMB-H\nPreclinical hypothesis: + GPX4i\n(CellGemma: −56× MT-CO3, +FTL/GPX4)",
        },
        {
            "y": 16.4, "h": 8.2,
            "c_fc": "#f0fdfa", "c_ec": "#0f766e", "badge": "ARM 2 · 8p−/8q+ (18.9%) & WGD+ / HIGH-FGA",
            "c_body": "• 99.6% polarity (3,298:15); active metastasis\n   selection (CMH OR = 1.47; FGA-adj OR = 1.19)\n• Rewires SQLE (d=+0.78), TPX2, PLK1, TUBB3, IRDS\n• WGD strictly mediates KIF18A (direct TP53 P = 0.995)",
            "r_fc": "#ecfdf5", "r_ec": "#065f46", "r_title": "Selective KIF18A Inhibitor",
            "r_body": "Sovilnesib (AMG 650) / ATX-295\nEnroll by WGD+ / high-FGA (91.2% killed)\nOrthogonal to EP300/EZH2 & PRMT5\nPreclinical hypothesis: + PFKFB3i / SQLEi",
        },
        {
            "y": 6.0, "h": 8.2,
            "c_fc": "#eff6ff", "c_ec": "#1d4ed8", "badge": "ARM 3 · TP53-MUTANT DIPLOID & TRUNCATING",
            "c_body": "• 5-platform NMD dichotomy (CPTAC Δ = 1.35 SD)\n• Truncating worsens OS vs. missense (11,843 mut;\n   HR = 1.10, P = 5.6×10⁻⁴) & enriches 8p−/8q+, 9p\n• Direct TP53 lethality: PLK1 (1.4×10⁻⁸), KIFC1 (2.0×10⁻⁴)",
            "r_fc": "#eef2ff", "r_ec": "#1e40af", "r_title": "Direct PLK1i / KIFC1i Trials",
            "r_body": "Volasertib / KIFC1i (WGD-independent)\nReport TP53 truncating vs. missense\nseparately in clinical trials\nExclude falsified ATG5 / CREBBP / RPS6",
        },
    ]

    for a in arms:
        y0, h = a["y"], a["h"]
        ym = y0 + h / 2.0
        # Arrow Col 1 -> Col 2
        draw_arrow(23.1, ym, 27.0, ym, color=a["c_ec"])
        # Col 2 box
        draw_box(27.5, y0, 38.0, h, fc=a["c_fc"], ec=a["c_ec"], lw=1.6, radius=0.9)
        draw_box(28.3, y0 + h - 2.35, 36.4, 1.95, fc=a["c_ec"], ec=a["c_ec"], lw=0.6, radius=0.5)
        ax.text(46.5, y0 + h - 1.38, a["badge"], ha="center", va="center", fontsize=7.8, fontweight="bold", color="white", zorder=4)
        ax.text(28.6, y0 + 2.85, a["c_body"], ha="left", va="center", fontsize=7.35, color="#0f172a", linespacing=1.32, zorder=4)

        # Arrow Col 2 -> Col 3
        draw_arrow(66.0, ym, 70.0, ym, color=a["r_ec"])
        # Col 3 box
        draw_box(70.5, y0, 27.6, h, fc=a["r_fc"], ec=a["r_ec"], lw=1.6, radius=0.9)
        ax.text(84.3, y0 + h - 1.35, a["r_title"], ha="center", va="center", fontsize=8.8, fontweight="bold", color=a["r_ec"], zorder=4)
        ax.plot([72.0, 96.6], [y0 + h - 2.45, y0 + h - 2.45], color=a["r_ec"], lw=0.8, alpha=0.5, zorder=3)
        ax.text(84.3, y0 + 2.8, a["r_body"], ha="center", va="center", fontsize=7.35, color="#1e293b", linespacing=1.35, zorder=4)

    # Bottom clean coverage bar & provenance note
    draw_box(1.8, 1.1, 96.3, 3.2, fc="#f1f5f9", ec="#94a3b8", lw=1.0, radius=0.6)
    ax.text(
        50.0, 2.7,
        "Self-Contained Panel-NGS Actionability:  39.0% TCGA Primary Solid (n = 6,195)  |  52.4% MSK-MET Clinical Solid (n = 14,157)  |  Cox PH Verified (P ≥ 0.287)",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#0f172a", zorder=4
    )

    ga_pdf = os.path.join(FIG_DIR, "Graphical_Abstract.pdf")
    ga_tif = os.path.join(FIG_DIR, "Graphical_Abstract.tif")
    ga_png_art = os.path.join(ART_DIR, "cancer_letters_graphical_abstract.png")
    plt.savefig(ga_pdf, format="pdf", facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.savefig(ga_png_art, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    with Image.open(ga_png_art) as im:
        im_rgb = im.convert("RGB")
        im_rgb.save(ga_tif, format="TIFF", compression="tiff_lzw", dpi=(300, 300))
        print(f"  Exported Graphical_Abstract.tif ({im_rgb.size[0]}x{im_rgb.size[1]} px, 300 DPI LZW) + PDF + PNG", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    print("[1/2] Exporting clean Elsevier 300 DPI TIFF + vector PDF main figures (Figures 1-5)...", flush=True)
    export_clean_elsevier_figures()
    print("[2/2] Building programmatic vector Graphical Abstract...", flush=True)
    build_graphical_abstract()
    print("DONE!")
