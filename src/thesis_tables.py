"""Chapter 4 tables as an editable Word file."""

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

from src.thesis_evaluation import ALGORITHMS, METRICS


def _p_text(value):
    return "< .001" if value < 0.001 else f"{value:.3f}".lstrip("0")


def _cell(summary, name, metric):
    key, _, scale, places, _ = metric
    value = summary[name][key]
    return f"{value['mean'] * scale:.{places}f} ± {value['sd'] * scale:.{places}f}"


def _table(document, title, header, rows, note=None):
    heading = document.add_paragraph()
    heading.paragraph_format.keep_with_next = True
    heading.add_run(title).bold = True
    table = document.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    for row_index, values in enumerate([header] + rows):
        cells = table.rows[0].cells if row_index == 0 else table.add_row().cells
        for column, value in enumerate(values):
            paragraph = cells[column].paragraphs[0]
            run = paragraph.add_run(str(value))
            run.font.size = Pt(10)
            run.bold = row_index == 0
            if column:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if row_index < len(rows):
                paragraph.paragraph_format.keep_with_next = True
    paragraph = document.add_paragraph()
    if note:
        run = paragraph.add_run(f"Note. {note}")
        run.font.size = Pt(9)


def save_tables(path, result):
    document = Document()
    style = document.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)

    count = f"{result['image_count']:,}"
    scenes = f"{result['scene_count']:,}"
    if not result["complete"]:
        warning = document.add_paragraph()
        warning.add_run("TEST RUN ONLY. DO NOT USE IN THE THESIS.").bold = True

    _table(
        document,
        f"Table A. Overall results on {count} low-light images",
        ["Metric (mean ± SD)", *ALGORITHMS],
        [[metric[1]] + [_cell(result["overall"], name, metric) for name in ALGORITHMS]
         for metric in METRICS],
        f"{count} test images were made from {scenes} unique BSDS500 images at "
        f"{len(result['by_level'])} brightness levels. Scores compare each output "
        "with human-drawn edges. Processing time depends on the computer used.",
    )

    for metric in METRICS:
        letter = "BCDEFG"[METRICS.index(metric)]
        _table(
            document,
            f"Table {letter}. {metric[1]} by brightness level",
            ["Brightness", *ALGORITHMS],
            [[f"{item['light_level']:.0%}"]
             + [_cell(item["summary"], name, metric) for name in ALGORITHMS]
             for item in result["by_level"]],
        )

    rows = []
    for metric in METRICS:
        test = result["tests"][metric[0]]
        rows.append([
            metric[1],
            f"{test['friedman_chi_square']:.2f}",
            _p_text(test["friedman_p"]),
            f"{test['kendalls_w']:.3f}",
            *[_p_text(pair["p_holm"]) for pair in test["pairs"]],
        ])
    _table(
        document,
        "Table H. Statistical comparison of the three algorithms",
        ["Metric", "Friedman χ²(2)", "p", "Kendall's W",
         "Canny vs Sobel p", "Canny vs Prewitt p", "Sobel vs Prewitt p"],
        rows,
        f"N = {scenes} scenes; each scene's brightness levels were averaged first. "
        "Pairwise p-values are from Wilcoxon signed-rank tests with Holm correction.",
    )
    document.save(str(path))
