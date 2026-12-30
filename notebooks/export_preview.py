"""Validate and export the already executed notebook. Preserve Spark diagnostics."""
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter

root = Path(__file__).resolve().parents[1]
results = root / "results"
book = nbformat.read(root / "notebooks/covertype_case_study.ipynb", as_version=4)
nbformat.validate(book)
code = [c for c in book.cells if c.cell_type == "code"]
if [c.execution_count for c in code] != list(range(1, len(code) + 1)):
    raise ValueError("Execute the complete notebook in a fresh kernel before exporting")
diagnostics = []
for cell in code:
    if not cell.outputs or any(o.output_type == "error" for o in cell.outputs):
        raise RuntimeError(f"Missing output or execution error in cell {cell.execution_count}")
    for output in cell.outputs:
        if output.get("name") == "stderr":
            diagnostics.append(output.text)
    cell.outputs = [o for o in cell.outputs if o.get("name") != "stderr"]
(results / "case_study/spark.log").write_text("".join(diagnostics))
book.metadata.title = "Forest Covertype | Held-out attribution audit"
html, _ = HTMLExporter(template_name="classic", exclude_input=True).from_notebook_node(book)
style = """
<style>
body, #notebook {background:#eff4f6!important; color:#162f44}
#notebook-container {max-width:1120px; background:white; padding:3% 4%}
#notebook-container p {line-height:1.6; font-size:16px}
#notebook-container h1 {color:#143049; font-size:32px}
#notebook-container h2 {color:#006e64; padding-top:15px; border-top:1px solid #cedde3}
#notebook-container .output_subarea {max-width:100%; overflow-x:auto}
#notebook-container .output_png {text-align:center}
#notebook-container img {max-width:100%; height:auto}
#notebook-container table {font-size:13px; font-variant-numeric:tabular-nums}
#notebook-container th {background:#183e56; color:white; padding:8px}
#notebook-container pre {white-space:pre-wrap}
</style>"""
preview = results / "covertype_case_study.html"
preview.write_text(html.replace("</head>", style + "</head>"))
images = sum("image/png" in o.get("data", {}) for c in code for o in c.outputs)
print(f"{len(code)} executed cells, {images} embedded PNGs, {preview}")
