#!/usr/bin/env bash
# Render the manuscript to PDF.
#
# pandoc is installed but no LaTeX engine is, and installing one costs several
# gigabytes on a disk that is already full. Chrome prints HTML to PDF headlessly
# and is already present, so the route is Markdown -> styled HTML -> PDF.
#
# The stylesheet approximates a two-column journal proof only loosely: this is a
# readable manuscript PDF for circulation and review, not a typeset article.
# Journal of Cheminformatics typesets from the submitted source, so a
# submission-ready PDF is not something we need to produce here.
set -eu
cd "$(dirname "$0")/.."

IN="${1:-PAPER.md}"
OUT="${2:-PAPER.pdf}"
HTML="${HTML:-/tmp/paper_render.html}"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"

command -v pandoc >/dev/null || { echo "pandoc not found"; exit 1; }
[ -x "$CHROME" ] || { echo "Chrome not found at $CHROME"; exit 1; }

cat > /tmp/paper_style.css <<'CSS'
@page { size: A4; margin: 20mm 18mm; }
body {
  font-family: "Charter", "Georgia", "Times New Roman", serif;
  font-size: 10.5pt; line-height: 1.48; color: #111; max-width: none;
  hyphens: auto;
}
h1 { font-size: 17pt; line-height: 1.25; margin: 0 0 14pt; font-weight: 700; }
h2 { font-size: 12.5pt; margin: 20pt 0 7pt; font-weight: 700;
     border-bottom: 0.5pt solid #ccc; padding-bottom: 3pt; }
h3 { font-size: 11pt; margin: 14pt 0 5pt; font-weight: 700; font-style: italic; }
h4 { font-size: 10pt; margin: 12pt 0 4pt; font-weight: 700; }
p { margin: 0 0 7pt; text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 9pt 0 12pt;
        font-size: 9pt; page-break-inside: avoid; }
th, td { border: 0.5pt solid #bbb; padding: 3.5pt 6pt; text-align: left; }
th { background: #f2f2f2; font-weight: 700; }
/* Figures must not straddle a page break: a caption orphaned from its figure
   is the most common defect in a converted manuscript. */
img { max-width: 100%; height: auto; display: block; margin: 6pt auto; }
h4 + p + p, figure { page-break-inside: avoid; }
code { font-family: "SF Mono", Menlo, monospace; font-size: 8.5pt;
       background: #f4f4f4; padding: 0 2pt; }
blockquote { border-left: 2pt solid #d33; padding-left: 9pt; color: #700;
             font-size: 9.5pt; margin: 10pt 0; }
hr { border: 0; border-top: 0.5pt solid #ccc; margin: 12pt 0; }
em { font-style: italic; }
CSS

pandoc "$IN" \
  --from=markdown+pipe_tables+yaml_metadata_block \
  --to=html5 --standalone --embed-resources \
  --css=/tmp/paper_style.css \
  --metadata title="" \
  -o "$HTML"

"$CHROME" --headless --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$(pwd)/$OUT" "file://$HTML" 2>/dev/null

echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
