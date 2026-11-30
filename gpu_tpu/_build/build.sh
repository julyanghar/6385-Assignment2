#!/bin/sh
# Render report.md to report.pdf.  Run from the gpu_tpu/ directory:  sh _build/build.sh
# report_build.md is report.md plus the title block (author, date, attached files).
# Image paths inside the report are relative to gpu_tpu/, which is why we run from there.
#
# landscape.lua is deliberately NOT used: wrapping the two 9-column tables in a
# landscape environment forced a page break that separated each table from its
# caption and left two near-blank pages.  At \footnotesize (header.tex) both
# tables fit the portrait text block.
set -e
pandoc _build/report_build.md -o report.pdf \
  --pdf-engine=xelatex \
  --lua-filter=_build/keeptable.lua \
  -H _build/header.tex \
  -V geometry:margin=2.2cm \
  -V fontsize=10pt
echo "wrote report.pdf"
