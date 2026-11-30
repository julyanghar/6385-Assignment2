#!/bin/sh
# Render report.md to report.pdf.  Run from the gpu_tpu/ directory:  sh _build/build.sh
# report_build.md is report.md plus the title block (author, date, attached files).
# Image paths inside the report are relative to gpu_tpu/, which is why we run from there.
#
# The two 9-column tables are deliberately NOT rotated into landscape: a
# landscape environment forces a page break, which separated each table from its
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
