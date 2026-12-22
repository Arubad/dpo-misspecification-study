#!/bin/bash
# Compile paper/arxiv/src the way arXiv does (pdflatex + bibtex, TeX Live in Docker), keep main.bbl, report problems.
set -e
cd "$(dirname "$0")/../paper/arxiv/src"
IMG=texlive/texlive:latest-small
docker run --rm -v "$PWD":/w -w /w $IMG bash -c '
  tlmgr update --self >/dev/null 2>&1; tlmgr install geometry booktabs xltabular ltablex microtype natbib xcolor hyperref amsmath amsfonts tools cm-super lm >/dev/null 2>&1 || true
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null; bibtex main >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null; pdflatex -interaction=nonstopmode -halt-on-error main.tex > build.log
  grep -E "^!|undefined|Overfull|Missing character" main.log | sort | uniq -c | head -20 || true
  grep -c "^!" main.log || true'
ls -la main.pdf main.bbl
