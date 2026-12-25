#!/bin/sh
# Build an arXiv source package: main.tex, the compiled bibliography (arXiv does not run BibTeX),
# the figure PDFs the manuscript includes, and the Supplemental Material as an ancillary PDF (anc/). Usage: sh scripts/make_arxiv.sh  -> fourfold-lbm-arxiv.tar.gz
set -e
cd "$(dirname "$0")/../manuscript"
pdflatex -interaction=nonstopmode main.tex >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
pdflatex -interaction=nonstopmode supplement.tex >/dev/null || true
pdflatex -interaction=nonstopmode supplement.tex >/dev/null || true
pdflatex -interaction=nonstopmode supplement.tex >/dev/null || true
tmp=$(mktemp -d)
mkdir -p "$tmp/figs"
cp main.tex main.bbl "$tmp/"
for f in $(grep -o 'includegraphics\[[^]]*\]{[^}]*}' main.tex | sed 's/.*{\(.*\)}/\1/'); do cp "$f.pdf" "$tmp/figs/"; done
# check that the package compiles on its own
(cd "$tmp" && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null)
rm -f "$tmp"/main.pdf "$tmp"/main.aux "$tmp"/main.log "$tmp"/main.out "$tmp"/mainNotes.bib
mkdir "$tmp/anc" && cp supplement.pdf "$tmp/anc/"
tar -czf ../fourfold-lbm-arxiv.tar.gz -C "$tmp" .
rm -rf "$tmp"
echo "wrote fourfold-lbm-arxiv.tar.gz"
