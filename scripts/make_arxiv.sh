#!/bin/sh
# Build an arXiv source package: main.tex, the compiled bibliography (arXiv does not run BibTeX),
# and the figure PDFs the manuscript includes. Usage: sh scripts/make_arxiv.sh  -> fourfold-lbm-arxiv.tar.gz
set -e
cd "$(dirname "$0")/../manuscript"
pdflatex -interaction=nonstopmode main.tex >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
tmp=$(mktemp -d)
mkdir -p "$tmp/figs"
cp main.tex main.bbl "$tmp/"
for f in $(grep -o 'includegraphics\[[^]]*\]{[^}]*}' main.tex | sed 's/.*{\(.*\)}/\1/'); do cp "$f.pdf" "$tmp/figs/"; done
# check that the package compiles on its own
(cd "$tmp" && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null)
rm -f "$tmp"/main.pdf "$tmp"/main.aux "$tmp"/main.log "$tmp"/main.out "$tmp"/mainNotes.bib
tar -czf ../fourfold-lbm-arxiv.tar.gz -C "$tmp" .
rm -rf "$tmp"
echo "wrote fourfold-lbm-arxiv.tar.gz"
