CC ?= gcc
CFLAGS ?= -O3 -fopenmp

solver/sc2d: solver/sc2d.c
	$(CC) $(CFLAGS) -o $@ $< -lm

solver/sc3d: solver/sc3d.c
	$(CC) $(CFLAGS) -march=native -o $@ $< -lm

manuscript: manuscript/main.pdf
manuscript/main.pdf: manuscript/main.tex manuscript/refs.bib
	cd manuscript && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

test: solver/sc2d
	python3 -m pytest -q tests

.PHONY: manuscript test
