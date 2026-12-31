CC ?= gcc
CFLAGS ?= -O3 -fopenmp

solver/sc2d: solver/sc2d.c
	$(CC) $(CFLAGS) -o $@ $< -lm

solver/sc2d_sym: solver/sc2d_sym.c
	$(CC) $(CFLAGS) -march=native -ffast-math -o $@ $< -lm

solver/sc2d_free: solver/sc2d_free.c
	$(CC) $(CFLAGS) -march=native -ffast-math -o $@ $< -lm

solver/rest2d: solver/rest2d.c
	$(CC) $(CFLAGS) -march=native -ffast-math -o $@ $< -lm

solver/flat_relax: solver/flat_relax.c
	$(CC) $(CFLAGS) -march=native -o $@ $< -lm

solver/sc3d: solver/sc3d.c
	$(CC) $(CFLAGS) -march=native -o $@ $< -lm

solver/sc3d_sym: solver/sc3d_sym.c
	$(CC) $(CFLAGS) -march=native -ffast-math -o $@ $< -lm

manuscript: manuscript/main.pdf manuscript/supplement.pdf
manuscript/main.pdf: manuscript/main.tex manuscript/refs.bib
	cd manuscript && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
manuscript/supplement.pdf: manuscript/supplement.tex manuscript/main.pdf manuscript/refs.bib
	cd manuscript && latexmk -pdf -interaction=nonstopmode supplement.tex

test: solver/sc2d solver/sc2d_sym solver/sc2d_free solver/rest2d solver/sc3d solver/sc3d_sym
	python3 -m pytest -q tests

.PHONY: manuscript test
