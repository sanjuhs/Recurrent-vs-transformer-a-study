PYTHON ?= python3
CXX ?= c++
.PHONY: test check paper learn
test:
	$(PYTHON) -m unittest discover -v

check: test
	mkdir -p build
	$(PYTHON) recall.py
	$(PYTHON) cues.py
	$(CXX) -std=c++17 -O3 -Wall -Wextra -pedantic enumeration.cpp -o build/enumeration
	build/enumeration > build/certificate.txt
	diff -u results/enumeration.txt build/certificate.txt

learn:
	$(PYTHON) learn.py --output build/learn.csv

paper:
	mkdir -p build
	$(PYTHON) paper/figures.py
	cd build && pdflatex -interaction=nonstopmode -halt-on-error ../paper/study.tex
	cd build && pdflatex -interaction=nonstopmode -halt-on-error ../paper/study.tex
	cp build/study.pdf paper/study.pdf
	pdftoppm -singlefile -scale-to 1560 -png build/timing.pdf paper/timing
