# Usage: make install | make all | make verify | make clean
PY ?= python3

install:
	$(PY) -m pip install -r requirements.txt

charts:
	$(PY) generate_charts.py

diagrams:
	$(PY) generate_diagrams.py

index:
	$(PY) build_index.py

images:
	$(PY) generate_images.py

compare:
	$(PY) generate_comparisons.py

all: charts diagrams images compare verify index

verify:
	$(PY) verify_outputs.py

test:
	$(PY) test_project.py

clean:
	rm -f chart_*.png diagram_*.png image_*.png table_*.png
