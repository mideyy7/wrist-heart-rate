PY := .venv/bin/python

.PHONY: dsp test
dsp:
	cmake -S dsp -B build/dsp -DPython_EXECUTABLE=$(abspath $(PY)) > /dev/null
	cmake --build build/dsp -j

test: dsp
	$(PY) -m pytest -q
