QUARTO ?= quarto
QUARTO_PYTHON ?= .venv/bin/python
QUARTO_CMD = QUARTO_PYTHON=$(QUARTO_PYTHON) $(QUARTO)

.PHONY: .uv
.uv:
	@uv -V || echo 'Please install uv: https://docs.astral.sh/uv/getting-started/installation/'

.PHONY: jupyter
jupyter: .uv
	uv run jupyter lab

.PHONY: lint
lint:
	uvx ruff check
	uvx ty check

.PHONY: html
html: pdf
	$(QUARTO_CMD) render --to html

.PHONY: pdf
pdf:
	$(QUARTO_CMD) render mineria.ipynb --to pdf --output-dir .
	@if grep -q '<title>Redirect to mlp.html</title>' $(CURRENT_DIR)/index.html 2>/dev/null; then rm $(CURRENT_DIR)/index.html; fi


.PHONY: preview
preview: pdf
	$(QUARTO_CMD) preview --to html

.PHONY: check
check:
	$(QUARTO_CMD) check

.PHONY: entrega
entrega:
	rm -f Alejandro_de_Cora.zip
	find . -type f \
		\( -not -path "*/\.*" -o -path "*/.vscode*" \) \
		-not -path "*/__pycache__/*" \
		-not -path "*/docs/*" \
		-not -name "*.zip" \
		-not -name "play*.ipynb" \
		-not -name "RubricaPractica1.ods" \
		-not -name "SelModelos.pdf" \
		| zip -r Alejandro_de_Cora.zip -@
	@echo "Entrega zip creada: Alejandro_de_Cora.zip"