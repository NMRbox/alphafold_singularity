# Debian packaging support (nmrbox-nmr-alphafold2). Container images are built by build.sh.
# The version comes from the git branch name, e.g. branch v2.3.2.2 -> 2.3.2.2
.DEFAULT_GOAL := build
SHELL := /bin/bash
BRANCH := $(shell git branch --show-current 2>/dev/null)
VERS := $(patsubst v%,%,$(BRANCH))
CONTROL := debian/control
CONTROL_LINE := XB-Nmrbox-Version: $(VERS)
# don't let uv pick up a pyproject.toml from a parent directory (e.g. /NMRbox)
UV_RUN := uv run --no-project

build: packaging/alphafold control check-script-version

check-version:
	@if [[ ! "$(VERS)" =~ ^[0-9]+(\.[0-9]+)*$$ ]]; then \
		echo "git branch '$(BRANCH)' is not a version branch (expected v<version>, e.g. v2.3.2.2)" >&2; \
		exit 1; \
	fi

# regenerated on every build so it always matches the branch version
packaging/alphafold: FORCE | check-version
	$(UV_RUN) packaging/makewrapper.py $(VERS)

# ensure debian/control carries the branch version
control: | check-version
	@if ! grep -Fqx '$(CONTROL_LINE)' $(CONTROL); then \
		sed -i 's/^XB-Nmrbox-Version:.*/$(CONTROL_LINE)/' $(CONTROL); \
		echo "$(CONTROL): set $(CONTROL_LINE)"; \
	fi
	@grep -Fqx '$(CONTROL_LINE)' $(CONTROL) || { echo "$(CONTROL): no XB-Nmrbox-Version line to update" >&2; exit 1; }

# alphafold.py --version prints "alphafold.py <version> (AlphaFold <commit>)"; it is edited by hand
check-script-version: | check-version
	@output=$$($(UV_RUN) alphafold.py --version) || { echo "alphafold.py --version failed" >&2; exit 1; }; \
	reported=$$(cut -d' ' -f2 <<< "$$output"); \
	if [[ "$$reported" != "$(VERS)" ]]; then \
		echo "alphafold.py --version reports '$$reported', branch is $(VERS); update alphafold.py" >&2; \
		exit 1; \
	fi

clean:
	rm -f packaging/alphafold

FORCE:

.PHONY: build check-version check-script-version control clean FORCE
