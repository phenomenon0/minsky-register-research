# Minsky Register Runtime — Standalone Verification & Dataset Makefile
# Zero GPU required for CPU unit tests, sanitizer gates, and dataset checks.

CC        ?= gcc
CLANG     ?= clang
PYTHON    ?= python3
# Prefer TMPDIR when set; otherwise fall back from /tmp to /var/tmp when /tmp
# is nearly full (e.g., tight tmpfs user quota), keeping builds outside the repo.
TMP_ROOT  ?= $(shell if [ -n "$$TMPDIR" ] && [ -d "$$TMPDIR" ]; then printf '%s' "$$TMPDIR"; elif [ -d /var/tmp ] && [ -w /var/tmp ]; then printf '%s' /var/tmp; else printf '%s' /tmp; fi)
BUILD_DIR ?= $(TMP_ROOT)/minsky-research-build

CFLAGS_COMMON := -std=c11 -Iinclude -O2 -Wall -Wextra -Werror
CFLAGS_SAN    := -std=c11 -Iinclude -O2 -g -Wall -Wextra -Werror \
                 -fsanitize=address,undefined -fno-sanitize-recover=all

.PHONY: all test sanitize export-dataset verify-dataset clean

all: test verify-dataset

$(BUILD_DIR):
	@mkdir -p "$(BUILD_DIR)"

test: $(BUILD_DIR)
	TMPDIR="$(BUILD_DIR)" $(CC) $(CFLAGS_COMMON) tests/test_minsky_reg.c  -o "$(BUILD_DIR)/test_minsky_reg"
	TMPDIR="$(BUILD_DIR)" $(CC) $(CFLAGS_COMMON) tests/test_minsky_jump.c -o "$(BUILD_DIR)/test_minsky_jump"
	"$(BUILD_DIR)/test_minsky_reg"
	"$(BUILD_DIR)/test_minsky_jump"

sanitize: $(BUILD_DIR)
	@if command -v "$(CLANG)" >/dev/null 2>&1; then \
		set -e; \
		TMPDIR="$(BUILD_DIR)" $(CLANG) $(CFLAGS_SAN) tests/test_minsky_reg.c  -o "$(BUILD_DIR)/test_minsky_reg_asan"; \
		TMPDIR="$(BUILD_DIR)" $(CLANG) $(CFLAGS_SAN) tests/test_minsky_jump.c -o "$(BUILD_DIR)/test_minsky_jump_asan"; \
		ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 "$(BUILD_DIR)/test_minsky_reg_asan"; \
		ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 "$(BUILD_DIR)/test_minsky_jump_asan"; \
	else \
		echo "SKIP sanitize: $(CLANG) not found in PATH"; \
	fi

export-dataset:
	$(PYTHON) scripts/export_hf_dataset.py

verify-dataset:
	$(PYTHON) scripts/verify_hf_dataset.py

clean:
	rm -rf "$(BUILD_DIR)" build
