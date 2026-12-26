export V?=0

# If _HOST or _TA specific compilers are not specified, then use CROSS_COMPILE
HOST_CROSS_COMPILE ?= $(CROSS_COMPILE)
TA_CROSS_COMPILE ?= $(CROSS_COMPILE)

.PHONY: all hostlib sync ta
all:
	@test -n "$(O)" || (echo 'Set O to an output directory; normal builds use optee_examples through build/Makefile.'; exit 1)
	$(MAKE) -C host O="$(abspath $(O))/host" CROSS_COMPILE="$(HOST_CROSS_COMPILE)" --no-builtin-variables
	$(MAKE) -C ta O="$(abspath $(O))/ta" CROSS_COMPILE="$(TA_CROSS_COMPILE)" LDFLAGS=""

hostlib:
	bash ./scripts/build_hostlib.sh

sync:
	bash ./scripts/sync_to_optee_examples.sh

ta:
	@test -n "$(O)" || (echo 'Set O to an output directory'; exit 1)
	$(MAKE) -C ta O="$(abspath $(O))/ta" CROSS_COMPILE="$(TA_CROSS_COMPILE)" LDFLAGS=""

.PHONY: clean
clean:
	@test -n "$(O)" || (echo 'Set O to the output directory to clean'; exit 1)
	$(MAKE) -C host O="$(abspath $(O))/host" clean
	$(MAKE) -C ta O="$(abspath $(O))/ta" clean
