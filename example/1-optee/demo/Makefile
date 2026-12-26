ROOT_RESOLVER := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))../../../CI-TA/scripts/project_root.sh
REPO_ROOT := $(shell bash "$(ROOT_RESOLVER)" "$(PROJECT_ROOT)" "$(CURDIR)")
ifeq ($(strip $(REPO_ROOT)),)
$(error Set PROJECT_ROOT to the project containing build/Makefile)
endif
CI_CA_DIR := $(REPO_ROOT)/CI/ConfInfer/CI-CA
CI_TA_DIR := $(REPO_ROOT)/CI/ConfInfer/CI-TA
HOST_DIR := $(REPO_ROOT)/out-br/host
TARGET_ROOTFS_DIR := $(REPO_ROOT)/out-br/target
TARGET_APP_DIR := $(TARGET_ROOTFS_DIR)/root
TARGET_LIB_DIR := $(TARGET_ROOTFS_DIR)/usr/lib64
SYSROOT := $(HOST_DIR)/aarch64-buildroot-linux-gnu/sysroot
BIN_DIR := $(HOST_DIR)/bin
SYNC_TARGET_DIR := $(REPO_ROOT)/optee_examples/CI-TA
SYNC_CI_TA ?= 1

override CC := $(BIN_DIR)/aarch64-linux-gnu-gcc
override CXX := $(BIN_DIR)/aarch64-linux-gnu-g++
override AR := $(BIN_DIR)/aarch64-linux-gnu-ar
override RANLIB := $(BIN_DIR)/aarch64-linux-gnu-ranlib

TEEC_EXPORT := $(SYSROOT)/usr
ARTIFACT_DIR := $(REPO_ROOT)/.codex_build/1-optee-demo
OUT_DIR := $(ARTIFACT_DIR)
SOURCES := main.cc $(wildcard tests/*.cc)
OBJS := $(patsubst %.cc,$(OUT_DIR)/%.o,$(SOURCES))
BINARY := $(OUT_DIR)/confinfer_demo
DEPLOY_BINARY := $(TARGET_APP_DIR)/$(notdir $(BINARY))
CONFINFER_LIB := $(TARGET_LIB_DIR)/libConfInfer.so

CPPFLAGS += --sysroot=$(SYSROOT)
ifeq ($(notdir $(realpath $(REPO_ROOT)/build/Makefile)),hikey960.mk)
CPPFLAGS += -DCONFINFER_HIKEY960
endif
CPPFLAGS += -I$(CI_CA_DIR)/include
CPPFLAGS += -I$(CI_CA_DIR)/include/Kernel
CPPFLAGS += -I$(CI_CA_DIR)/include/Kernel/core/ops
CPPFLAGS += -I$(CI_TA_DIR)/host/include
CPPFLAGS += -I$(CI_TA_DIR)/ta/include
CPPFLAGS += -I$(TEEC_EXPORT)/include
CPPFLAGS += -I$(REPO_ROOT)/CI/TrustSpan/linux/include/uapi/misc
CXXFLAGS += -Wall -Wextra -O2 -std=c++20 -MMD -MP

LDADD += $(CONFINFER_LIB)
LDADD += -L$(TEEC_EXPORT)/lib -lteec -ldl -lpthread -lm
# -Wl,xxx 表示 xxx 这个参数传给链接器 ld
# -rpath-link 是链接阶段使用的库搜索路径
LDFLAGS += -Wl,-rpath-link,$(TARGET_LIB_DIR)
LDFLAGS += -Wl,-rpath,/usr/lib64 -Wl,-rpath,/usr/lib

.PHONY: all clean info sync_ci_ta check_confinfer_lib

all: sync_ci_ta check_confinfer_lib $(BINARY)

sync_ci_ta:
ifeq ($(SYNC_CI_TA),1)
	@if [ -e "$(SYNC_TARGET_DIR)" ] && [ ! -w "$(SYNC_TARGET_DIR)" ]; then \
		echo "Skip CI-TA sync: $(SYNC_TARGET_DIR) is not writable in current environment."; \
	else \
		CONFINFER_CI_TA_REPO_ROOT="$(REPO_ROOT)" bash "$(CI_TA_DIR)/scripts/sync_to_optee_examples.sh"; \
	fi
else
	@echo "Skip CI-TA sync: SYNC_CI_TA=$(SYNC_CI_TA)"
endif

check_confinfer_lib:
	test -f "$(CONFINFER_LIB)" || \
	( echo "Missing $(CONFINFER_LIB). Build and deploy the aarch64 ConfInfer library first."; exit 1 )

info:
	@echo "REPO_ROOT=$(REPO_ROOT)"
	@echo "CI_CA_DIR=$(CI_CA_DIR)"
	@echo "CI_TA_DIR=$(CI_TA_DIR)"
	@echo "HOST_DIR=$(HOST_DIR)"
	@echo "SYSROOT=$(SYSROOT)"
	@echo "CC=$(CC)"
	@echo "CXX=$(CXX)"
	@echo "TARGET_APP_DIR=$(TARGET_APP_DIR)"
	@echo "TARGET_LIB_DIR=$(TARGET_LIB_DIR)"
	@echo "CONFINFER_LIB=$(CONFINFER_LIB)"
	@echo "BINARY=$(BINARY)"
	@echo "DEPLOY_BINARY=$(DEPLOY_BINARY)"

$(OUT_DIR):
	mkdir -p $(OUT_DIR)

$(OUT_DIR)/%.o: %.cc | $(OUT_DIR)
	mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

-include $(OBJS:.o=.d)

$(BINARY): check_confinfer_lib $(OBJS) | $(OUT_DIR)
	$(CXX) $(LDFLAGS) -o $@ $(OBJS) $(LDADD)
	mkdir -p $(TARGET_APP_DIR)
	cp -f $@ $(DEPLOY_BINARY)


clean:
	rm -rf $(OUT_DIR) $(BINARY)
