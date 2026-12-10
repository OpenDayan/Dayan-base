#***************************************************************************************
# Copyright (c) 2026 Institute of Computing Technology, Chinese Academy of Sciences
#
# Dayan-base is licensed under the Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#     http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
#
# See the Mulan PSL v2 for more details.
#***************************************************************************************

# Included by device/Makefile so tests and libnpu-os.a share the exact ABI/config.
DEVICE_TEST_BUILD ?= $(ROOT)/build/device_tests
DEVICE_TEST_NAMES := $(sort $(patsubst $(ROOT)/device_tests/%/meta.json,%,$(shell find $(ROOT)/device_tests -type f -name meta.json)))
DEVICE_TEST_OBJECTS :=

.PHONY: device-tests device-tests-clean
device-tests:

define device_test_rules
DEVICE_TEST_SOURCES_$(1) := $(sort $(wildcard $(ROOT)/device_tests/$(1)/*.c \
    $(ROOT)/device_tests/$(1)/*.cpp $(ROOT)/device_tests/$(1)/*.cc \
    $(ROOT)/device_tests/$(1)/*.S))
DEVICE_TEST_OBJECTS_$(1) := $$(patsubst $(ROOT)/device_tests/%,$(DEVICE_TEST_BUILD)/%.o,$$(DEVICE_TEST_SOURCES_$(1)))
DEVICE_TEST_OBJECTS += $$(DEVICE_TEST_OBJECTS_$(1))

.PHONY: device-test-$(1)
device-tests: device-test-$(1)
device-test-$(1): $(DEVICE_TEST_BUILD)/$(1)/$(notdir $(1)).elf $(DEVICE_TEST_BUILD)/$(1)/$(notdir $(1)).bin

$(DEVICE_TEST_BUILD)/$(1)/$(notdir $(1)).elf: $$(DEVICE_TEST_OBJECTS_$(1)) $(LIB) \
    linker.ld $(ROOT)/device_tests/rules.mk $(ROOT)/device_tests/$(1)
	@mkdir -p $$(dir $$@)
	$(DEVICE_CC) $(LDFLAGS) -Wl,-Map,$(DEVICE_TEST_BUILD)/$(1)/$(notdir $(1)).map,--gc-sections \
		-Wl,--defsym=CONFIG_REQUIRE_TESTS=1 \
		$$(DEVICE_TEST_OBJECTS_$(1)) $(LIB) -o $$@

$(DEVICE_TEST_BUILD)/$(1)/$(notdir $(1)).bin: $(DEVICE_TEST_BUILD)/$(1)/$(notdir $(1)).elf
	$(DEVICE_OBJCOPY) -O binary $$< $$@
endef

$(foreach test,$(DEVICE_TEST_NAMES),$(eval $(call device_test_rules,$(test))))

define device_test_alias
ifneq ($(1),$(notdir $(1)))
ifeq ($(words $(filter %/$(notdir $(1)) $(notdir $(1)),$(DEVICE_TEST_NAMES))),1)
.PHONY: device-test-$(notdir $(1))
device-test-$(notdir $(1)): device-test-$(1)
endif
endif
endef

$(foreach test,$(DEVICE_TEST_NAMES),$(eval $(call device_test_alias,$(test))))

$(DEVICE_TEST_BUILD)/%.c.o: $(ROOT)/device_tests/%.c $(CONFIG_STAMP)
	@mkdir -p $(dir $@)
	$(DEVICE_CC) $(CPPFLAGS) -I$(dir $<) $(CFLAGS) $(DAYAN_ISA_FLAGS) -MMD -MP -c $< -o $@

$(DEVICE_TEST_BUILD)/%.cpp.o: $(ROOT)/device_tests/%.cpp $(CONFIG_STAMP)
	@mkdir -p $(dir $@)
	$(DEVICE_CXX) $(CPPFLAGS) -I$(dir $<) $(filter-out -std=c11,$(CFLAGS)) \
		$(DAYAN_ISA_FLAGS) -std=c++17 -fno-exceptions -fno-rtti -MMD -MP -c $< -o $@

$(DEVICE_TEST_BUILD)/%.cc.o: $(ROOT)/device_tests/%.cc $(CONFIG_STAMP)
	@mkdir -p $(dir $@)
	$(DEVICE_CXX) $(CPPFLAGS) -I$(dir $<) $(filter-out -std=c11,$(CFLAGS)) \
		$(DAYAN_ISA_FLAGS) -std=c++17 -fno-exceptions -fno-rtti -MMD -MP -c $< -o $@

$(DEVICE_TEST_BUILD)/%.S.o: $(ROOT)/device_tests/%.S $(CONFIG_STAMP)
	@mkdir -p $(dir $@)
	$(DEVICE_CC) $(CPPFLAGS) -I$(dir $<) $(CFLAGS) -MMD -MP -c $< -o $@

device-tests-clean:
	rm -rf $(DEVICE_TEST_BUILD)

-include $(DEVICE_TEST_OBJECTS:.o=.d)
