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

include ../../toolchain.mk

.PHONY: clean all
.ONESHELL:

all: bootrom.img bootrom.elf bootrom.objdump

%.objdump: %.elf
	$(DEVICE_OBJDUMP) $< -S >$@

%.img: %.bin
	dd if=$< of=$@ bs=128 conv=sync

%.bin: %.elf
	$(DEVICE_OBJCOPY) -O binary $< $@

%.elf: %.S linker.ld .toolchain
	$(DEVICE_CC) --target=riscv64-unknown-elf -march=rv64g -fuse-ld=$(DEVICE_LD) -Tlinker.ld -g $< -nostdlib -static -Wl,--no-gc-sections -o $@

clean:
	rm -f *.elf *.img *.objdump *.bin .toolchain .toolchain.tmp

.PHONY: FORCE
.toolchain: FORCE
	@printf '%s\n' '$(DEVICE_CC)' '$(DEVICE_LD)' \
		'$(DEVICE_OBJCOPY)' '$(DEVICE_OBJDUMP)' > $@.tmp
	@if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv -f $@.tmp $@; fi
FORCE:
