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

INSTALL     ?= install

PREFIX      ?= /usr/local
DESTDIR     ?=
BINDIR      ?= $(PREFIX)/bin
INCLUDEDIR  ?= $(PREFIX)/include
LIBDIR      ?= $(PREFIX)/lib
DATADIR     ?= $(PREFIX)/share
DAYAN_SDKDIR ?= $(LIBDIR)/dayan
DAYAN_FIRMWAREDIR ?= $(DAYAN_SDKDIR)/firmware

.PHONY: all clean check install device device-bl0 device-tests docs docs-check \
	host-driver host-driver-check dycc dycc-check dyperf dyperf-check \
	demo demo-check

all: device host-driver dycc dyperf demo

device:
	$(MAKE) -C device all

device-tests:
	$(MAKE) -C device device-tests

device-bl0:
	$(MAKE) -C device/bl0 all

host-driver:
	$(MAKE) -C host/driver all

host-driver-check: host-driver
	$(MAKE) -C host/driver check

dycc: host-driver
	$(MAKE) -C host/dycc all

dycc-check: dycc
	$(MAKE) -C host/dycc check

dyperf: host-driver
	$(MAKE) -C host/dyperf all

dyperf-check: host-driver-check
	$(MAKE) -C host/dyperf check

demo: host-driver dycc
	$(MAKE) -C demo all

demo-check: demo
	$(MAKE) -C demo check

docs:
	$(MAKE) -C dayan_kernel_docs

docs-check:
	$(MAKE) -C dayan_kernel_docs check

check: host-driver-check dycc-check dyperf-check demo-check

install: all
	PREFIX="$(PREFIX)" DESTDIR="$(DESTDIR)" BINDIR="$(BINDIR)" \
		INCLUDEDIR="$(INCLUDEDIR)" LIBDIR="$(LIBDIR)" DATADIR="$(DATADIR)" \
		DAYAN_SDKDIR="$(DAYAN_SDKDIR)" \
		DAYAN_FIRMWAREDIR="$(DAYAN_FIRMWAREDIR)" INSTALL="$(INSTALL)" \
		./scripts/install.sh

clean:
	rm -rf build
	$(MAKE) -C device/bl0 clean
