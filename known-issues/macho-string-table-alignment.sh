#!/bin/sh
# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0
#
# known-issue: https://github.com/EdgeFirstAI/hal/issues/336
# Builds the C libraries with and without the Mach-O linker flags and checks
# each library's string table alignment.
#
# Run from the repository root by scripts/known-issues-audit.sh, which sets
# KNOWN_ISSUE_MODE.

set -eu
if [ "$(uname -s)" != Darwin ]; then
  echo "known-issue-probe: skipped: not a macOS host"
  exit 0
fi
mode="${KNOWN_ISSUE_MODE:-on}"
echo "known-issue-note: $(rustc --version), macOS $(sw_vers -productVersion), $(uname -m)"
out=$(mktemp -d "${TMPDIR:-/tmp}/known-issue-macho.XXXXXX")
trap 'rm -rf "$out"' EXIT
unset CARGO_ENCODED_RUSTFLAGS RUSTFLAGS
host=$(rustc -vV | sed -n 's/^host: //p')

# Prints the rustflags of table $2 in cargo config $1, without the strip and
# linker flags.
config_flags() {
  python3 - "$1" "$2" <<'PY'
import re
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    text = handle.read()
table = re.search(
    r"^\[" + re.escape(sys.argv[2]) + r"\]\s*$(.*?)(?=^\[|\Z)", text, re.MULTILINE | re.DOTALL
)
array = re.search(r"rustflags\s*=\s*\[(.*?)\]", table.group(1), re.DOTALL) if table else None
flags = re.findall(r'"([^"]*)"', array.group(1)) if array else []
kept = []
index = 0
while index < len(flags):
    if flags[index : index + 2] in (["-C", "strip=none"], ["-C", "link-arg=-Wl,-x"]):
        index += 2
        continue
    kept.append(flags[index])
    index += 1
print(" ".join(kept))
PY
}

for leaf in tensor-capi image-capi codec-capi decoder-capi tracker-capi kernels-capi; do
  if [ "$mode" = off ]; then
    flags=$(config_flags .cargo/config.toml "target.$host")
    if [ -f "crates/$leaf/.cargo/config.toml" ]; then
      flags="$flags $(config_flags "crates/$leaf/.cargo/config.toml" "target.'cfg(all())'")"
    fi
    echo "known-issue-note: $leaf built with RUSTFLAGS=$flags"
    (cd "crates/$leaf" && RUSTFLAGS="$flags" cargo build --release --target-dir "$out")
  else
    (cd "crates/$leaf" && cargo build --release --target-dir "$out")
  fi
done
python3 - "$out/odd" "$out"/release/libedgefirst_*.dylib <<'PY'
import os
import struct
import sys

odd = 0
for path in sys.argv[2:]:
    with open(path, "rb") as handle:
        data = handle.read()
    if struct.unpack_from("<I", data, 0)[0] != 0xFEEDFACF:
        continue
    offset = 32
    for _ in range(struct.unpack_from("<I", data, 16)[0]):
        command, size = struct.unpack_from("<II", data, offset)
        if command == 0xB:
            count = struct.unpack_from("<I", data, offset + 60)[0]
            odd += count % 2
            print(f"known-issue-note: {os.path.basename(path)}: nindirectsyms={count}")
        offset += size
print(f"known-issue-metric: libraries_with_odd_nindirectsyms={odd}")
with open(sys.argv[1], "w") as handle:
    handle.write(str(odd))
PY
python3 scripts/check_macho_alignment.py "$out"/release/libedgefirst_*.dylib
if [ "$mode" = off ] && [ "$(cat "$out/odd")" = 0 ]; then
  echo "known-issue-probe: skipped: no library has an odd nindirectsyms, so an aligned string table does not show that rustc pads it"
fi
