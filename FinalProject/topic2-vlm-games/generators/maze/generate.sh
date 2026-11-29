#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "Usage: bash generate.sh OUTPUT SMALL_BOARDS MEDIUM_BOARDS LARGE_BOARDS [EXCLUSION_FILE]" >&2
  exit 2
fi
EXCLUDE="${5:-$ROOT/../../test_data/excluded-states.txt}"
[[ -f "$EXCLUDE" ]] || { echo "Missing exclusion list: $EXCLUDE" >&2; exit 2; }

# OUTPUT is given relative to the caller's working directory; resolve both paths
# before switching into the generator directory.
OUTPUT="$(realpath -m -- "$1")"
EXCLUDE="$(realpath -m -- "$EXCLUDE")"

mkdir -p "$ROOT/build/classes"

# Windows/MSYS notes: xargs aborts with an arg_max assertion on some setups, and
# the Windows JVM does not decode non-ASCII command-line paths as UTF-8. Compile
# and run from $ROOT passing only ASCII relative paths, so the same script works
# on Linux, macOS and MSYS.
case "$(uname -s)" in
  MSYS*|MINGW*|CYGWIN*) CPSEP=';' ;;
  *) CPSEP=':' ;;
esac

cd "$ROOT"
OUT_REL="$(realpath -m --relative-to="$ROOT" -- "$OUTPUT")"
EXC_REL="$(realpath -m --relative-to="$ROOT" -- "$EXCLUDE")"

find src/main/java -name '*.java' -exec javac -encoding UTF-8 -cp lib/gson.jar -d build/classes {} +
exec java -Djava.awt.headless=true -cp "build/classes${CPSEP}lib/gson.jar" \
  com.zjt.Main "$OUT_REL" "$2" "$3" "$4" "$EXC_REL"
