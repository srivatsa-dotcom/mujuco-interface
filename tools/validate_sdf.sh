#!/usr/bin/env bash
# Check SDF / .world files with whichever Gazebo command-line tool is installed.
#   tools/validate_sdf.sh world.sdf [more.world ...]
set -u
if command -v gz >/dev/null; then check=(gz sdf -k)          # Gazebo Garden and newer
elif command -v ign >/dev/null; then check=(ign sdf -k)      # Ignition Fortress / Edifice
elif command -v gzsdf >/dev/null; then check=(gzsdf check)   # Gazebo Classic
else echo "No gz, ign or gzsdf found. Install Gazebo (https://gazebosim.org/docs) to validate SDF." >&2; exit 2; fi
status=0
for f in "$@"; do
  if "${check[@]}" "$f"; then echo "ok    $f"; else echo "FAIL  $f"; status=1; fi
done
exit $status
