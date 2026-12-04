#!/bin/bash
# Fetch the baseline methods that the benchmark harness uses from source, at the commits used for the manuscript, and apply the
# small local patches in patches/ (they reproduce the copies the benchmarks were run with).
#
#   bash install_third_party.sh [DEST]      # DEST defaults to $ECLARE_THIRD_PARTY or <this folder>/src
#
# Then:
#   scJoint: used in place by ../scjoint/scjoint_{zs,native}.py and scripts/benchmark_diagonal/scJoint/scJoint_latents.py
#            (they read $ECLARE_THIRD_PARTY/scJoint, default <this folder>/src/scJoint); environment: envs/scjoint_env.yml
#   scDART:  pip install -e DEST/scDART   into the scdart_env environment (envs/scdart_env.yml)
#   MOJITOO: pip install DEST/MOJITOO/pymojitoo   into the mojitoo_env environment (envs/mojitoo_env.yml)
# The other baselines (GLUE, multiVI, Seurat v5 bridge, scButterfly, scCross, Cobolt) are released packages: see ../setup_envs.sh
# and envs/*.yml.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEST=${1:-${ECLARE_THIRD_PARTY:-$HERE/src}}
mkdir -p "$DEST"
fetch() {  # name url commit patch
  local name=$1 url=$2 commit=$3 patchfile=$4
  if [ ! -d "$DEST/$name/.git" ]; then git clone -q "$url" "$DEST/$name"; fi
  git -C "$DEST/$name" checkout -q "$commit"
  if git -C "$DEST/$name" apply --check "$HERE/patches/$patchfile" 2>/dev/null; then
    git -C "$DEST/$name" apply "$HERE/patches/$patchfile"
    echo "$name: $commit + patches/$patchfile"
  else
    echo "$name: patch already applied or not applicable; check $DEST/$name" >&2
  fi
}
fetch scJoint https://github.com/SydneyBioX/scJoint.git cbbfa5d7e7faa35f3d725bd5257507a01a22810f scjoint.patch
fetch scDART  https://github.com/PeterZZQ/scDART.git    b76bad6e62df3ad1121c393bcd423dbc0d4c01ea scdart.patch
fetch MOJITOO https://github.com/CostaLab/MOJITOO.git   1ee6af174fc8ba31641f82baaec589ec6ebb4576 mojitoo.patch
echo "third-party sources in $DEST"
