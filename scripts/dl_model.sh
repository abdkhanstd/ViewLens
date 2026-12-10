#!/bin/bash
# Download a Hugging Face model through hf-mirror with aria2c and check the LFS files against their sha256.
# usage: bash scripts/dl_model.sh <org/name> <target_dir>
R=$1; D=$2
mkdir -p $D ~/dv/tmp
L=~/dv/tmp/dl_$(basename $R).txt; : > $L
curl -s -m 60 "https://hf-mirror.com/api/models/$R?blobs=true" > $L.json
python3 - $L.json > $L.files <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
for s in d["siblings"]:
    print(s["rfilename"], (s.get("lfs") or {}).get("sha256", "-"))
EOF
while read f h; do echo "https://hf-mirror.com/$R/resolve/main/$f" >> $L; echo "  out=$f" >> $L; done < $L.files
if command -v aria2c > /dev/null; then
  aria2c -i $L -d $D -x8 -s8 -j4 -c --auto-file-renaming=false --console-log-level=warn --summary-interval=300
else
  while read f h; do mkdir -p $(dirname $D/$f); curl -sSL --retry 20 --retry-delay 5 -C - -o $D/$f "https://hf-mirror.com/$R/resolve/main/$f"; done < $L.files
fi
bad=0
while read f h; do
  [ "$h" = "-" ] && continue
  [ "$(sha256sum $D/$f | cut -c1-64)" = "$h" ] || { echo "CHECKSUM_FAIL $f"; bad=1; }
done < $L.files
[ $bad = 0 ] && echo "DL_OK $R"
