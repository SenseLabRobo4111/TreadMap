#!/bin/bash
# Downloads the three networks into models/ and checks every file.
#   bash field/models/get_models.sh                 all three (11 GB)
#   bash field/models/get_models.sh treadmap        only one: treadmap, pi3x or mapanything
#   HF_ENDPOINT=https://hf-mirror.com bash field/models/get_models.sh      if huggingface.co cannot be reached
# It can be stopped and started again, a broken download goes on where it was.
set -e
cd "$(dirname "$0")"
HF="${HF_ENDPOINT:-https://huggingface.co}"
WHAT="${1:-all}"

fetch() { # folder, file, address, sha256
  mkdir -p "$1"
  if [ -f "$1/$2" ] && echo "$4  $1/$2" | sha256sum --check --status; then echo "OK    $1/$2 is there"; return; fi
  echo "GET   $1/$2"
  curl --fail --location --retry 5 --continue-at - --output "$1/$2" "$3"
  echo "$4  $1/$2" | sha256sum --check --status || { echo "BAD   $1/$2 is damaged. Delete it and start again."; exit 1; }
  echo "OK    $1/$2"
}

if [ "$WHAT" = all ] || [ "$WHAT" = treadmap ]; then
  fetch treadmap treadmap.safetensors https://github.com/SenseLabRobo4111/TreadMap/releases/download/v1.1/treadmap.safetensors 5d711eb2c6114ae15fd9fb0cc58f356888a01d239096a58362b92b4b3bf6a632
fi
if [ "$WHAT" = all ] || [ "$WHAT" = pi3x ] || [ "$WHAT" = treadmap ]; then # TreadMap needs the code of Pi3, Pi3X also its weights
  R="$HF/yyfz233/Pi3X/resolve/bb1deea4d7423de5b30691739cb451a3f57dc1d5"
  fetch pi3x config.json "$R/config.json" 0e7d23382f8dc98b6eb15c546a5cb6bfe0021e290d43d72adb0842d57b031967
  fetch pi3x model.safetensors "$R/model.safetensors" 69972d6e1c4492cb4d737a84fe940e357087d81c52f5c9b7c160b49c1f41669a
fi
if [ "$WHAT" = all ] || [ "$WHAT" = mapanything ]; then
  R="$HF/facebook/map-anything/resolve/a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa"
  fetch mapanything config.json "$R/config.json" 65701d09d99ed37a21d295f0d138978b3d584ab3bccdbcb4a2853da212b676c5
  fetch mapanything model.safetensors "$R/model.safetensors" 981f060c64664dff3272b5f5a823d350abe71a2f144444db4cfc325f3ed5a3a0
fi
echo "DONE  $(du -sh . | cut -f1) in $(pwd)"
