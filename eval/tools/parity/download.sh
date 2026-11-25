#!/usr/bin/env bash
# Downloads for docs/PARITY.md (P1). Resumable: run again to continue. Data goes to eval/data/ (not in git).
set -u
cd "$(dirname "$0")/../../.."
get() {  # record file dir
  mkdir -p "eval/data/$3"
  local url="https://zenodo.org/records/$1/files/$2?download=1"
  echo "$(date +%T) $3/$2"
  curl -sS -L -C - --retry 5 --retry-delay 10 -o "eval/data/$3/$2" "$url" || echo "FAILED $3/$2"
}
get 5851157 trimice-dlc-2021-06-22.zip trimouse
get 5851109 pups-dlc-2021-03-24.zip parenting
get 14218678 labeled-data.zip adpt
get 10618947 TopviewMouse5K.tar.gz topviewmouse5k
for r in 11235068 8186065 8188683; do
  get $r METADATA.csv bohacek_$r
  get $r data.zip bohacek_$r
done
get 8188683 METADATA_ROCHE.csv bohacek_8188683
get 11235068 Videos.zip bohacek_11235068
get 8186065 Videos.zip bohacek_8186065
echo "$(date +%T) done"
