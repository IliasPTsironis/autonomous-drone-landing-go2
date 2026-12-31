#!/usr/bin/env bash
# Δημιουργεί τον φάκελο εργασίας των πειραμάτων s21–s25 (προεπιλογή ~/thesis/drone_sim_v67),
# με τον κώδικα, τις καταγραφές και τα αποτελέσματα που απαιτούν τα experiments/run_sNN.sh.
# Υπάρχων φάκελος δεν μεταβάλλεται.
#   bash tools/setup_workspace.sh [φάκελος]
set -eu
HERE="$(cd "$(dirname "$0")/.." && pwd)"; DEST="${1:-$HOME/thesis/drone_sim_v67}"
mkdir -p "${DL:-$HOME/thesis/exports}"
[ -e "$DEST" ] && { echo "Ο φάκελος υπάρχει ήδη: $DEST"; exit 0; }
mkdir -p "$DEST"; cp -r "$HERE/drone_sim/." "$DEST/"
ln -s "$HERE/data/recordings/robust_n10" "$DEST/recs"
ln -s "$HERE/data/recordings/s22" "$DEST/recs_s22"
for s in s20 s21 s22 s23 s24 s25; do cp "$HERE/results/drone/$s/"*.json "$DEST/"; done
echo "Δημιουργήθηκε: $DEST"
