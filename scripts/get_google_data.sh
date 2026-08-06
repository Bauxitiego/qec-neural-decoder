#!/bin/bash
# Google Quantum AI surface code experiment data, CC-BY-4.0.
# Nature 614, 676-681 (2023). https://zenodo.org/records/6804040
# 301MB download, about 464MB extracted for the surface code subset.
set -e
cd "$(dirname "$0")/../data/google" 2>/dev/null || { mkdir -p "$(dirname "$0")/../data/google"; cd "$(dirname "$0")/../data/google"; }

if [ ! -f google_qec3v5.zip ]; then
  echo "downloading 301MB..."
  curl -L -o google_qec3v5.zip \
    "https://zenodo.org/records/6804040/files/google_qec3v5_experiment_data.zip?download=1"
fi

echo "extracting surface code experiments..."
unzip -q -o google_qec3v5.zip \
  "surface_code_b*_d*_r*/detection_events.b8" \
  "surface_code_b*_d*_r*/obs_flips_actual.01" \
  "surface_code_b*_d*_r*/obs_flips_predicted_by_pymatching.01" \
  "surface_code_b*_d*_r*/obs_flips_predicted_by_correlated_matching.01" \
  "surface_code_b*_d*_r*/obs_flips_predicted_by_tensor_network_contraction.01" \
  "surface_code_b*_d*_r*/circuit_noisy.stim" \
  "surface_code_b*_d*_r*/properties.yml" \
  "README.txt"
echo "done. $(ls -d surface_code_* | wc -l | tr -d ' ') experiment directories."
