#!/bin/sh
# Full rerun with the fixed training sampler: 40 trainings (4 parallel), then
# every result section (parallel), then merge. Run from the repo root.
set -e
xargs -P 4 -L 1 python3 rerun_fixed/train_one.py < rerun_fixed/jobs.txt
printf 'core\nablation\ngeneralization\nstatistics\nexplanation\nsweep\n' | \
  xargs -P 4 -I{} python3 rerun_fixed/build_results.py {}
python3 rerun_fixed/build_results.py merge
