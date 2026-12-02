#!/bin/bash
# Step 9 (CPU).   DATA=configs/data/pano_fdi.yaml bash launch/submit.sh 09_prepare_coco_fdi
#SBATCH --job-name=toothid_prep_coco
#SBATCH --cluster=htc --account=lzhan
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=48g
#SBATCH --time=02:00:00
set -euo pipefail
source launch/env.sh        # cwd is the module root (submit.sh sets --chdir)
$TOOTHID_PY scripts/09_prepare_coco_fdi.py --data "$DATA" --workers "$SLURM_CPUS_PER_TASK"
