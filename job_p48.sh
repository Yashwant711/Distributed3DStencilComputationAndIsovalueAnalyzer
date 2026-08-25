#!/bin/bash

#SBATCH --job-name=iso_P48
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=48
#SBATCH --output=slurm_output_P48.out
#SBATCH --error=slurm_error_P48.err
#SBATCH --partition=cpu
#SBATCH --time=00:10:00


# P=48: px=6, py=4, pz=2, ppn=48
# Runs both nx=120 and nx=240, 5 repetitions each
# Timing lines appended to common timing.txt
 
EXEC=./src
D=7; T=5; SEED=1000; F=2; ISO=500
PX=6; PY=4; PZ=2; PPN=48; P=48
 
mkdir -p slurm_out
 
echo "*** P=$P nx=120 ***" | tee -a timing.txt
for run in 1 2 3 4 5; do
    OUT=$(mpirun -np $P $EXEC $D $PPN $PX $PY $PZ 120 120 120 $T $SEED $F $ISO)
    TIME=$(echo "$OUT" | tail -1)
    echo "$OUT"
    echo "120 $P $run $TIME" >> timing.txt
done
 
echo "*** P=$P nx=240 ***" | tee -a timing.txt
for run in 1 2 3 4 5; do
    OUT=$(mpirun -np $P $EXEC $D $PPN $PX $PY $PZ 240 240 240 $T $SEED $F $ISO)
    TIME=$(echo "$OUT" | tail -1)
    echo "$OUT"
    echo "240 $P $run $TIME" >> timing.txt
done
