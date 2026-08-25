#!/bin/bash

#SBATCH --job-name=iso_P64
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=32
#SBATCH --output=slurm_output_P64.out
#SBATCH --error=slurm_error_P64.err
#SBATCH --partition=cpu
#SBATCH --time=00:10:00


# P=64: px=4, py=4, pz=4, ppn=32
# Runs both nx=120 and nx=240, 5 repetitions each
# Timing lines appended to common timing.txt
 
EXEC=./src
D=7; T=5; SEED=1000; F=2; ISO=500
PX=4; PY=4; PZ=4; PPN=32; P=64
 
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
