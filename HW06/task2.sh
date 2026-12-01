#!/usr/bin/env bash
#SBATCH -p instruction
#SBATCH -J task2
#SBATCH -o task2.out
#SBATCH -e task2.err
#SBATCH -c 1
#SBATCH --gpus-per-task=1
#SBATCH --mem=16G
#SBATCH -t 0-00:30:00

module load nvidia/cuda

nvcc task2.cu stencil.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 -o task2

R=128
# lines "threads_per_block n time_ms", each time is the fastest of 3 runs
# (the second line of task2's output is the time)
rm -f task2_times.txt
for tpb in 1024 512; do
    for p in $(seq 10 29); do
        n=$((2 ** p))
        t=$(for r in 1 2 3; do ./task2 $n $R $tpb | sed -n 2p; done | sort -g | head -n 1)
        echo "$tpb $n $t" >> task2_times.txt
    done
done
cat task2_times.txt
