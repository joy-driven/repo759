#!/usr/bin/env bash
#SBATCH -p instruction
#SBATCH -J task1
#SBATCH -o task1.out
#SBATCH -e task1.err
#SBATCH -c 1
#SBATCH --gpus-per-task=1
#SBATCH --mem=16G
#SBATCH -t 0-00:40:00

module load nvidia/cuda

nvcc task1.cu matmul.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 -o task1

# lines "threads_per_block n time_ms", each time is the fastest of 3 runs
# (the second line of task1's output is the time)
rm -f task1_times.txt
for tpb in 1024 256; do
    for p in $(seq 5 14); do
        n=$((2 ** p))
        t=$(for r in 1 2 3; do ./task1 $n $tpb | sed -n 2p; done | sort -g | head -n 1)
        echo "$tpb $n $t" >> task1_times.txt
    done
done
cat task1_times.txt
