#!/usr/bin/env bash
#SBATCH -p instruction
#SBATCH -J task3
#SBATCH -o task3.out
#SBATCH -e task3.err
#SBATCH -c 1
#SBATCH --gpus-per-task=1
#SBATCH --mem=16G
#SBATCH -t 0-00:30:00

module load nvidia/cuda

nvcc task3.cu vscale.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 -o task3

# lines "threads_per_block n time_ms", each time is the fastest of 3 runs
# (the first line of task3's output is the kernel time)
rm -f task3_times.txt
for tpb in 512 16; do
    for p in $(seq 10 29); do
        n=$((2 ** p))
        t=$(for r in 1 2 3; do ./task3 $n $tpb | head -n 1; done | sort -g | head -n 1)
        echo "$tpb $n $t" >> task3_times.txt
    done
done
cat task3_times.txt
