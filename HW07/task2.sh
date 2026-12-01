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

nvcc task2.cu reduce.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 -o task2

# lines "threads_per_block N time_ms", each time is the fastest of 3 runs
# (the second line of task2's output is the time)
rm -f task2_times.txt
for tpb in 1024 256; do
    for p in $(seq 10 30); do
        N=$((2 ** p))
        t=$(for r in 1 2 3; do ./task2 $N $tpb | sed -n 2p; done | sort -g | head -n 1)
        echo "$tpb $N $t" >> task2_times.txt
    done
done
cat task2_times.txt
