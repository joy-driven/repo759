#!/usr/bin/env bash
#SBATCH -p instruction
#SBATCH -J task1
#SBATCH -o task1.out
#SBATCH -e task1.err
#SBATCH -c 1
#SBATCH --gpus-per-task=1
#SBATCH --mem=24G
#SBATCH -t 0-01:00:00

module load nvidia/cuda

nvcc task1.cu matmul.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 -o task1

# task1 prints 9 lines: first, last, time for int, then float, then double.
# lines "block_dim n int_ms float_ms double_ms"
times() {
    ./task1 $1 $2 | sed -n '3p;6p;9p' | paste -sd ' '
}

# part c: block_dim sweep at n = 2^14
rm -f task1_bd_times.txt
for bd in 4 8 16 32; do
    echo "$bd 16384 $(times 16384 $bd)" >> task1_bd_times.txt
done
cat task1_bd_times.txt

# part b: n = 2^5 ... 2^14 with block_dim = 16
rm -f task1_times.txt
for p in $(seq 5 14); do
    n=$((2 ** p))
    echo "16 $n $(times $n 16)" >> task1_times.txt
done
cat task1_times.txt
