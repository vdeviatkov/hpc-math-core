#!/bin/bash
# Full Pi 5 benchmark session. Pinned to core 3, performance governor.
set -u
B=~/hpc-math-core/build/benchmarks/bench_gemm
O=~/pi5-results
cd $O
rm -f DONE
( while [ ! -f DONE ]; do echo "$(date +%T) $(vcgencmd measure_temp) $(vcgencmd get_throttled) $(cat /sys/devices/system/cpu/cpu3/cpufreq/scaling_cur_freq) load=$(cut -d' ' -f1-3 /proc/loadavg)"; sleep 30; done ) > thermal.log &
run() { local out=$1; shift; echo "$(date +%T) start $out" >> progress.log
        taskset -c 3 $B --benchmark_format=csv "$@" > $out 2> ${out%.csv}.err
        echo "$(date +%T) done  $out" >> progress.log; }
run ladder_pi5.csv   --benchmark_filter='^(Reordered|Blocked|NeonReordered|NeonBlocked|NeonPacked)/' --benchmark_repetitions=3 --benchmark_enable_random_interleaving=true
run naive_pi5.csv    --benchmark_filter='^Naive/'
run prefetch_pi5.csv --benchmark_filter='^(Blocked|NeonBlocked)Pf[0-9]+/'
run tiles_pi5.csv    --benchmark_filter='^NeonTile' --benchmark_repetitions=3 --benchmark_enable_random_interleaving=true
run cmp_pi5.csv      --benchmark_filter='^Neon(Blocked|Packed|PackedA)Cmp/' --benchmark_repetitions=3 --benchmark_enable_random_interleaving=true
run packblock_pi5.csv --benchmark_filter='^NeonPackBlock'
run blocks_pi5.csv   --benchmark_filter='^NeonBlock[0-9]'
touch DONE
