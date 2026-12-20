#!/bin/sh
# The whole CUDA measurement, in the order of docs/performance/optimizations.md: the baseline (3 fresh processes), then for
# each step a pair of the step alone against the official code and a pair of the stack without it against the stack with it
# (bench_pair.py; a pair flagged UNSTABLE is rerun once), then the quality of each stack (bench.py: tile against the official
# fp32 output and GPU memory; check.py: the parrot against the original photo). Logs go to logs/. 20 s idle between runs.
# Run from the repository root on the GPU server:  nohup sh src/fast/run_path_cuda.sh > logs/run.log 2>&1 &
cd "$(dirname "$0")/../.."
P=.venv/bin/python
mkdir -p logs
pair() {  # name, before, after
  sleep 20
  $P src/fast/bench_pair.py --before "$2" --after "$3" > logs/pair-$1.log 2>&1
  if grep -q UNSTABLE logs/pair-$1.log; then sleep 20; $P src/fast/bench_pair.py --before "$2" --after "$3" > logs/pair-$1-rerun.log 2>&1; fi
}
quality() {  # name, flags
  $P src/fast/bench.py --opt "$2" --runs 1 > logs/quality-$1.log 2>&1
  (cd src/fast && ../../$P check.py --opt "$2") > logs/check-$1.log 2>&1
}
for r in a b c; do sleep 20; $P src/official/bench.py --device cuda > logs/baseline-$r.log 2>&1; done
pair O1 base O1
for k in 2 3 4 5 6 7 8 9 10; do
  pair O$k-alone base O$k
  pair O$k-stack O1-O$((k-1)) O1-O$k
done
S=O1-O10
pair O9-C-alone base O9-C;   pair O9-C-stack  $S $S,O9-C;  S=$S,O9-C
pair O10-C-alone base O10-C; pair O10-C-stack $S $S,O10-C; S=$S,O10-C
for k in K1-C K2-C K3-C K4-C; do
  pair $k-alone base $k
  pair $k-stack $S $S,$k
  S=$S,$k
done
quality base ''
for k in 1 2 3 4 5 6 7 8 9 10; do quality O1-O$k O1-O$k; done
S=O1-O10
for k in O9-C O10-C K1-C K2-C K3-C K4-C; do S=$S,$k; quality $k-stack $S; quality $k-alone $k; done
$P src/fast/bench_steps_cuda.py > logs/steps.log 2>&1
echo done > logs/done
