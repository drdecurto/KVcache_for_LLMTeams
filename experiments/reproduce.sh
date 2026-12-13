#!/usr/bin/env bash
# Reproduce the paper's results. Usage: bash experiments/reproduce.sh <part> [model]
# Environment: MODELS (directory with Hugging Face snapshots: Qwen3-8B, Qwen3-14B, Llama-3.1-8B-Instruct),
#              DATA (LongBench v1 jsonl files in $DATA/longbench, BABILong in $DATA/babilong, HDFS in $DATA/hdfs),
#              OUT  (results directory, default ./results). One GPU per command (H100 64 GB in the paper).
# KVpress-based parts need: pip install -e ".[kvpress]"   (kvpress 0.5.4, transformers 4.57.1)
set -euo pipefail
OUT=${OUT:-results}; M=${2:-Qwen3-8B}; mkdir -p $OUT
syn() {  # synthetic worlds: $1 world, $2 run dir
  case $1 in
   join32)  A="--task joinparity --episodes 150 --seed 8 --n-agents 2 --n-blocks 32 --k-team 2,8,16" ;;
   overlap) A="--task overlap --episodes 150 --seed 9 --n-agents 3 --n-blocks 16 --n-shared 4 --k-team 3,4,6,8,12" ;;
   join128) A="--task joinparity --episodes 100 --seed 6 --n-agents 2 --n-blocks 128 --k-team 2,8,32" ;;
   overlap4) A="--task overlap --episodes 100 --seed 9 --n-agents 4 --n-blocks 16 --n-shared 4 --k-team 4,8,16" ;;
   overlap8) A="--task overlap --episodes 100 --seed 9 --n-agents 8 --n-blocks 16 --n-shared 4 --k-team 8,16,32" ;;
  esac
  python -m kvteam.bench_kvpress --model $MODELS/$M --out $2 $A --methods full,snapkv,kvzip,coordtext,hybrid_kvzip
}
lbt() {  # LongBench team: $1 dataset, $2 partition, $3 n, $4 start, $5 policies, $6 run dir
  S=""; [ "$2" != roundrobin ] && S="--support $DATA/support/support_$1.jsonl"
  python -m kvteam.bench_longbench_team --model $MODELS/$M --data $DATA/longbench/$1.jsonl --out $6 --n $3 --start $4 \
     --agents 2 --budgets 0.0625,0.03125 --policies $5 --partition $2 $S
}
case $1 in
  synthetic)      # Table 2, Figure 3 (Section 5.1-5.2); Appendix: 4/8 agents with overlap4/overlap8
    for w in join32 overlap join128; do syn $w $OUT/synthetic/${M}_$w; done ;;
  teams)          for w in overlap4 overlap8; do syn $w $OUT/synthetic/${M}_$w; done ;;
  longbench)      # Section 5.3 and Table A (round-robin, 200 questions per dataset)
    for d in hotpotqa 2wikimqa musique; do lbt $d roundrobin 200 0 closed_book,team_full,kvzip,snapkv,hybrid_kvzip $OUT/longbench/${M}_roundrobin_$d; done ;;
  support)        # supporting-passage labels for the placement test (needs the source dev sets, see README)
    python scripts/build_support.py $DATA/sources $DATA/support ;;
  placement)      # Section 5.5, Table 3 (pre-registered split vs together)
    for p in split together; do for d in hotpotqa 2wikimqa musique; do lbt $d $p 200 0 team_full,kvzip,hybrid_kvzip $OUT/placement/main_${M}_${p}_$d; done; done
    python scripts/analyze_s5.py $OUT/placement $M ;;
  text)           # Appendix: text-message baseline at matched memory
    for d in hotpotqa 2wikimqa musique; do lbt $d roundrobin 200 0 text_exchange $OUT/text/${M}_roundrobin_$d; done ;;
  context)        # Figure 6 (kept KV is context-bound)
    for nb in 32 64; do python -m kvteam.run_holes --model $MODELS/$M --out $OUT/holes/holes_b$nb --episodes 200 --n-blocks $nb; done
    python -m kvteam.run_holes --model $MODELS/$M --out $OUT/holes/holes_b128 --episodes 120 --n-blocks 128 ;;
  hdfs)           # Section 7 (pre-registered HDFS confirmation); Loghub HDFS_v1 in $DATA/hdfs
    for wk in 150:2 500:4; do W=${wk%:*}; K=${wk#*:}
      python -m kvteam.tasks_hdfs --log $DATA/hdfs/HDFS.log --templates $DATA/hdfs/preprocessed/HDFS.log_templates.csv \
        --traces $DATA/hdfs/preprocessed/Event_traces.csv --labels $DATA/hdfs/preprocessed/anomaly_label.csv \
        --out $OUT/hdfs/hdfs_w$W.json --max-lines 600000 --n 150 --width $W --seed 23
      python -m kvteam.bench_kvpress --model $MODELS/$M --episodes-file $OUT/hdfs/hdfs_w$W.json --episodes 150 --k-team $K \
        --methods full,oracle_text,hybrid_rare,rare_text,kvzip,snapkv --out $OUT/hdfs/hdfs_w$W
    done ;;
  *) echo "parts: synthetic teams longbench support placement text context hdfs"; exit 1 ;;
esac
