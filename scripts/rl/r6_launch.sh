#!/usr/bin/env bash
# Phase 6 launcher (docs/rl/next_steps.md). Needs KAGGLE_USERNAME; the API token
# comes from the network proxy (kaggle/kg.py).
#   bash scripts/rl/r6_launch.sh grads   # 6a: one 2xT4 job, ~1.5-2 h
#   (download its grads.npz to data/rl/r6/, then: python scripts/rl/build_r6_manifest.py)
#   bash scripts/rl/r6_launch.sh arms    # 6c: two 2xT4 jobs (draws 0-3 and 4-7), ~5 h each
set -euo pipefail
cd "$(dirname "$0")/../.."
U="${KAGGLE_USERNAME:?set KAGGLE_USERNAME}"
PIP=(--pip "trl[vllm]==1.19.0" peft)
push() { KAGGLE_API_TOKEN=proxy-injected python3 kaggle/kg.py kernels push -p "kaggle/build/$1" 2>&1 | grep -i "push\|error" | sed "s/$U/<kaggle-user>/g"; }
case "${1:-}" in
  grads)
    python3 kaggle/build_kernel.py scripts/rl/r6_grads.py --user "$U" --name r6-grads --bundle "${PIP[@]}" \
      --files data/rl/r2_pool.json data/rl/r0_split.json \
      --kernel-sources "$U/datavalue-r1c-warmup2" "$U/datavalue-r2-pool" | tail -1
    push r6-grads ;;
  arms)
    test -f data/rl/r6_manifest.json || { echo "build data/rl/r6_manifest.json first"; exit 1; }
    for part in a b; do
      if [ $part = a ]; then D="0 1 2 3"; B="--baseline"; else D="4 5 6 7"; B=""; fi
      python3 kaggle/build_kernel.py scripts/rl/run_arms.py --user "$U" --name "r6-arms-$part" --bundle "${PIP[@]}" \
        --files data/rl/r6_manifest.json data/rl/r0_split.json --kernel-sources "$U/datavalue-r1c-warmup2" \
        --args "--manifest data/rl/r6_manifest.json --draws $D $B --hours 11" | tail -1
      push "r6-arms-$part"
    done ;;
  *) echo "usage: $0 grads|arms"; exit 1 ;;
esac
date -u
