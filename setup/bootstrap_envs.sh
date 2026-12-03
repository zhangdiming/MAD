#!/usr/bin/env bash
set -uo pipefail
source ~/miniconda3/etc/profile.d/conda.sh

PIP_ARGS="-i https://pypi.tuna.tsinghua.edu.cn/simple"
COMMON="numpy scipy scikit-learn munkres pyyaml"

have() { conda env list | awk '{print $1}' | grep -qx "$1"; }

fix_execstack() {
  local name="$1"
  conda run -n "$name" pip install $PIP_ARGS -q patchelf >/dev/null 2>&1 || return 0
  conda run -n "$name" bash -c '
    LIB=$(python -c "import os,sys,torch;print(os.path.join(os.path.dirname(torch.__file__),\"lib\"))" 2>/dev/null) || exit 0
    n=0
    for so in "$LIB"/*.so*; do
      readelf -lW "$so" 2>/dev/null | grep -q "GNU_STACK.*RWE" || continue
      patchelf --clear-execstack "$so" 2>/dev/null && n=$((n+1))
    done
    [ "$n" -gt 0 ] && echo "   cleared exec-stack on $n .so files"
  ' 2>/dev/null || true
}

mk() {
  local name="$1" py="$2"; shift 2
  if have "$name"; then echo "== $name already exists, skipping"; return 0; fi
  echo "== creating $name (python $py)"
  conda create -n "$name" "python=$py" -y -q || { echo "   FAILED create $name"; return 1; }
  conda run -n "$name" pip install $PIP_ARGS -q "$@" || { echo "   FAILED torch $name"; return 1; }
  conda run -n "$name" pip install $PIP_ARGS -q $COMMON || { echo "   FAILED common $name"; return 1; }
  fix_execstack "$name"
  echo "   ok: $(conda run -n "$name" python -c 'import torch;print("torch",torch.__version__,"cuda",torch.cuda.is_available())' 2>&1|tail -1)"
}

mk mvl-legacy 3.9  torch==1.12.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
mk mvl-mid    3.11 torch==2.2.2 --extra-index-url https://download.pytorch.org/whl/cu121
mk mvl-new    3.12 torch==2.8.0
mk mvl-plci   3.11 torch==2.5.1 --extra-index-url https://download.pytorch.org/whl/cu124 && \
  conda run -n mvl-plci pip install $PIP_ARGS -q -r "$(cd "$(dirname "$0")" && pwd)/../requirements/mvl-plci.txt"

echo
echo "== environment list"
conda env list | grep mvl-
