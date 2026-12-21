#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source scripts/env.sh
/usr/bin/python3.10 -m venv .venv-web
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_CACHE_DIR="$PWD/.cache/pip"
mkdir -p "$PIP_CACHE_DIR"
for file in items_ins_v2_1000.json items_shuffle_1000.json items_human_ins.json; do
    if ! test -s "data/$file"; then
        curl -fLsS --retry 3 "https://huggingface.co/datasets/HongbangYuan/webshop/resolve/main/$file" -o "data/$file"
    fi
done
sha256sum -c reports/data.sha256
model=.cache/en_core_web_sm-3.7.1-py3-none-any.whl
if ! test -s "$model"; then
    curl -fLsS --retry 3 https://huggingface.co/spacy/en_core_web_sm/resolve/main/en_core_web_sm-any-py3-none-any.whl -o "$model"
fi
echo "86cc141f63942d4b2c5fcee06630fd6f904788d2f0ab005cce45aadb8fb73889  $model" | sha256sum -c -
python -m pip --python .venv-web install -r requirements-web.txt
python -m pip --python .venv-web install --no-deps pyserini==0.21.0 "$model"
