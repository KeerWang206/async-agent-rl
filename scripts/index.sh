#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export ROOT=$PWD
export PYTHONPATH="$ROOT/.vendor/webshop:$ROOT"
export PATH="$ROOT/.venv-web/bin:$PATH"
export PYTHONNOUSERSITE=1
mkdir -p .vendor/webshop
cp -R upstream/webshop/. .vendor/webshop/
cd .vendor/webshop
ln -sfn "$ROOT/data" data
# No changes to scoring, documents, action handling, or HTML.
sed -i -e 's/from pyserini.search.lucene import LuceneSearcher/from webshop_rl.lucene import LuceneSearcher/' web_agent_site/engine/engine.py
sed -i -e '/^import torch$/d' -e 's/torch.manual_seed(self._seed)/if self.kwargs.get("get_image"): raise NotImplementedError("text only")/' web_agent_site/envs/web_agent_text_env.py
cd search_engine
mkdir -p resources{,_100,_1k,_100k}
python convert_product_file_format.py
wc -l resources/documents.jsonl
jar=$(echo "$ROOT"/.venv-web/lib/python3.10/site-packages/pyserini/resources/jars/*fatjar.jar)
java -cp "$jar" io.anserini.index.IndexCollection -collection JsonCollection -input resources -index indexes -generator DefaultLuceneDocumentGenerator -threads 1 -storePositions -storeDocvectors -storeRaw
