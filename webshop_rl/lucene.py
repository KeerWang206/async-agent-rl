"""The two Pyserini methods WebShop uses, backed by its actual Anserini JAR."""

import sys
from pathlib import Path


class Document:
    def __init__(self, obj):
        self.doc = obj

    def raw(self):
        return self.doc.get("raw")


class LuceneSearcher:
    def __init__(self, path):
        import jnius_config

        (jar,) = Path(sys.prefix).glob(
            "lib/python*/site-packages/pyserini/resources/jars/*fatjar.jar"
        )
        if not jnius_config.vm_running:
            jnius_config.set_classpath(str(jar))
            jnius_config.add_options("-Xmx1g")
        from jnius import autoclass

        self.obj = autoclass("io.anserini.search.SimpleSearcher")(str(path))

    def search(self, query, k):
        return self.obj.search(query, k)

    def doc(self, docid):
        return Document(self.obj.doc(docid))
