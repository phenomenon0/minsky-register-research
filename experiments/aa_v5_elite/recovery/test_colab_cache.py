"""Transport test using synthetic data, no Colab connection."""
from pathlib import Path
import hashlib
import json
import tempfile
import unittest

from colab_backend import cached_generate, REVISION

class Cache(unittest.TestCase):
    def test_greedy_reuse_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            calls=[]
            def fetch(queries, **params):
                calls.append(queries)
                obj=dict(queries=queries,arm="stock",revision=REVISION,worker="fake",**params)
                raw=json.dumps(obj).encode()
                digest=hashlib.sha256(raw).hexdigest()
                (folder/f"request_{digest}.json").write_bytes(raw)
                result=[(user,1) for system,user in queries]
                response=dict(metadata=dict(worker_sha256="fake",adapter_sha256=None),
                              request_sha256=digest,arm="stock",outputs=result)
                (folder/f"response_{digest}.json").write_text(json.dumps(response))
                return result
            generate=cached_generate(folder,'stock',REVISION,'fake',fetch)
            a,b,c=[("sys",s) for s in "abc"]
            args=dict(max_tokens=6144,rf_toks=256,temp=0.,seed=2026)
            generate([a,b],**args)
            self.assertEqual(generate([c,a,b,c],**args),[("c",1),("a",1),("b",1),("c",1)])
            self.assertEqual(calls,[[a,b],[c]])
            generate([a], **(args | {"seed":2027}))
            generate([a], **(args | {"rf_toks":0}))
            self.assertEqual(len(calls),4)
            for p in folder.glob('request_*.json'):
                p.write_bytes(p.read_bytes()+b" ")
            with self.assertRaises(ValueError):
                generate([a],**args)

if __name__=="__main__":
    unittest.main()
