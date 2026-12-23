"""Compare the original inventory and the one new Harbor receipt independently."""
import hashlib
import json
import subprocess

import inventory as inv

HARBOR="aa/receipts/modal_harbor_terminal-bench-science_receipt.json"
SHA="9aaa260e518adfd9d05251b15855ca6b30d1c2a9953bb35e5dc28259bd65f3c2"


def check():
    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=inv.HERE, check=True)
    original=(inv.HERE/"manifest.json").read_bytes()
    expected=json.loads(original)
    current=inv.capture()
    added=current["named_sha256"].keys()-expected["named_sha256"].keys()
    inv.require(added=={HARBOR}, "Unexpected file inventory")
    raw=inv.path(HARBOR).read_bytes()
    inv.require(current["named_sha256"][HARBOR]==hashlib.sha256(raw).hexdigest()==SHA,
                "Harbor receipt changed")
    total=current["hashed"]
    shared={**current,"hashed":{"files":total["files"]-1,"bytes":total["bytes"]-len(raw)},
            "named_sha256":{k:v for k,v in current["named_sha256"].items() if k!=HARBOR}}
    inv.verify(expected,shared)
    roles={}
    for name,run in json.loads(raw)["roles"].items():
        records=run["records"]
        roles[name]=dict(rows=len(records), generated=sum(r["tokens"]>0 for r in records),
                         dns_errors=sum("Temporary failure in name resolution" in r.get("error","")
                                        for r in records),
                         passed=sum(r["passed"] for r in records))
    return dict(method="Read-only comparison against 18 Dec baseline. Full inventory differs by one new receipt.",
                original_sha256=hashlib.sha256(original).hexdigest(), original_unchanged=shared["hashed"],
                current=total, additional_file=HARBOR, additional_sha256=SHA,
                bytes_added=len(raw), harbor_excluded_from_scores=roles)


if __name__=="__main__":
    print(json.dumps(check(),indent=2))
