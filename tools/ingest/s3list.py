"""List a prefix of the public open-data bucket anonymously (S3 ListObjectsV2): key, size and ETag per line (tab separated)."""
import sys, urllib.request, urllib.parse, xml.etree.ElementTree as ET

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
prefix, out = sys.argv[1], sys.argv[2]
tok, n, tot = None, 0, 0
with open(out + ".part", "w") as f:
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if tok:
            q["continuation-token"] = tok
        r = ET.fromstring(urllib.request.urlopen(BUCKET + "/?" + urllib.parse.urlencode(q), timeout=60).read())
        for c in r.iter(NS + "Contents"):
            k, s, e = c.find(NS + "Key").text, int(c.find(NS + "Size").text), c.find(NS + "ETag").text.strip('"')
            f.write(f"{k}\t{s}\t{e}\n")
            n, tot = n + 1, tot + s
        t = r.find(NS + "NextContinuationToken")
        if t is None:
            break
        tok = t.text
import os
os.rename(out + ".part", out)
print(f"s3list: {n} objects, {tot / 1e9:.1f} GB")
