"""site_assemble.py -- the GitHub Pages site: the OpenSG documentation at the root, the earlier website pages and the
OpenSG 1.0 documentation from the gh-pages branch beside it.

site:  the Sphinx html build of docs/, assembled in place (path)
old:   a checkout of the gh-pages branch, read only (path)
"""
import os
import shutil
import struct
import sys

assert struct.calcsize("P") == 8

ASSETS = {"_static": "_static_site", "_images": "_images_site"}   # old asset folders, renamed beside the new ones
KEEP_ASSETS = ("OpenSG_v1_0",)                                    # trees with their own asset folders, not rewritten
REDIRECT = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>OpenSG</title>
<meta http-equiv="refresh" content="0; url={url}"><link rel="canonical" href="{url}"></head>
<body><p>The OpenSG documentation moved to <a href="{url}">{url}</a>.</p></body></html>
"""


def html_files(root):
    for d, _, files in os.walk(root):
        for f in files:
            if f.endswith(".html"):
                yield os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/")


def redirects(site):
    """OpenSG_v2_0/<page> points to <page>: the earlier address of every page keeps working."""
    pages = list(html_files(site))
    for rel in pages:
        depth = rel.count("/") + 1
        out = os.path.join(site, "OpenSG_v2_0", rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        open(out, "w").write(REDIRECT.format(url="../" * depth + rel))
    return len(pages)


def merge_old(site, old):
    """Copy every file of the old site that the new site does not have, its asset folders renamed, and point the
    copied pages (outside KEEP_ASSETS) at the renamed folders."""
    copied, rewritten = 0, 0
    for d, dirs, files in os.walk(old):
        dirs[:] = [x for x in dirs if x != ".git"]
        rel_dir = os.path.relpath(d, old).replace(os.sep, "/")
        rel_dir = "" if rel_dir == "." else rel_dir
        top = rel_dir.split("/")[0]
        for f in files:
            rel = (rel_dir + "/" + f) if rel_dir else f
            dest_rel = (ASSETS[top] + rel[len(top):]) if top in ASSETS else rel
            dest = os.path.join(site, dest_rel)
            if os.path.exists(dest):
                continue                                          # the new documentation wins
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copy2(os.path.join(d, f), dest)
            copied += 1
            if f.endswith(".html") and top not in KEEP_ASSETS and top not in ASSETS:
                text = open(dest, encoding="utf-8").read()
                new = text
                for a, b in ASSETS.items():
                    new = new.replace(a + "/", b + "/")
                if new != text:
                    open(dest, "w", encoding="utf-8").write(new)
                    rewritten += 1
    return copied, rewritten


def main(argv):
    site, old = argv[1], argv[2]
    n = redirects(site)
    copied, rewritten = merge_old(site, old)
    open(os.path.join(site, ".nojekyll"), "w").close()
    print("redirect pages %d, old files copied %d, old pages pointed at %s: %d"
          % (n, copied, " ".join(ASSETS.values()), rewritten))


if __name__ == "__main__":
    main(sys.argv)
