"""Build the arXiv submission package from paper/latex/ (draft.md stays the source of truth).

    python tools/make_arxiv_package.py            # writes paper/arxiv/src/ and paper/arxiv/arxiv_submission.tar.gz

arXiv publishes the source, so full-line LaTeX comments (the internal provenance notes) are dropped; figure paths are
made local (figures/...); the author block gets visible placeholders for affiliation and e-mail.  The .bbl must be
added by running pdflatex + bibtex once (tools/arxiv_build_check.sh does this in a TeX Live container) so arXiv
does not depend on its own BibTeX run.
"""
from __future__ import annotations

import os
import re
import shutil
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "paper", "latex")
OUT = os.path.join(ROOT, "paper", "arxiv", "src")


def main() -> None:
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "figures"))
    tex = open(os.path.join(SRC, "main.tex"), encoding="utf-8").read()
    tex = "\n".join(l for l in tex.split("\n") if not re.match(r"^\s*%", l))
    tex = tex.replace("{../figures/", "{figures/")
    tex = tex.replace(r"\author{Arush Badhe}",
                      r"\author{Arush Badhe\\[2pt] {\small \textbf{[AFFILIATION -- fill in before submitting]}}\\ {\small \texttt{[EMAIL -- fill in]}}}")
    assert "[AFFILIATION" in tex, "author line not found"
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figures/([^}]+)\}", tex)
    for f in figs:
        shutil.copy(os.path.join(ROOT, "paper", "figures", f), os.path.join(OUT, "figures", f))
    open(os.path.join(OUT, "main.tex"), "w", encoding="utf-8").write(tex.lstrip("\n"))
    shutil.copy(os.path.join(SRC, "references.bib"), os.path.join(OUT, "references.bib"))
    bbl = os.path.join(OUT, "main.bbl")
    print("figures:", figs)
    print("wrote", OUT, "(main.bbl present)" if os.path.exists(bbl) else "(no main.bbl yet: run tools/arxiv_build_check.sh)")


def tarball() -> str:
    path = os.path.join(ROOT, "paper", "arxiv", "arxiv_submission.tar.gz")
    with tarfile.open(path, "w:gz") as t:
        for name in ("main.tex", "main.bbl", "references.bib"):
            t.add(os.path.join(OUT, name), arcname=name)
        t.add(os.path.join(OUT, "figures"), arcname="figures")
    return path


if __name__ == "__main__":
    import sys
    if "--tar" in sys.argv:
        print("wrote", tarball())
    else:
        main()
