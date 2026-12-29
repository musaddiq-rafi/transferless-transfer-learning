"""
Generate paper.md from main.tex, so the two versions cannot drift apart. Needs pandoc.

  tectonic --keep-intermediates main.tex   # writes main.aux, which holds the reference numbers
  python build_markdown.py
"""

import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))


def read(name: str) -> str:
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read()


tex = read("main.tex")
refs = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", read("main.aux")))
bib = {key: (names.replace("~", " ").replace(r"\&", "&"), year)
       for names, year, key in re.findall(r"\\bibitem\[(.+?)\((\d{4})\)\]\{(\w+)\}", tex)}


def cite(m: re.Match) -> str:
    kind, prefix, keys = m[1], m[2] or "", m[3].split(",")
    if kind == "citet":
        return ", ".join("%s (%s)" % bib[k] for k in keys).replace("&", r"\&")
    return "(" + (prefix + " " if prefix else "") + "; ".join("%s, %s" % bib[k] for k in keys).replace("&", r"\&") + ")"


def braced(s: str, start: int) -> str:
    """Text of the {...} group that opens at s[start]."""
    depth = 0
    for i in range(start, len(s)):
        depth += (s[i] == "{") - (s[i] == "}")
        if depth == 0:
            return s[start + 1:i]
    raise ValueError("unbalanced braces")


def flatten_float(m: re.Match) -> str:
    kind, body = m[1], m[2]
    caption = braced(body, body.index(r"\caption{") + len(r"\caption"))
    number = refs[re.search(r"\\label\{([^}]+)\}", body)[1]]
    if kind == "figure":
        path = re.search(r"\{(figures/[^}]+)\.pdf\}", body)[1]
        content = r"\includegraphics{%s.png}" % path
    else:
        content = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", body, re.S)[0]
        # Markdown tables have one header row and no spanning cells.
        content = re.sub(r"\\cmidrule\(lr\)\{[^}]*\}|\\addlinespace", "", content)
        content = re.sub(r"\\multicolumn\{(\d)\}\{l\}\{(.*?)\} \\\\", lambda c: c[2] + " &" * (int(c[1]) - 1) + r" \\", content)
        for old, new in HEADERS.items():
            content = content.replace(old, new)
        content = content.replace(r"\midrule", "\0", 1).replace(r"\midrule", "").replace("\0", r"\midrule")
    return "\n\n%s\n\n\\textbf{%s %s.} %s\n\n" % (content, kind.capitalize(), number, caption)


HEADERS = {
    " & \\multicolumn{2}{c}{SST-2 ($n=800$)} & \\multicolumn{2}{c}{AG-News ($n=1000$)} \\\\\n\nMethod & GPT-2 & Pythia-160M & GPT-2 & Pythia-160M":
        "Method & SST-2, GPT-2 & SST-2, Pythia-160M & AG-News, GPT-2 & AG-News, Pythia-160M",
    " & \\multicolumn{4}{c}{AG-News ($n=1000$)} & \\multicolumn{4}{c}{SST-2 ($n=800$)} \\\\\n\nMethod & Acc (\\%) & $\\Delta$PPL & Adv KL & Agree (\\%) & Acc (\\%) & $\\Delta$PPL & Adv KL & Agree (\\%)":
        "Method & AG-N Acc (\\%) & AG-N $\\Delta$PPL & AG-N KL & AG-N Agree (\\%) & SST-2 Acc (\\%) & SST-2 $\\Delta$PPL & SST-2 KL & SST-2 Agree (\\%)",
    " & Canon. & \\multicolumn{2}{c}{Unseen paraphrases (6)} & \\multicolumn{2}{c}{Perplexity} & \\multicolumn{3}{c}{Colon-ended prompts} \\\\\n\nModel / Gate & T1 (\\%) & K-way (\\%) & T1 (Col / NoCol) & Code & WT2 & KL & Agree (\\%) & FT":
        "Model / Gate & Canon. T1 (\\%) & Unseen K-way (\\%) & Unseen T1 (Col / NoCol) & Code PPL & WT2 PPL & Colon KL & Agree (\\%) & FT",
    " & No & No runtime & Same & Across & No recipient & Stack and \\\\\nApproach & gradients & hooks & shape & architectures & labels & remove":
        "Approach & No gradients & No runtime hooks & Same shape & Across architectures & No recipient labels & Stack and remove",
}

head, body = tex.split(r"\begin{abstract}")
body = r"\section*{Abstract}" + body.replace(r"\end{abstract}", "")
body, bib_and_after = body.split(r"\begin{thebibliography}{99}")
bib_text, after_bib = bib_and_after.split(r"\end{thebibliography}")
after_bib = after_bib.replace(r"\end{document}", "")
entries = re.split(r"\\bibitem\[.*?\]\{\w+\}", bib_text)[1:]
body += r"\section*{References}\begin{itemize}" + "".join(r"\item " + e for e in entries) + r"\end{itemize}" + after_bib

body = re.sub(r"\\(citet|citep)(?:\[([^\]]*)\]\[\])?\{([^}]+)\}", cite, body)
body = re.sub(r"\\begin\{(figure|table)\}\[[^\]]*\](.*?)\\end\{\1\}", flatten_float, body, flags=re.S)
body = re.sub(r"\\ref\{([^}]+)\}", lambda m: refs[m[1]], body)
body = re.sub(r"\\bm\{([A-Za-z])\}", r"\\mathbf{\1}", body).replace(r"\bm{", r"\boldsymbol{")
body = body.replace("$+$", "+").replace("$-$", "−").replace(r"\cmark", "✓").replace(r"\xmark", "✗").replace(r">{\raggedright\arraybackslash}p{5.4cm}", "l")
section = [0, 0]
in_appendix = [False]


def number_heading(m: re.Match) -> str:
    if m[0] == r"\appendix":
        in_appendix[0] = True
        section[0], section[1] = 0, 0
        return ""
    if m[1]:
        section[1] += 1
    else:
        section[0], section[1] = section[0] + 1, 0
    if in_appendix[0]:
        ltr = chr(ord("A") + section[0] - 1)
        prefix = f"{ltr}.{section[1]}" if m[1] else f"Appendix {ltr}."
    else:
        prefix = "%d.%d" % tuple(section) if m[1] else "%d." % section[0]
    return r"\%ssection{%s " % (m[1], prefix)


body = re.sub(r"\\appendix|\\(sub|)section\{", number_heading, body)

out = subprocess.run(["pandoc", "-f", "latex", "-t", "gfm+tex_math_dollars", "--wrap=none", "--shift-heading-level-by=1"],
                     input=r"\begin{document}" + body + r"\end{document}", capture_output=True, text=True, encoding="utf-8", check=True).stdout
title = re.search(r"\\title\{\\textbf\{(.+?)\}\}", head)[1]
authors = ", ".join(re.findall(r"\\textbf\{([^}]+)\} \\\\", head))
with open(os.path.join(HERE, "paper.md"), "w", encoding="utf-8", newline="\n") as f:
    f.write(f"<!-- Generated from main.tex by build_markdown.py. Do not edit. -->\n\n# {title}\n\n{authors} · December 2026\n\n{out}")
