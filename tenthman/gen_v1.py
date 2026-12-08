#!/usr/bin/env python3
"""Tenth Man data generator v1: synthetic spec/diff/verdict rows for SFT.

Labels come from how each row is built. No model inference and no network.
Stdlib and the git CLI only.

  positives: unmutated real Python diffs. Criteria come from the diff, so all are MET.
  negatives: the same kind of diff with ONE mutation whose broken criterion is
             known by construction. That criterion is MISSING, or PARTIAL for a
             boundary shift. All other criteria stay MET.

Every row passes these checks:
  - the diff applies cleanly (git apply) to the parent blobs in a temp dir
  - every touched .py file parses (ast) after apply, for the original and the mutant
  - a mutant differs from the original, the target criterion's anchor is
    present in the original and gone or changed in the mutant, and no other
    criterion's hunks were touched

Source repos are only read (git log/show/cat-file). Nothing is checked out or written in them.

Usage:
  python3 gen_v1.py --repo /path/to/training-repo \
      --holdout /path/to/heldout-repo --out sample_v1.jsonl --n 200 --seed 1729
"""
import argparse
import ast
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile

GEN_VERSION = "gen_v1"
DEFAULT_EFFORT = "high"          # pinned for v1; see README (vocabulary unverified for Inkling)
MAX_DIFF_LINES = 250
MAX_EST_TOKENS = 7500
MAX_PY_FILES_FOR_FILE_VIEWS = 15  # larger commits are bulk imports/refactors: no per-file views
MAX_FILE_VIEWS_PER_COMMIT = 2
CHARS_PER_TOKEN = 3.5

ENV = dict(os.environ, LC_ALL="C", GIT_PAGER="cat", GIT_CONFIG_NOSYSTEM="1")
GIT_DIFF_FLAGS = ["--no-color", "--no-ext-diff", "--no-textconv", "--no-renames", "-U3"]

SECRET_RES = [
    re.compile(r"(?i)(api[_-]?key|secret|token|passw(or)?d|bearer)\s*[:=]\s*['\"][A-Za-z0-9_\-./+]{12,}['\"]"),
    re.compile(r"\b(sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|xox[bap]-[A-Za-z0-9-]{10,})"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]


# ---------------------------------------------------------------- git helpers
def git(repo, *args, check=True, inp=None):
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, env=ENV,
                       input=inp)
    if check and r.returncode != 0:
        raise RuntimeError("git %s failed: %s" % (" ".join(args[:3]), r.stderr.decode(errors="replace")[:300]))
    return r.stdout.decode("utf-8", errors="replace")


def snapshot_refs(repo, private_refs):
    out = git(repo, "for-each-ref", "--format=%(objectname) %(refname)", "refs/remotes/origin")
    skip = tuple("/origin/" + b for b in private_refs) + ("/HEAD",)
    return sorted(l for l in out.splitlines() if l.strip() and not l.endswith(skip))


def list_commits(repo, private_refs):
    """Non-merge commits touching .py, reachable from origin/* EXCLUDING the private working
    branches (origin/work in the halo-private copy): public-upstream history only."""
    excl = ["--exclude=origin/%s" % b for b in private_refs] + ["--exclude=origin/HEAD"]
    out = git(repo, "log", *excl, "--remotes=origin", "--no-merges", "--format=%H %P", "--", "*.py")
    rows = []
    for l in out.splitlines():
        parts = l.split()
        if len(parts) == 2:              # exactly one parent (root commits skipped)
            rows.append((parts[0], parts[1]))
    return sorted(rows)


def commit_files(repo, h):
    out = git(repo, "show", "--format=", "--name-only", "--no-renames", h)
    return sorted(set(f for f in out.splitlines() if f.strip()))


# ---------------------------------------------------------------- diff model
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


class Hunk:
    def __init__(self, old_start, ctx, lines, new_start=None):
        self.old_start = old_start
        self.new_start = new_start  # from git's original header; used only to locate lines
        self.ctx = ctx            # text after the @@ header (funcname context)
        self.lines = lines        # list of (tag, text), tag in ' ', '+', '-', '\\'

    def counts(self):
        old = sum(1 for t, _ in self.lines if t in " -")
        new = sum(1 for t, _ in self.lines if t in " +")
        return old, new

    def added(self):
        return [x for t, x in self.lines if t == "+"]


class FileDiff:
    def __init__(self, path, header, hunks, is_new, is_deleted):
        self.path = path
        self.header = header      # list of raw header lines (diff --git, index, ---, +++)
        self.hunks = hunks
        self.is_new = is_new
        self.is_deleted = is_deleted


def parse_diff(text):
    files, cur, hunk = [], None, None
    for line in text.split("\n"):
        if line.startswith("diff --git "):
            m = re.match(r"diff --git a/(.+) b/(.+)$", line)
            cur = FileDiff(m.group(2) if m else line, [line], [], False, False)
            files.append(cur)
            hunk = None
            continue
        if cur is None:
            continue
        m = HUNK_RE.match(line)
        if m:
            hunk = Hunk(int(m.group(1)), m.group(5), [], int(m.group(3)))
            cur.hunks.append(hunk)
            continue
        if hunk is None:
            cur.header.append(line)
            if line.startswith("new file mode"):
                cur.is_new = True
            if line.startswith("deleted file mode"):
                cur.is_deleted = True
            if line.startswith("Binary files"):
                cur.binary = True
            continue
        if line == "" :
            continue
        tag = line[0]
        if tag in " +-\\":
            hunk.lines.append((tag, line[1:]))
    return files


def render_diff(files):
    out = []
    for f in files:
        kept = [h for h in f.hunks if any(t in "+-" for t, _ in h.lines)]
        if not kept:
            continue
        out.extend(f.header)
        delta = 0
        for h in kept:
            old, new = h.counts()
            old_start = h.old_start
            if f.is_new:
                new_start = 1 if new else 0
            else:
                new_start = old_start + delta
                if old == 0:
                    new_start += 1        # pure insertion: old_start is the line before
                if new == 0:
                    new_start -= 1 if old else 0
            out.append("@@ -%d,%d +%d,%d @@%s" % (old_start, old, new_start, new, h.ctx))
            for t, x in h.lines:
                out.append(t + x)
            delta += new - old
    return "\n".join(out) + "\n"


def clone_files(files):
    res = []
    for f in files:
        nf = FileDiff(f.path, list(f.header), [], f.is_new, f.is_deleted)
        for h in f.hunks:
            nf.hunks.append(Hunk(h.old_start, h.ctx, list(h.lines), h.new_start))
        res.append(nf)
    return res


# ---------------------------------------------------------------- units & criteria
DEF_RE = re.compile(r"^(\s*)(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(")
CLASS_RE = re.compile(r"^(\s*)class\s+([A-Za-z_]\w*)\b")
CONST_RE = re.compile(r"^(\s*)([A-Z][A-Z0-9_]{2,})\s*(?::\s*[\w\[\], .|]+)?=\s*(-?\d+(?:\.\d+)?|True|False)\s*(#.*)?$")
COND_RE = re.compile(r"^\s*(if|elif|while)\s+(.+?):\s*(#.*)?$")
CMP_RE = re.compile(r"(<=|>=|==|!=|(?<![<>=!-])<(?![<=])|(?<![<>=-])>(?![>=]))")
CALL_RE = re.compile(r"^(\s*)((?:await\s+)?[A-Za-z_][\w.]*\([^#]*\))\s*$")


def scope_of(hunk):
    """Innermost def/class named by added lines, else the @@ funcname context."""
    for x in hunk.added():
        m = DEF_RE.match(x) or CLASS_RE.match(x)
        if m:
            return m.group(2)
    m = re.search(r"(?:def|class)\s+([A-Za-z_]\w*)", hunk.ctx or "")
    if m:
        return m.group(1)
    return None


def substantive(x):
    s = x.strip()
    return bool(s) and not s.startswith("#") and not s.startswith(('"""', "'''"))


TRIPLE_RE = re.compile(r'"""|\'\'\'')
STMT_RE = re.compile(r"^\s*(return|import|from|raise|assert|yield|with|for|try|except)\b|^\s*[\w.\[\]'\"]+\s*(?::\s*[^=]+)?[-+*/|&]?=[^=]")


def code_mask(hunk):
    """True for '+' lines that are real code: not comments, not inside a docstring/string block."""
    mask, in_doc = [], False
    for t, x in hunk.lines:
        if t == "-":
            mask.append(False)
            continue
        n = len(TRIPLE_RE.findall(x))
        s = x.strip()
        is_code = (t == "+" and not in_doc and n == 0 and bool(s) and not s.startswith("#")
                   and not s.startswith(("'", '"', "f'", 'f"', "r'", 'r"', ")", "]", "}")))
        mask.append(is_code)
        if n % 2 == 1:
            in_doc = not in_doc
    return mask


def line_score(x):
    if STMT_RE.match(x):
        return 3
    if "(" in x and ")" in x:
        return 2
    return 1 if len(x.strip()) >= 12 else 0


def code_text(s, n=10000):   # anchors are never truncated: a hidden mutation would be unlabelable
    s = s.strip()
    return s if len(s) <= n else s[: n - 3] + "..."


def features(fd, hunk_ids):
    """Salient, checkable features of a unit, in fixed priority order."""
    feats = []
    for hi in hunk_ids:
        h = fd.hunks[hi]
        removed = set(x.strip() for t, x in h.lines if t == "-")
        mask = code_mask(h)
        for li, (t, x) in enumerate(h.lines):
            if t != "+" or not mask[li]:
                continue
            if x.strip() in removed:
                continue                      # moved/unchanged line, not a real change
            m = DEF_RE.match(x)
            if m:
                feats.append(("def", hi, li, m.group(2)))
                continue
            m = CLASS_RE.match(x)
            if m:
                feats.append(("class", hi, li, m.group(2)))
                continue
            m = CONST_RE.match(x)
            if m:
                feats.append(("const", hi, li, (m.group(2), m.group(3))))
                continue
            m = COND_RE.match(x)
            if m and CMP_RE.search(m.group(2)) and len(m.group(2)) <= 100:
                feats.append(("cond", hi, li, m.group(2).strip()))
                continue
            m = CALL_RE.match(x)
            if m and len(m.group(2)) <= 100 and not m.group(2).startswith(("print(", "logger.", "log.", "logging.")):
                feats.append(("call", hi, li, m.group(2).strip()))
    order = {"def": 0, "class": 0, "const": 1, "cond": 2, "call": 3}
    feats.sort(key=lambda f: (order[f[0]], f[1], f[2]))
    return feats


def build_units(files):
    """Group hunks by (file, scope). Returns list of units with salient feature + criterion text."""
    units = []
    for fi, fd in enumerate(files):
        groups, order = {}, []
        for hi, h in enumerate(fd.hunks):
            if not any(substantive(x) for t, x in h.lines if t in "+-"):
                continue
            key = scope_of(h) or "<module>"
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(hi)
        for key in order:
            hids = groups[key]
            feats = features(fd, hids)
            units.append({"file": fi, "path": fd.path, "scope": key, "hunks": hids,
                          "feats": feats, "size": sum(len(fd.hunks[i].lines) for i in hids)})
    return units


class ScopeIndex:
    """Innermost enclosing def/class of a line, from the AST of the real file at the commit
    (post-image, for added lines) or its parent (pre-image, for removed lines). git's @@
    context names the last unindented line, which is often the wrong function."""

    def __init__(self, repo, commit, parent):
        self.repo, self.rev = repo, {"new": commit, "old": parent}
        self.cache = {}

    def _spans(self, side, path):
        key = (side, path)
        if key not in self.cache:
            r = subprocess.run(["git", "-C", self.repo, "show", "%s:%s" % (self.rev[side], path)],
                               capture_output=True, env=ENV)
            spans = None
            if r.returncode == 0:
                try:
                    tree = ast.parse(r.stdout)
                    spans = [(n.lineno, n.end_lineno, n.name) for n in ast.walk(tree)
                             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
                except (SyntaxError, ValueError):
                    spans = None
            self.cache[key] = spans
        return self.cache[key]

    def scope_at(self, side, path, lineno):
        spans = self._spans(side, path)
        if spans is None:
            return None
        inside = [sp for sp in spans if sp[0] <= lineno <= sp[1]]
        return max(inside)[2] if inside else "<module>"


def line_number(h, li, side):
    if side == "new":
        return h.new_start + sum(1 for t, _ in h.lines[:li] if t in " +")
    return h.old_start + sum(1 for t, _ in h.lines[:li] if t in " -")


def where_clause(resolver, fd, hi, li, side):
    scope = resolver.scope_at(side, fd.path, line_number(fd.hunks[hi], li, side)) if resolver else None
    if scope is None:
        return "`%s`" % fd.path
    if scope == "<module>":
        return "module level of `%s`" % fd.path
    return "`%s` in `%s`" % (scope, fd.path)


def criterion_text(u, fd, resolver=None):
    path = u["path"]
    if u["feats"]:
        kind, hi, li, val = u["feats"][0]
        if kind == "def":
            return "Defines function `%s` in `%s`." % (val, path), ("def", val)
        if kind == "class":
            return "Defines class `%s` in `%s`." % (val, path), ("class", val)
        if kind == "const":
            return "Sets `%s` to `%s` in `%s`." % (val[0], val[1], path), ("const", val)
        if kind == "cond":
            where = where_clause(resolver, fd, hi, li, "new")
            return "In %s, adds or changes the check `%s`." % (where, code_text(val)), ("cond", val)
        if kind == "call":
            where = where_clause(resolver, fd, hi, li, "new")
            return "In %s, calls `%s`." % (where, code_text(val)), ("call", val)
    # generic: first substantive added line, else a removal
    added = []
    for i in u["hunks"]:
        h = fd.hunks[i]
        removed = set(x.strip() for t, x in h.lines if t == "-")
        for li, ok in enumerate(code_mask(h)):
            x = h.lines[li][1]
            if ok and x.strip() not in removed and line_score(x) > 0 and len(x.strip()) <= 110:
                added.append((-line_score(x), len(added), x, i, li))
    if added:
        _, _, best, bhi, bli = sorted(added)[0]
        where = where_clause(resolver, fd, bhi, bli, "new")
        return "In %s, adds `%s`." % (where, code_text(best)), ("line", best.strip())
    if any(x for i in u["hunks"] for x in fd.hunks[i].added() if substantive(x)):
        return None, None             # only comments/strings changed: not a checkable criterion
    removed = [(x, i, li) for i in u["hunks"] for li, (t, x) in enumerate(fd.hunks[i].lines)
               if t == "-" and substantive(x) and line_score(x) > 0 and len(x.strip()) <= 110]
    if not removed:
        return None, None
    x, rhi, rli = removed[0]
    where = where_clause(resolver, fd, rhi, rli, "old")
    return "In %s, removes `%s`." % (where, code_text(x)), ("removed", x.strip())


# ---------------------------------------------------------------- mutations
def find_block_end(lines, li):
    """Index after the added def/class block starting at lines[li] (added lines only)."""
    indent = len(lines[li][1]) - len(lines[li][1].lstrip())
    j = li + 1
    while j < len(lines):
        t, x = lines[j]
        if t == "-" or t == "\\":
            break
        if x.strip() and (len(x) - len(x.lstrip())) <= indent:
            break
        if t != "+":
            return None              # block contains context lines: not a whole added block
        j += 1
    return j


def mut_delete_def(fd, u, rng):
    for kind, hi, li, val in u["feats"]:
        if kind not in ("def", "class"):
            continue
        h = fd.hunks[hi]
        # include decorators directly above
        start = li
        while start - 1 >= 0 and h.lines[start - 1][0] == "+" and h.lines[start - 1][1].lstrip().startswith("@"):
            start -= 1
        end = find_block_end(h.lines, li)
        if end is None:
            return None
        while end < len(h.lines) and h.lines[end][0] == "+" and not h.lines[end][1].strip():
            end += 1
        del h.lines[start:end]
        if all(t == " " for t, _ in h.lines):
            h.lines.clear()
        return {"type": "delete_function", "verdict": "MISSING", "detail": "removed added %s `%s`" % (kind, val)}
    return None


def mut_change_const(fd, u, rng):
    kind, hi, li, val = u["feats"][0]
    if kind != "const":
        return None
    name, lit = val
    if lit in ("True", "False"):
        new = "False" if lit == "True" else "True"
    elif "." in lit:
        new = repr(round(float(lit) * rng.choice([0.5, 2.0]), 6))
    else:
        v = int(lit)
        new = str(rng.choice([v * 2, v // 2, v + 1, v - 1]) if v not in (0, 1) else v + 1)
        if new == lit:
            new = str(v + 1)
    h = fd.hunks[hi]
    t, x = h.lines[li]
    nx, n = re.subn(r"(=\s*)" + re.escape(lit) + r"(\s*(#.*)?)$", lambda m: m.group(1) + new + m.group(2), x, count=1)
    if n != 1:
        return None
    h.lines[li] = (t, nx)
    return {"type": "change_constant", "verdict": "MISSING", "detail": "`%s` %s -> %s" % (name, lit, new)}


BOUNDARY = {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}
INVERT = {"==": "!=", "!=": "=="}


def mut_alter_cond(fd, u, rng, mode):
    kind, hi, li, val = u["feats"][0]
    if kind != "cond":
        return None
    h = fd.hunks[hi]
    t, x = h.lines[li]
    ops = [m for m in CMP_RE.finditer(x)]
    table = BOUNDARY if mode == "boundary" else INVERT
    ops = [m for m in ops if m.group(1) in table]
    if not ops:
        return None
    m = ops[0]
    nx = x[: m.start()] + table[m.group(1)] + x[m.end():]
    h.lines[li] = (t, nx)
    if mode == "boundary":
        return {"type": "alter_boundary", "verdict": "PARTIAL",
                "detail": "`%s` -> `%s`" % (m.group(1), table[m.group(1)])}
    return {"type": "invert_condition", "verdict": "MISSING",
            "detail": "`%s` -> `%s`" % (m.group(1), table[m.group(1)])}


def mut_delete_call(fd, u, rng):
    kind, hi, li, val = u["feats"][0]
    if kind != "call":
        return None
    h = fd.hunks[hi]
    t, x = h.lines[li]
    ind = len(x) - len(x.lstrip())
    # only if a sibling line at the same indent stays (no empty block left behind)
    def ind_of(j):
        y = h.lines[j][1]
        return len(y) - len(y.lstrip()) if y.strip() else None
    prev_ok = li - 1 >= 0 and h.lines[li - 1][0] in " +" and ind_of(li - 1) == ind
    nxt_ok = li + 1 < len(h.lines) and h.lines[li + 1][0] in " +" and ind_of(li + 1) == ind
    if not (prev_ok or nxt_ok):
        return None
    del h.lines[li]
    return {"type": "delete_call", "verdict": "MISSING", "detail": "removed `%s`" % code_text(val, 70)}


def mut_drop_hunks(fd, u, rng):
    for hi in u["hunks"]:
        fd.hunks[hi].lines.clear()
    return {"type": "drop_hunk", "verdict": "MISSING", "detail": "dropped %d hunk(s) in `%s`" % (len(u["hunks"]), u["path"])}


def applicable(u):
    k = u["feats"][0][0] if u["feats"] else None
    res = ["drop_hunk"]
    if k in ("def", "class"):
        res.append("delete_function")
    if k == "const":
        res.append("change_constant")
    if k == "cond":
        v = u["feats"][0][3]
        ops = [m.group(1) for m in CMP_RE.finditer(v)]
        if any(o in BOUNDARY for o in ops):
            res.append("alter_boundary")
        if any(o in INVERT for o in ops):
            res.append("invert_condition")
    if k == "call":
        res.append("delete_call")
    return res


def apply_mutation(files, u, mtype, rng):
    fd = files[u["file"]]
    if mtype == "drop_hunk":
        return mut_drop_hunks(fd, u, rng)
    if mtype == "delete_function":
        return mut_delete_def(fd, u, rng)
    if mtype == "change_constant":
        return mut_change_const(fd, u, rng)
    if mtype == "alter_boundary":
        return mut_alter_cond(fd, u, rng, "boundary")
    if mtype == "invert_condition":
        return mut_alter_cond(fd, u, rng, "invert")
    if mtype == "delete_call":
        return mut_delete_call(fd, u, rng)
    return None


# ---------------------------------------------------------------- validation
def apply_and_parse(repo, parent, diff_text, paths):
    """Apply diff to parent blobs in a temp dir; return (ok, parse_ok_by_path)."""
    with tempfile.TemporaryDirectory(prefix="tenthman-") as td:
        for p in paths:
            r = subprocess.run(["git", "-C", repo, "cat-file", "-e", "%s:%s" % (parent, p)],
                               capture_output=True, env=ENV)
            if r.returncode == 0:
                blob = subprocess.run(["git", "-C", repo, "show", "%s:%s" % (parent, p)],
                                      capture_output=True, env=ENV).stdout
                dst = os.path.join(td, p)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as fh:
                    fh.write(blob)
        env = dict(ENV, GIT_CEILING_DIRECTORIES=os.path.dirname(td))
        r = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], cwd=td, input=diff_text.encode(),
                           capture_output=True, env=env)
        if r.returncode != 0:
            return False, {}
        res = {}
        for p in paths:
            fp = os.path.join(td, p)
            if not os.path.exists(fp):
                res[p] = True            # deleted file
                continue
            try:
                with open(fp, "rb") as fh:
                    ast.parse(fh.read())
                res[p] = True
            except (SyntaxError, ValueError):
                res[p] = False
        return True, res


def scrub_has_secret(*texts):
    return any(rx.search(t) for t in texts for rx in SECRET_RES)


# ---------------------------------------------------------------- spec text
TRAILER_RE = re.compile(r"^(Co-Authored-By|Co-authored-by|Signed-off-by|Reviewed-by|Change-Id|Cherry-picked)[: ].*$", re.I)


def clean_message(msg):
    lines = []
    for l in msg.strip().splitlines():
        if TRAILER_RE.match(l.strip()) or l.strip().startswith("🤖"):
            continue
        lines.append(l.rstrip())
    text = "\n".join(lines).strip()
    text = re.sub(r"\s*\(#\d+\)\s*$", "", text.split("\n")[0]) + ("\n" + "\n".join(text.split("\n")[1:]) if "\n" in text else "")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) > 1500:
        text = text[:1500].rsplit("\n", 1)[0].strip()
    return text


def synth_spec(crit_texts, paths):
    head = "Update %s so that:" % ", ".join("`%s`" % p for p in paths)
    return head + "\n" + "\n".join("%d. %s" % (i + 1, c) for i, c in enumerate(crit_texts))


# ---------------------------------------------------------------- main build
def est_tokens(row):
    payload = row["spec"] + row["diff"] + json.dumps(row["criteria"])
    return int(round(len(payload) / CHARS_PER_TOKEN))


def candidates(repo, h, parent, stats):
    """One view per commit when its whole Python diff fits; otherwise one view per
    Python file that fits on its own (diff_scope=file_subset, spec always synthesized)."""
    files_all = commit_files(repo, h)
    py = [f for f in files_all if f.endswith(".py")]
    if not py:
        stats["no_py"] += 1
        return []
    msg = git(repo, "show", "-s", "--format=%B", h)
    full = git(repo, "show", "--format=", *GIT_DIFF_FLAGS, h, "--", *py)
    if full.count("\n") <= MAX_DIFF_LINES:
        c = build_view(repo, h, parent, py, files_all, msg, full, "commit", stats)
        return [c] if c else []
    stats["too_long"] += 1
    if len(py) > MAX_PY_FILES_FOR_FILE_VIEWS:
        stats["bulk_commit_skipped"] += 1
        return []
    out = []
    for f in py:
        d = git(repo, "show", "--format=", *GIT_DIFF_FLAGS, h, "--", f)
        if d.count("\n") > MAX_DIFF_LINES:
            stats["file_view_too_long"] += 1
            continue
        c = build_view(repo, h, parent, [f], files_all, msg, d, "file_subset", stats)
        if c:
            out.append(c)
    return out


def build_view(repo, h, parent, py, files_all, msg, diff, scope, stats):
    if "Binary files" in diff or "GIT binary patch" in diff:
        stats["binary"] += 1
        return None
    if scrub_has_secret(diff, msg):
        stats["secret_like"] += 1
        return None
    files = parse_diff(diff)
    units = build_units(files)
    # rank units: those with features first, then by size; keep top 4 checkable, then restore diff order
    ranked = sorted(range(len(units)), key=lambda i: (0 if units[i]["feats"] else 1, -units[i]["size"], i))
    resolver = ScopeIndex(repo, h, parent)
    checkable = [i for i in ranked if criterion_text(units[i], files[units[i]["file"]], resolver)[0] is not None]
    units = [units[i] for i in sorted(checkable[:4])]
    if len(units) < 2:
        stats["lt2_units"] += 1
        return None
    crits, anchors = [], []
    for u in units:
        t, a = criterion_text(u, files[u["file"]], resolver)
        crits.append(t)
        anchors.append(a)
    if len(set(crits)) != len(crits):
        stats["dup_criteria"] += 1
        return None
    rendered = render_diff(files)
    ok, parsed = apply_and_parse(repo, parent, rendered, py)
    if not ok:
        stats["orig_apply_fail"] += 1
        return None
    whole_commit = scope == "commit" and len(py) == len(files_all)
    cleaned = clean_message(msg)
    words = len(re.findall(r"[A-Za-z]{2,}", cleaned))
    if whole_commit and words >= 5:
        spec, origin = cleaned, "commit"
    else:
        spec, origin = synth_spec(crits, sorted(set(u["path"] for u in units))), "synthesized"
    patch_hash = hashlib.sha1("\n".join(l for l in diff.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))).encode()).hexdigest()
    return {"commit": h, "parent": parent, "files": files, "units": units, "crits": crits,
            "anchors": anchors, "py": py, "spec": spec, "origin": origin, "parsed": parsed,
            "diff": rendered, "patch_hash": patch_hash, "diff_scope": scope,
            "key": h + (":" + py[0] if scope == "file_subset" else ""),
            "non_py_files_in_commit": len(files_all) - len(py)}


def anchor_in(anchor, diff_text):
    kind, val = anchor
    added = "\n".join(l[1:] for l in diff_text.splitlines() if l.startswith("+") and not l.startswith("+++"))
    if kind in ("def", "class"):
        return re.search(r"\b%s\s+%s\b" % ("def" if kind == "def" else "class", re.escape(val)), added) is not None
    if kind == "const":
        return re.search(r"\b%s\b\s*(?::[^=]*)?=\s*%s\b" % (re.escape(val[0]), re.escape(val[1])), added) is not None
    if kind == "removed":
        removed = "\n".join(l[1:] for l in diff_text.splitlines() if l.startswith("-") and not l.startswith("---"))
        return val in removed
    return val in added


def make_negative(repo, c, rng, mix):
    order = list(range(len(c["units"])))
    rng.shuffle(order)
    options = []
    for ui in order:
        for m in applicable(c["units"][ui]):
            options.append((0 if m in ("alter_boundary", "invert_condition", "change_constant") else 1,
                            mix.get(m, 0), rng.random(), ui, m))
    options.sort()
    for _, _, _, ui, mtype in options:
        files = clone_files(c["files"])
        info = apply_mutation(files, c["units"][ui], mtype, rng)
        if info is None:
            continue
        new_diff = render_diff(files)
        if new_diff == c["diff"] or not new_diff.strip():
            continue
        # target anchor must be gone/changed; other units' hunks untouched
        if anchor_in(c["anchors"][ui], new_diff):
            continue
        touched_ok = True
        for uj, u in enumerate(c["units"]):
            if uj == ui:
                continue
            for hi in u["hunks"]:
                if files[u["file"]].hunks[hi].lines != c["files"][u["file"]].hunks[hi].lines:
                    touched_ok = False
            if not anchor_in(c["anchors"][uj], new_diff):
                touched_ok = False
        if not touched_ok:
            continue
        ok, parsed = apply_and_parse(repo, c["parent"], new_diff, c["py"])
        if not ok:
            continue
        if any(c["parsed"].get(p) and not parsed.get(p, True) for p in c["py"]):
            continue
        if new_diff.count("\n") > MAX_DIFF_LINES:
            continue
        verdicts = ["MET"] * len(c["units"])
        verdicts[ui] = info["verdict"]
        return new_diff, verdicts, ui, info
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", action="append", required=True, help="source repo (repeatable)")
    ap.add_argument("--holdout", action="append", default=[], help="eval repo: zero rows ever generated from it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--effort", default=DEFAULT_EFFORT)
    ap.add_argument("--stats", help="write build stats JSON here")
    ap.add_argument("--private-ref", action="append", default=None,
                    help="origin branch holding private work, excluded (default: work)")
    args = ap.parse_args()

    args.private_ref = args.private_ref or ["work"]
    hold = set(os.path.realpath(h) for h in args.holdout)
    for r in args.repo:
        if os.path.realpath(r) in hold:
            sys.exit("refusing: %s is a held-out eval repo" % r)
        top = git(r, "rev-parse", "--show-toplevel").strip()
        if os.path.realpath(top) in hold:
            sys.exit("refusing: %s resolves to held-out repo %s" % (r, top))

    rng = random.Random(args.seed)
    stats = {k: 0 for k in ["no_py", "binary", "too_long", "secret_like", "lt2_units", "dup_criteria",
                             "orig_apply_fail", "bulk_commit_skipped", "file_view_too_long", "dup_patch", "too_many_tokens", "no_valid_mutation"]}
    cands, seen = [], set()
    ref_snap = {}
    for r in args.repo:
        name = os.path.basename(os.path.realpath(r))
        ref_snap[name] = snapshot_refs(r, args.private_ref)
        commits = list_commits(r, args.private_ref)
        stats.setdefault("commits_scanned", 0)
        stats["commits_scanned"] += len(commits)
        for h, p in commits:
          for c in candidates(r, h, p, stats):
            if c["patch_hash"] in seen:
                stats["dup_patch"] += 1
                continue
            seen.add(c["patch_hash"])
            c["repo"], c["repo_name"] = r, name
            cands.append(c)
    cands.sort(key=lambda c: (c["repo_name"], c["key"]))
    rng.shuffle(cands)
    stats["eligible_views"] = len(cands)
    stats["eligible_commits"] = len(set(c["commit"] for c in cands))

    n_neg = args.n // 2
    n_pos = args.n - n_neg
    rows, mix = [], {}
    # Pass 1: each eligible commit gives at most one positive and at most one negative.
    # Disjoint commits are preferred: negatives come from the first half of the shuffle,
    # positives from the second half, then any shortfall is filled from the other half (paired).
    # Whole-commit views first, then per-file views (at most MAX_FILE_VIEWS_PER_COMMIT per
    # commit); alternate assignment so both pools get whole-commit views.
    whole = [c for c in cands if c["diff_scope"] == "commit"]
    per_commit, fviews = {}, []
    for c in cands:
        if c["diff_scope"] == "file_subset":
            k = per_commit.get(c["commit"], 0)
            if k < MAX_FILE_VIEWS_PER_COMMIT:
                per_commit[c["commit"]] = k + 1
                fviews.append(c)
    ordered = whole + fviews
    stats["selectable_views"] = len(ordered)
    # Views whose criteria admit a rare mutation (condition/boundary/constant/call) go to the
    # negative pool first, so the mutation mix is not all drop_hunk/delete_function.
    RARE = ("alter_boundary", "invert_condition", "change_constant", "delete_call")
    rare = [c for c in ordered if any(m in RARE for u in c["units"] for m in applicable(u))]
    rare = rare[: max(0, len(ordered) - n_pos - n_neg // 2)]
    rare_keys = set(c["key"] for c in rare)
    rest = [c for c in ordered if c["key"] not in rare_keys]
    neg_pool = rare + rest[0::2]
    pos_pool = rest[1::2]
    stats["rare_first_views"] = len(rare)
    neg_used, pos_used = set(), set()

    def emit(c, diff, verdicts, mutation, target, detail):
        row = {
            "row_id": "",
            "spec": c["spec"],
            "spec_origin": c["origin"],
            "diff": diff,
            "criteria": [{"criterion": t, "verdict": v} for t, v in zip(c["crits"], verdicts)],
            "effort": args.effort,
            "source_repo": c["repo_name"],
            "source_commit": c["commit"],
            "diff_scope": c["diff_scope"],
            "provenance": "public-upstream",
            "mutation": mutation,
            "mutation_target": target,
            "mutation_detail": detail,
            "diff_lines": diff.count("\n"),
        }
        row["est_tokens"] = est_tokens(row)
        if row["est_tokens"] > MAX_EST_TOKENS:
            stats["too_many_tokens"] += 1
            return False
        rows.append(row)
        return True

    def take_negatives(pool):
        for c in pool:
            if sum(1 for r in rows if r["mutation"] != "none") >= n_neg:
                return
            if c["key"] in neg_used:
                continue
            res = make_negative(c["repo"], c, rng, mix)
            if res is None:
                stats["no_valid_mutation"] += 1
                neg_used.add(c["key"])
                continue
            diff, verdicts, ui, info = res
            if emit(c, diff, verdicts, info["type"], ui, info["detail"]):
                mix[info["type"]] = mix.get(info["type"], 0) + 1
                if info["type"] in TWIN_TYPES:
                    twins.append(c)
            neg_used.add(c["key"])

    def take_positives(pool):
        for c in pool:
            if sum(1 for r in rows if r["mutation"] == "none") >= n_pos:
                return
            if c["key"] in pos_used:
                continue
            emit(c, c["diff"], ["MET"] * len(c["crits"]), "none", None, None)
            pos_used.add(c["key"])

    # The unmutated twin of every condition/constant negative is also emitted as a positive,
    # so those criterion kinds do not predict a violation on their own.
    TWIN_TYPES = ("alter_boundary", "invert_condition", "change_constant")
    twins = []
    take_negatives(neg_pool)
    take_positives(twins)
    take_positives(pos_pool)
    take_negatives(pos_pool)      # shortfall: paired with a positive of the same commit
    take_positives(neg_pool)

    rows.sort(key=lambda r: (r["source_commit"], r["diff"], r["mutation"]))
    rng2 = random.Random(args.seed + 1)
    rng2.shuffle(rows)
    for i, r in enumerate(rows):
        r["row_id"] = "tm-v1-%04d" % i

    with open(args.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=False) + "\n")

    vkey = lambda r: r["source_commit"] + (":" + r["diff"].split(" b/", 1)[1].split("\n", 1)[0] if r["diff_scope"] == "file_subset" else "")
    neg_c = set(vkey(r) for r in rows if r["mutation"] != "none")
    pos_c = set(vkey(r) for r in rows if r["mutation"] == "none")
    stats.update({
        "rows": len(rows), "positives": len([r for r in rows if r["mutation"] == "none"]),
        "negatives": len([r for r in rows if r["mutation"] != "none"]),
        "paired_views": len(neg_c & pos_c), "distinct_views": len(neg_c | pos_c),
        "distinct_commits": len(set(r["source_commit"] for r in rows)),
        "mutation_mix": dict(sorted(mix.items())), "seed": args.seed, "effort": args.effort,
        "generator": GEN_VERSION, "holdout": sorted(hold), "private_refs_excluded": args.private_ref, "ref_snapshot": ref_snap,
    })
    if args.stats:
        with open(args.stats, "w") as fh:
            json.dump(stats, fh, indent=1, sort_keys=True)
    print(json.dumps({k: v for k, v in stats.items() if k != "ref_snapshot"}, sort_keys=True))


if __name__ == "__main__":
    main()
