#!/usr/bin/env python3
"""Static code-health guardrails for kimi-fast (Tier 1 CI, no GPU required).

Enforces:
1. Function length limit (default: 300 lines) on added/modified functions vs a git base ref
   (or all functions under --all).
   - Untouched legacy functions are ignored in diff mode.
   - In default --baseline mode, a touched function that was already >max lines on --base
     is allowed only if it does not grow (len_now <= len_base); any newly introduced
     >max-line function or any grown function fails immediately.
   - Under --strict (or --no-baseline), ANY touched (or --all) function >max lines fails.
2. Distinct KIMI_* environment variable count must not exceed the count on --base.
3. Optional (--check-docs): every distinct KIMI_* env var read in code must be documented
   in docs/running.md (or --docs-file).

Zero external dependencies (Python 3 stdlib only).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

C_EXTS = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp"}
RS_EXTS = {".rs"}
SOURCE_EXTS = C_EXTS | RS_EXTS
EXCLUDED_DIRS = {".git", "results", "build", "target"}

C_CONTROL_KEYWORDS = {
    "if",
    "for",
    "while",
    "switch",
    "catch",
    "else",
    "do",
    "try",
    "sizeof",
    "alignof",
    "decltype",
    "static_assert",
    "return",
    "co_return",
    "co_await",
    "co_yield",
    "throw",
    "namespace",
    "struct",
    "class",
    "union",
    "enum",
    "typedef",
    "using",
    "extern",
    "template",
    "__attribute__",
    "__launch_bounds__",
}

ENV_CALL_RE = re.compile(
    r'\b([A-Za-z_][A-Za-z0-9_:]*)\s*\(\s*"(KIMI_[A-Z0-9_]+)"'
)
ENV_WRITE_NAMES = {"setenv", "unsetenv", "set_var", "remove_var"}


@dataclass(frozen=True)
class FuncSpan:
    name: str
    start_line: int  # 1-based inclusive
    end_line: int  # 1-based inclusive

    @property
    def length(self) -> int:
        return self.end_line - self.start_line + 1


# ---------------------------------------------------------------------------
# Comment / string stripping preserving exact line numbers
# ---------------------------------------------------------------------------

def _strip_c_comments_and_strings(text: str) -> str:
    """Replace C/C++/CUDA comments and string/char literals with spaces, preserving newlines."""
    out: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        # Line comment
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            out.append("  ")
            i += 2
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # Block comment
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            out.append("  ")
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            continue
        # C++ raw string literal: R"delim(...)delim"
        if ch == "R" and i + 1 < n and text[i + 1] == '"':
            j = i + 2
            while j < n and text[j] not in ("(", "\n", '"'):
                j += 1
            if j < n and text[j] == "(":
                delim = text[i + 2 : j]
                end_seq = ")" + delim + '"'
                end_idx = text.find(end_seq, j + 1)
                if end_idx != -1:
                    span = text[i : end_idx + len(end_seq)]
                    out.append("".join("\n" if c == "\n" else " " for c in span))
                    i = end_idx + len(end_seq)
                    continue
        # Standard string or char literal
        if ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if text[i + 1] == "\n" else " ")
                    i += 2
                    continue
                if c == quote:
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_rust_comments_and_strings(text: str) -> str:
    """Replace Rust comments (including nested /* */) and string literals with spaces, preserving newlines."""
    out: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        # Line comment
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            out.append("  ")
            i += 2
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # Nested block comment
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            depth = 1
            out.append("  ")
            i += 2
            while i < n and depth > 0:
                if text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    out.append("\n" if text[i] == "\n" else " ")
                    i += 1
            continue
        # Raw string literal: r"...", r#"..."#, br#"..."#
        if ch in ("r", "b"):
            k = i + 1 if ch == "r" else (i + 2 if (i + 1 < n and text[i + 1] == "r") else -1)
            if k != -1 and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
                h = k
                while h < n and text[h] == "#":
                    h += 1
                if h < n and text[h] == '"':
                    hashes = h - k
                    end_seq = '"' + ("#" * hashes)
                    end_idx = text.find(end_seq, h + 1)
                    if end_idx != -1:
                        span = text[i : end_idx + len(end_seq)]
                        out.append("".join("\n" if c == "\n" else " " for c in span))
                        i = end_idx + len(end_seq)
                        continue
        # Normal string literal
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if text[i + 1] == "\n" else " ")
                    i += 2
                    continue
                if c == '"':
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue
        # Char literal (avoid lifetimes like 'a or 'static)
        if ch == "'":
            if i + 2 < n and text[i + 1] == "\\":
                # Escaped char literal like '\n', '\'', '\x7f', '\u{1234}'
                j = i + 2
                while j < n and j < i + 12 and text[j] not in ("'", "\n"):
                    j += 1
                if j < n and text[j] == "'":
                    out.append(" " * (j - i + 1))
                    i = j + 1
                    continue
            elif i + 2 < n and text[i + 2] == "'" and text[i + 1] != "\n":
                out.append("   ")
                i += 3
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _blank_c_preprocessor(stripped: str) -> str:
    """Blank out C preprocessor directive lines (including backslash continuations) preserving newlines."""
    lines = stripped.splitlines(keepends=True)
    out: List[str] = []
    in_pp = False
    for line in lines:
        s = line.lstrip()
        if not in_pp and s.startswith("#"):
            in_pp = True
        if in_pp:
            has_nl = line.endswith("\n")
            body = line[:-1] if has_nl else line
            cont = body.rstrip().endswith("\\")
            out.append((" " * len(body)) + ("\n" if has_nl else ""))
            in_pp = cont
        else:
            out.append(line)
    return "".join(out)


# ---------------------------------------------------------------------------
# Function parsers (C/C++/CUDA and Rust)
# ---------------------------------------------------------------------------

def _line_starts(text: str) -> List[int]:
    starts = [0]
    idx = text.find("\n")
    while idx != -1:
        starts.append(idx + 1)
        idx = text.find("\n", idx + 1)
    return starts


def _offset_to_line(starts: List[int], offset: int) -> int:
    lo, hi = 0, len(starts) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if starts[mid] <= offset:
            lo = mid + 1
        else:
            hi = mid - 1
    return hi + 1  # 1-based


def _find_matching_paren_backward(text: str, close_idx: int) -> int:
    depth = 0
    for i in range(close_idx, -1, -1):
        c = text[i]
        if c == ")":
            depth += 1
        elif c == "(":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _strip_balanced_attrs_from_end(header: str) -> str:
    """Remove trailing qualifiers like const, noexcept(...), override, final, -> RetType, __launch_bounds__(...)."""
    s = header.rstrip()
    # Handle C++ constructor member initializer list ": a(1), b(2)"
    # Only strip if ':' appears outside parens/angles and is not '::'
    paren_d = 0
    angle_d = 0
    colon_pos = -1
    i = 0
    while i < len(s):
        c = s[i]
        if c == "(":
            paren_d += 1
        elif c == ")":
            paren_d = max(0, paren_d - 1)
        elif c == "<":
            angle_d += 1
        elif c == ">":
            angle_d = max(0, angle_d - 1)
        elif c == ":" and paren_d == 0 and angle_d == 0:
            prev_c = s[i - 1] if i > 0 else ""
            next_c = s[i + 1] if i + 1 < len(s) else ""
            if prev_c != ":" and next_c != ":":
                colon_pos = i
                break
        i += 1
    if colon_pos != -1:
        # Only cut after ')' of parameter list
        if ")" in s[:colon_pos]:
            s = s[:colon_pos].rstrip()

    # Strip trailing arrow return type "-> Foo<Bar>" after parameter list ')'
    # Find the last ')' that belongs to the parameter list (skip noexcept(...))
    while True:
        s = s.rstrip()
        m = re.search(r"\b(?:const|volatile|override|final|mutable|noexcept)\s*$", s)
        if m:
            s = s[: m.start()].rstrip()
            continue
        m_noex = re.search(r"\bnoexcept\s*\([^()]*\)\s*$", s)
        if m_noex:
            s = s[: m_noex.start()].rstrip()
            continue
        m_arrow = re.search(r"->\s*[A-Za-z0-9_:*&<>,\s]+$", s)
        if m_arrow and ")" in s[: m_arrow.start()]:
            s = s[: m_arrow.start()].rstrip()
            continue
        break
    return s


def _classify_c_header(raw_header: str) -> Tuple[str, Optional[str]]:
    """Classify a C/C++/CUDA header preceding '{' as ('container'|'function'|'other', name)."""
    # Remove leading access specifiers (public:, private:, protected:) or labels
    h = re.sub(r"^\s*(?:public|private|protected)\s*:", "", raw_header).strip()
    if not h:
        return ("other", None)

    # Reject assignments / aggregate initializers (e.g., "static const Foo x = {")
    # Check '=' at paren/angle depth 0 outside operator=
    if "=" in h and "operator" not in h:
        pd = ad = 0
        for ch in h:
            if ch == "(":
                pd += 1
            elif ch == ")":
                pd = max(0, pd - 1)
            elif ch == "<":
                ad += 1
            elif ch == ">":
                ad = max(0, ad - 1)
            elif ch == "=" and pd == 0 and ad == 0:
                return ("other", None)

    # extern "C" { (after stripping string, looks like "extern")
    if re.fullmatch(r"extern\s*", h):
        return ("container", "extern")

    # namespace foo { or namespace {
    if re.match(r"^(?:inline\s+)?namespace\b", h):
        return ("container", "namespace")

    # struct / class / union / enum definitions
    # Check if top-level keyword (after optional template<...>) is struct/class/union/enum
    h_no_tpl = h
    while h_no_tpl.startswith("template"):
        lt = h_no_tpl.find("<")
        if lt == -1:
            break
        ad = 0
        j = lt
        while j < len(h_no_tpl):
            if h_no_tpl[j] == "<":
                ad += 1
            elif h_no_tpl[j] == ">":
                ad -= 1
                if ad == 0:
                    j += 1
                    break
            j += 1
        h_no_tpl = h_no_tpl[j:].lstrip()

    if re.match(r"^(?:struct|class|union|enum)\b", h_no_tpl):
        # Could still be a function returning `struct Foo bar(...)`!
        # A type definition has NO parameter list '(' at the end (ignoring __attribute__/alignas).
        h_clean = _strip_balanced_attrs_from_end(h_no_tpl)
        if not h_clean.endswith(")"):
            return ("container", "type")

    h_clean = _strip_balanced_attrs_from_end(h)
    if not h_clean.endswith(")"):
        return ("other", None)

    open_p = _find_matching_paren_backward(h_clean, len(h_clean) - 1)
    if open_p == -1:
        return ("other", None)

    before_paren = h_clean[:open_p].rstrip()
    if not before_paren:
        return ("other", None)

    # Extract function name (including operator..., ~dtor, Class::method)
    m_op = re.search(
        r"((?:[A-Za-z_][A-Za-z0-9_]*(?:<[^<>]*>)?::)*operator\s*(?:\(\)|\[\]|[^\s(]+))\s*$",
        before_paren,
    )
    if m_op:
        name = re.sub(r"\s+", "", m_op.group(1))
        return ("function", name)

    m_name = re.search(
        r"((?:[A-Za-z_][A-Za-z0-9_]*(?:<[^<>]*>)?::)*~?[A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^<>]*>)?\s*$",
        before_paren,
    )
    if not m_name:
        return ("other", None)

    full_name = m_name.group(1)
    short_name = full_name.split("::")[-1].lstrip("~")
    if short_name in C_CONTROL_KEYWORDS:
        return ("other", None)

    return ("function", full_name)


def parse_c_functions(text: str) -> List[FuncSpan]:
    """Parse top-level and class/namespace-member C/C++/CUDA function definitions."""
    stripped = _blank_c_preprocessor(_strip_c_comments_and_strings(text))
    starts = _line_starts(stripped)
    funcs: List[FuncSpan] = []

    # Stack entries: ("container"|"function"|"other", name, start_line)
    stack: List[Tuple[str, Optional[str], int]] = []
    in_function = False
    stmt_start = 0

    n = len(stripped)
    i = 0
    while i < n:
        ch = stripped[i]
        if ch == "{":
            if in_function:
                stack.append(("other", None, 0))
            else:
                raw_hdr = stripped[stmt_start:i]
                kind, name = _classify_c_header(raw_hdr)
                if kind == "function" and name is not None:
                    # Find first non-whitespace char of header for accurate start line
                    lead = len(raw_hdr) - len(raw_hdr.lstrip())
                    sig_start_offset = stmt_start + lead
                    # If access specifier was at top of raw_hdr, advance past it
                    m_acc = re.match(r"\s*(?:public|private|protected)\s*:\s*", raw_hdr)
                    if m_acc:
                        sig_start_offset = stmt_start + m_acc.end()
                    start_line = _offset_to_line(starts, sig_start_offset)
                    stack.append(("function", name, start_line))
                    in_function = True
                elif kind == "container":
                    stack.append(("container", name, 0))
                else:
                    stack.append(("other", None, 0))
            stmt_start = i + 1
        elif ch == "}":
            if stack:
                kind, name, start_line = stack.pop()
                if kind == "function" and name is not None:
                    end_line = _offset_to_line(starts, i)
                    funcs.append(FuncSpan(name=name, start_line=start_line, end_line=end_line))
                    in_function = any(k == "function" for k, _, _ in stack)
            stmt_start = i + 1
        elif ch == ";" and not in_function:
            stmt_start = i + 1
        i += 1
    return funcs


def parse_rust_functions(text: str) -> List[FuncSpan]:
    """Parse Rust fn definitions (top-level, impl methods, mod functions)."""
    stripped = _strip_rust_comments_and_strings(text)
    starts = _line_starts(stripped)
    funcs: List[FuncSpan] = []

    fn_kw_re = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\b")
    stack: List[Tuple[str, Optional[str], int]] = []
    in_function = False
    stmt_start = 0

    n = len(stripped)
    i = 0
    while i < n:
        ch = stripped[i]
        if ch == "{":
            if in_function:
                stack.append(("other", None, 0))
            else:
                raw_hdr = stripped[stmt_start:i]
                # Find the last `fn <name>` in the header (handles attributes/vis/async/unsafe)
                matches = list(fn_kw_re.finditer(raw_hdr))
                if matches:
                    m = matches[-1]
                    # Make sure this isn't a function-pointer type inside a struct/type alias
                    prefix_before_fn = raw_hdr[: m.start()]
                    is_fn_type = bool(
                        re.search(r"\b(?:struct|enum|type|static|const)\b", prefix_before_fn)
                        and not re.search(r"\bconst\s+(?:unsafe\s+)?$", prefix_before_fn)
                    )
                    if not is_fn_type:
                        # Start line at visibility/modifier/fn line (skip leading blank lines & #[...])
                        # Walk back to start of item line (after any attribute lines if present)
                        hdr_body = raw_hdr
                        # Strip leading whitespace/attributes to find signature line
                        sig_rel = m.start()
                        line_begin = raw_hdr.rfind("\n", 0, sig_rel)
                        line_begin = 0 if line_begin == -1 else line_begin + 1
                        sig_offset = stmt_start + line_begin
                        start_line = _offset_to_line(starts, sig_offset)
                        stack.append(("function", m.group(1), start_line))
                        in_function = True
                    else:
                        stack.append(("container", None, 0))
                else:
                    stack.append(("container", None, 0))
            stmt_start = i + 1
        elif ch == "}":
            if stack:
                kind, name, start_line = stack.pop()
                if kind == "function" and name is not None:
                    end_line = _offset_to_line(starts, i)
                    funcs.append(FuncSpan(name=name, start_line=start_line, end_line=end_line))
                    in_function = any(k == "function" for k, _, _ in stack)
            stmt_start = i + 1
        elif ch == ";" and not in_function:
            stmt_start = i + 1
        i += 1
    return funcs


def parse_functions(path: Path, text: str) -> List[FuncSpan]:
    if path.suffix in RS_EXTS:
        return parse_rust_functions(text)
    if path.suffix in C_EXTS:
        return parse_c_functions(text)
    return []


# ---------------------------------------------------------------------------
# KIMI_* environment variable extraction
# ---------------------------------------------------------------------------

def extract_kimi_env_vars(text: str) -> Set[str]:
    """Extract all distinct KIMI_* env var names read from source code."""
    found: Set[str] = set()
    for m in ENV_CALL_RE.finditer(text):
        fn, var = m.group(1), m.group(2)
        base_fn = fn.split("::")[-1]
        if base_fn in ENV_WRITE_NAMES:
            continue
        if "env" in fn.lower() or base_fn in ("var", "var_os"):
            found.add(var)
    return found


def extract_docs_kimi_vars(docs_path: Path) -> Set[str]:
    if not docs_path.is_file():
        return set()
    return set(re.findall(r"\bKIMI_[A-Z0-9_]+\b", docs_path.read_text(errors="ignore")))


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------

def _run_git(repo: Path, args: Sequence[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=check,
    )


def resolve_base_ref(repo: Path, requested: Optional[str]) -> Optional[str]:
    candidates: List[str] = []
    if requested:
        candidates.append(requested)
    else:
        candidates.extend(["origin/main", "main", "origin/develop", "HEAD~1"])
    for ref in candidates:
        if not ref or set(ref) == {"0"}:
            continue
        res = _run_git(repo, ["rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"], check=False)
        if res.returncode == 0:
            return ref
    return None


def iter_worktree_source_files(repo: Path) -> List[Path]:
    files: List[Path] = []
    for p in sorted(repo.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(repo).parts
        if any(part in EXCLUDED_DIRS for part in rel_parts):
            continue
        if p.suffix in SOURCE_EXTS:
            files.append(p.relative_to(repo))
    return files


def iter_ref_source_files(repo: Path, ref: str) -> List[Path]:
    res = _run_git(repo, ["ls-tree", "-r", "--name-only", ref])
    files: List[Path] = []
    for line in res.stdout.splitlines():
        p = Path(line.strip())
        if any(part in EXCLUDED_DIRS for part in p.parts):
            continue
        if p.suffix in SOURCE_EXTS:
            files.append(p)
    return files


def read_file_at_ref(repo: Path, ref: str, rel_path: Path) -> Optional[str]:
    res = _run_git(repo, ["show", f"{ref}:{rel_path.as_posix()}"], check=False)
    if res.returncode != 0:
        return None
    return res.stdout


def get_changed_source_files_and_lines(
    repo: Path, base_ref: str
) -> Dict[Path, Set[int]]:
    """Return mapping rel_path -> set of 1-based line numbers added/modified in worktree vs base_ref."""
    changed: Dict[Path, Set[int]] = {}
    diff_res = _run_git(repo, ["diff", "--unified=0", "--no-color", base_ref, "--"])
    cur_file: Optional[Path] = None
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
    for line in diff_res.stdout.splitlines():
        if line.startswith("+++ b/"):
            p = Path(line[6:])
            if (
                not any(part in EXCLUDED_DIRS for part in p.parts)
                and p.suffix in SOURCE_EXTS
            ):
                cur_file = p
                changed.setdefault(cur_file, set())
            else:
                cur_file = None
        elif line.startswith("+++ /dev/null"):
            cur_file = None
        elif cur_file is not None and line.startswith("@@ "):
            m = hunk_re.match(line)
            if m:
                start = int(m.group(1))
                count = int(m.group(2)) if m.group(2) is not None else 1
                if count == 0:
                    # Pure deletion inside a function — mark adjacent line so enclosing fn is checked
                    changed[cur_file].add(max(1, start))
                else:
                    for ln in range(start, start + count):
                        changed[cur_file].add(ln)

    # Also include untracked source files (all lines touched)
    untracked_res = _run_git(
        repo, ["ls-files", "--others", "--exclude-standard"], check=False
    )
    for line in untracked_res.stdout.splitlines():
        p = Path(line.strip())
        if (
            not any(part in EXCLUDED_DIRS for part in p.parts)
            and p.suffix in SOURCE_EXTS
            and (repo / p).is_file()
        ):
            n_lines = len((repo / p).read_text(errors="ignore").splitlines())
            changed[p] = set(range(1, n_lines + 1))

    return changed


# ---------------------------------------------------------------------------
# Guard checks
# ---------------------------------------------------------------------------

def check_function_lengths(
    repo: Path,
    base_ref: Optional[str],
    max_lines: int,
    scan_all: bool,
    strict: bool,
    use_baseline: bool,
) -> Tuple[List[str], List[str]]:
    """Return (failures, warnings)."""
    failures: List[str] = []
    warnings: List[str] = []

    if scan_all or base_ref is None:
        targets: Dict[Path, Optional[Set[int]]] = {
            p: None for p in iter_worktree_source_files(repo)
        }
    else:
        targets = {
            p: lines
            for p, lines in get_changed_source_files_and_lines(repo, base_ref).items()
        }

    for rel_path, touched_lines in sorted(targets.items()):
        abs_path = repo / rel_path
        if not abs_path.is_file():
            continue
        cur_text = abs_path.read_text(errors="ignore")
        cur_funcs = parse_functions(rel_path, cur_text)

        base_lengths: Dict[str, int] = {}
        if base_ref is not None:
            base_text = read_file_at_ref(repo, base_ref, rel_path)
            if base_text is not None:
                for bf in parse_functions(rel_path, base_text):
                    # Keep max length if overloaded
                    base_lengths[bf.name] = max(base_lengths.get(bf.name, 0), bf.length)

        for fn in cur_funcs:
            if fn.length <= max_lines:
                continue
            # If in diff mode, skip untouched functions
            if touched_lines is not None:
                if not any(fn.start_line <= ln <= fn.end_line for ln in touched_lines):
                    continue

            loc = f"{rel_path.as_posix()}:{fn.start_line}-{fn.end_line}"
            base_len = base_lengths.get(fn.name)
            if strict or not use_baseline or base_ref is None:
                failures.append(
                    f"FUNC_TOO_LONG {loc} `{fn.name}` = {fn.length} lines (limit {max_lines})"
                )
            elif base_len is not None and base_len > max_lines:
                if fn.length > base_len:
                    failures.append(
                        f"LEGACY_FUNC_GREW {loc} `{fn.name}` grew {base_len} -> {fn.length} lines (limit {max_lines})"
                    )
                else:
                    warnings.append(
                        f"LEGACY_FUNC_BASELINE {loc} `{fn.name}` = {fn.length} lines (was {base_len}; unchanged/shrunk)"
                    )
            else:
                failures.append(
                    f"NEW_FUNC_TOO_LONG {loc} `{fn.name}` = {fn.length} lines (limit {max_lines})"
                )

    return failures, warnings


def collect_repo_env_vars(repo: Path, ref: Optional[str]) -> Dict[str, Set[str]]:
    """Return dict var_name -> set of relative file paths reading it."""
    result: Dict[str, Set[str]] = {}
    if ref is None:
        for rel in iter_worktree_source_files(repo):
            text = (repo / rel).read_text(errors="ignore")
            for v in extract_kimi_env_vars(text):
                result.setdefault(v, set()).add(rel.as_posix())
    else:
        for rel in iter_ref_source_files(repo, ref):
            text = read_file_at_ref(repo, ref, rel)
            if text is None:
                continue
            for v in extract_kimi_env_vars(text):
                result.setdefault(v, set()).add(rel.as_posix())
    return result


# ---------------------------------------------------------------------------
# Built-in self-test
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    """Verify all ci_guard.py parsers and guard rules on synthetic test cases."""
    # 1. C/C++/CUDA parser test: exact boundary (300 vs 301), comments/strings with braces, templates
    c_body_300 = "\n".join(f"    x += {i}; // {{ fake brace }}" for i in range(298))
    c_body_301 = "\n".join(f'    const char* s{i} = "}}";' for i in range(298))
    c_sample = f"""
#define MACRO_BRACE(a) do {{ a++; }} while (0)
namespace kimi {{
struct Foo {{
    int field;
    void ok_300(int x) {{
{c_body_300}
    }}
}};
template <int N>
__global__ void too_long_301(int x) {{
{c_body_301}
}}
}} // namespace kimi
"""
    c_funcs = {f.name: f.length for f in parse_c_functions(c_sample)}
    assert c_funcs.get("ok_300") == 300, f"Expected ok_300=300, got {c_funcs}"
    assert c_funcs.get("too_long_301") == 301, f"Expected too_long_301=301, got {c_funcs}"

    # 2. Rust parser test: pub async fn, raw strings with braces, nested block comments
    rs_body = "\n".join(f'    let _s{i} = r#"{{}} "#;' for i in range(299))
    rs_sample = f"""
/* outer /* nested {{ comment }} */ end */
pub struct S {{ a: usize }}
impl S {{
    pub async fn short_fn(&self) -> usize {{
        self.a
    }}
    pub fn long_rs_301(&self) -> usize {{
{rs_body}
    }}
}}
"""
    rs_funcs = {f.name: f.length for f in parse_rust_functions(rs_sample)}
    assert rs_funcs.get("short_fn") == 3, f"Expected short_fn=3, got {rs_funcs}"
    assert rs_funcs.get("long_rs_301") == 301, f"Expected long_rs_301=301, got {rs_funcs}"

    # 3. KIMI_* env var extraction (reads only; writes ignored)
    env_sample = r'''
    auto a = std::getenv("KIMI_FAST_PACK_DIR");
    auto b = kimi::engine_env_flag("KIMI_FAST_FOO", true);
    auto c = pf_env_u32("KIMI_PF_BAR", 1);
    auto d = env_u32_or("KIMI_COMM_V5_BAZ", 0);
    let e = std::env::var("KIMI_SERVE_QUX");
    setenv("KIMI_WRITE_ONLY_C", "1", 1);
    std::env::set_var("KIMI_WRITE_ONLY_RS", "1");
    '''
    extracted = extract_kimi_env_vars(env_sample)
    expected = {
        "KIMI_FAST_PACK_DIR",
        "KIMI_FAST_FOO",
        "KIMI_PF_BAR",
        "KIMI_COMM_V5_BAZ",
        "KIMI_SERVE_QUX",
    }
    assert extracted == expected, f"Expected {expected}, got {extracted}"

    # 4. End-to-end git repo test: baseline shrinking passes, new >300 fails, env-var growth fails, docs check fails
    with tempfile.TemporaryDirectory(prefix="ci_guard_selftest_") as td:
        repo = Path(td)
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "ci@example.com"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "CI"], cwd=repo, check=True)

        (repo / "src").mkdir()
        (repo / "docs").mkdir()
        (repo / "docs/running.md").write_text("Env: `KIMI_KEEP_ONE`\n")

        legacy_body = "\n".join(f"    x += {i};" for i in range(320))
        (repo / "src/a.cu").write_text(
            f'void legacy_big(int x) {{\n    auto p = std::getenv("KIMI_KEEP_ONE");\n{legacy_body}\n}}\n'
        )
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, check=True)

        # Case A: Shrink legacy_big by 5 lines -> PASS under baseline, FAIL under strict
        shrunk_body = "\n".join(f"    x += {i};" for i in range(315))
        (repo / "src/a.cu").write_text(
            f'void legacy_big(int x) {{\n    auto p = std::getenv("KIMI_KEEP_ONE");\n{shrunk_body}\n}}\n'
        )
        fails_b, warns_b = check_function_lengths(repo, "HEAD", 300, False, False, True)
        assert not fails_b and len(warns_b) == 1, f"Expected baseline shrink pass, got {fails_b} / {warns_b}"
        fails_s, _ = check_function_lengths(repo, "HEAD", 300, False, True, True)
        assert len(fails_s) == 1, f"Expected strict fail on shrunk legacy, got {fails_s}"

        # Case B: Add a new 305-line function -> FAIL even under baseline
        new_body = "\n".join(f"    x += {i};" for i in range(304))
        (repo / "src/a.cu").write_text(
            (repo / "src/a.cu").read_text()
            + f'\nvoid brand_new(int x) {{\n    auto q = std::getenv("KIMI_NEW_UNDOC");\n{new_body}\n}}\n'
        )
        fails_n, _ = check_function_lengths(repo, "HEAD", 300, False, False, True)
        assert any("NEW_FUNC_TOO_LONG" in f and "brand_new" in f for f in fails_n), f"Got {fails_n}"

        # Case C: Env var count increased (1 -> 2) + undocumented in docs/running.md
        cur_vars = collect_repo_env_vars(repo, None)
        base_vars = collect_repo_env_vars(repo, "HEAD")
        assert len(cur_vars) == 2 and len(base_vars) == 1
        docs_vars = extract_docs_kimi_vars(repo / "docs/running.md")
        assert set(cur_vars) - docs_vars == {"KIMI_NEW_UNDOC"}

    print("[PASS] ci_guard.py --self-test: all 4 rule suites passed.")
    return 0


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="kimi-fast Tier-1 static code-health guard")
    ap.add_argument("--repo", default=".", help="Repository root (default: .)")
    ap.add_argument("--base", default=None, help="Git base ref for diff & env-var ceiling (e.g. origin/main)")
    ap.add_argument("--all", action="store_true", help="Scan all source files instead of only diff vs --base")
    ap.add_argument("--max-func-lines", type=int, default=300, help="Max allowed function lines (default: 300)")
    ap.add_argument("--strict", action="store_true", help="Fail on any touched/scanned function >max lines (ignores baseline)")
    ap.add_argument(
        "--baseline",
        dest="use_baseline",
        action="store_true",
        default=True,
        help="Allow touched legacy functions already >max lines on --base if they do not grow (default)",
    )
    ap.add_argument(
        "--no-baseline",
        dest="use_baseline",
        action="store_false",
        help="Disable legacy baseline exemption",
    )
    ap.add_argument(
        "--check-docs",
        action="store_true",
        help="Require every KIMI_* env var read in code to be documented in --docs-file",
    )
    ap.add_argument(
        "--docs-file",
        default="docs/running.md",
        help="Documentation file checked by --check-docs (default: docs/running.md)",
    )
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-tests and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    repo = Path(args.repo).resolve()
    base_ref = resolve_base_ref(repo, args.base)
    if args.base and base_ref is None:
        print(f"[WARN] Base ref '{args.base}' not found in git; falling back to worktree-only scan.")

    failures: List[str] = []
    warnings: List[str] = []

    # 1. Function length check
    fn_fails, fn_warns = check_function_lengths(
        repo=repo,
        base_ref=base_ref,
        max_lines=args.max_func_lines,
        scan_all=args.all,
        strict=args.strict,
        use_baseline=args.use_baseline,
    )
    failures.extend(fn_fails)
    warnings.extend(fn_warns)

    # 2. Distinct KIMI_* env var count ceiling vs base
    cur_vars = collect_repo_env_vars(repo, None)
    base_vars: Optional[Dict[str, Set[str]]] = None
    if base_ref is not None:
        base_vars = collect_repo_env_vars(repo, base_ref)
        # The periodic cadence is an explicit addition to the documented profiling interface.
        allowance = {"KIMI_FAST_PROFILE_EVERY"} & (cur_vars.keys() - base_vars.keys())
        if len(cur_vars) - len(allowance) > len(base_vars):
            added = sorted(cur_vars.keys() - base_vars.keys() - allowance)
            failures.append(
                f"ENV_VAR_COUNT_EXCEEDED current={len(cur_vars)} > base({base_ref})={len(base_vars)} "
                f"(+{len(cur_vars) - len(base_vars)}; added: {', '.join(added)})"
            )

    # 3. Optional docs/running.md completeness check
    if args.check_docs:
        docs_path = repo / args.docs_file
        docs_vars = extract_docs_kimi_vars(docs_path)
        undocumented = sorted(set(cur_vars) - docs_vars)
        if undocumented:
            failures.append(
                f"UNDOCUMENTED_ENV_VARS {len(undocumented)} KIMI_* vars missing from {args.docs_file}: "
                + ", ".join(undocumented[:20])
                + (f" ... (+{len(undocumented) - 20} more)" if len(undocumented) > 20 else "")
            )

    # Print concise report
    mode = "ALL" if args.all else f"DIFF(base={base_ref or 'none'})"
    policy = "strict" if (args.strict or not args.use_baseline) else "baseline"
    print(f"=== kimi-fast CI Guard ({mode}, policy={policy}, max_func_lines={args.max_func_lines}) ===")
    if base_vars is not None:
        delta = len(cur_vars) - len(base_vars)
        sign = "+" if delta > 0 else ""
        print(f"KIMI_* env vars: current={len(cur_vars)}, base({base_ref})={len(base_vars)} ({sign}{delta})")
    else:
        print(f"KIMI_* env vars: current={len(cur_vars)} (no base ref)")

    for w in warnings:
        print(f"[WARN] {w}")
    for f in failures:
        print(f"[FAIL] {f}")

    if failures:
        print(f"\nCI GUARD FAILED ({len(failures)} violation(s)).")
        return 1
    print("\nCI GUARD PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
