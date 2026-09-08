#!/usr/bin/env python3
"""
_task_bank.py — the calibration task bank (single-function tasks).

WHY THIS FILE EXISTS
--------------------
At temperature 0 a model is deterministic: one task yields one generation,
and `--repeats` only produces byte-identical copies of it. So the number of
independent observations a calibration run can ever have is the number of
*tasks*, not the number of repeats. With 18 tasks and a ~20% failure rate a
run sees roughly 4 failures, which is below the 8-per-outcome floor the rule
fitter requires and far below what a signal test can resolve. The task bank
is therefore the binding constraint on every statistical claim the kit makes.

Each task is a dict:

    id         unique short name, used in reports and checkpoints
    filename   module the model is asked to write
    func_name  the function the tests call
    desc       the prompt. Must fully determine behaviour: every edge case a
               test checks has to be answerable from this text alone. An
               ambiguous desc produces failures that measure the prompt, not
               the model, and those failures are noise in every downstream
               statistic.
    tests      list of (expression, expected_expression) pairs. Both are
               evaluated in a fresh subprocess and compared by repr().
    reference  a known-good implementation. Not used at calibration time --
               it exists so `python _task_bank.py` can prove that every
               expected value in `tests` is actually correct. A task bank
               with a wrong ground-truth answer silently corrupts every
               signal the kit reports, and that failure mode is invisible
               without this check.

Run `python _task_bank.py` to validate the whole bank.
"""

FUNCTION_TASKS = [
    {
        "id": "base_convert",
        "filename": "base_convert.py",
        "func_name": "to_base",
        "desc": (
            "Build a Python module with a function to_base(n, b) that converts the integer n "
            "to a string in base b, where b is between 2 and 36 inclusive. Digits above 9 use "
            "lowercase letters, so 10 is 'a' and 35 is 'z'. to_base(0, 2) returns '0'. "
            "Negative numbers get a leading '-', so to_base(-5, 2) returns '-101'. "
            "There are no leading zeros otherwise."
        ),
        "tests": [
            ("to_base(0, 2)", "'0'"),
            ("to_base(-5, 2)", "'-101'"),
            ("to_base(255, 16)", "'ff'"),
            ("to_base(35, 36)", "'z'"),
            ("to_base(1000, 7)", "'2626'"),
        ],
        "reference": '''
def to_base(n, b):
    if n == 0:
        return "0"
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    neg = n < 0
    n = abs(n)
    out = []
    while n:
        out.append(digits[n % b])
        n //= b
    if neg:
        out.append("-")
    return "".join(reversed(out))
''',
    },
    {
        "id": "spiral_order",
        "filename": "spiral_order.py",
        "func_name": "spiral_order",
        "desc": (
            "Build a Python module with a function spiral_order(matrix) that returns all elements "
            "of a rectangular matrix (a list of equal-length lists) in clockwise spiral order, "
            "starting at the top-left and moving right first. spiral_order([]) returns []. "
            "The matrix may be any width and height, including a single row or a single column."
        ),
        "tests": [
            ("spiral_order([[1,2,3],[4,5,6],[7,8,9]])", "[1,2,3,6,9,8,7,4,5]"),
            ("spiral_order([])", "[]"),
            ("spiral_order([[1,2,3,4]])", "[1,2,3,4]"),
            ("spiral_order([[1],[2],[3]])", "[1,2,3]"),
            ("spiral_order([[1,2],[3,4],[5,6]])", "[1,2,4,6,5,3]"),
        ],
        "reference": '''
def spiral_order(matrix):
    if not matrix or not matrix[0]:
        return []
    out = []
    top, bottom = 0, len(matrix) - 1
    left, right = 0, len(matrix[0]) - 1
    while top <= bottom and left <= right:
        for c in range(left, right + 1):
            out.append(matrix[top][c])
        top += 1
        for r in range(top, bottom + 1):
            out.append(matrix[r][right])
        right -= 1
        if top <= bottom:
            for c in range(right, left - 1, -1):
                out.append(matrix[bottom][c])
            bottom -= 1
        if left <= right:
            for r in range(bottom, top - 1, -1):
                out.append(matrix[r][left])
            left += 1
    return out
''',
    },
    {
        "id": "word_wrap",
        "filename": "word_wrap.py",
        "func_name": "wrap",
        "desc": (
            "Build a Python module with a function wrap(text, width) that greedily wraps text to "
            "lines of at most `width` characters and returns a list of lines. Split the text on "
            "whitespace into words; put as many words on a line as fit, joined by single spaces. "
            "A word longer than width goes on a line by itself and is not broken. "
            "wrap('', 5) returns []. Lines have no leading or trailing spaces."
        ),
        "tests": [
            ("wrap('the quick brown fox', 10)", "['the quick', 'brown fox']"),
            ("wrap('', 5)", "[]"),
            ("wrap('extraordinarily long', 5)", "['extraordinarily', 'long']"),
            ("wrap('a b c', 1)", "['a', 'b', 'c']"),
            ("wrap('aa bb cc dd', 5)", "['aa bb', 'cc dd']"),
        ],
        "reference": '''
def wrap(text, width):
    words = text.split()
    if not words:
        return []
    lines = []
    cur = words[0]
    for w in words[1:]:
        if len(cur) + 1 + len(w) <= width:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines
''',
    },
    {
        "id": "roman_to_int",
        "filename": "roman_to_int.py",
        "func_name": "roman_to_int",
        "desc": (
            "Build a Python module with a function roman_to_int(s) that converts a valid uppercase "
            "Roman numeral string to an integer. The symbols are I=1, V=5, X=10, L=50, C=100, "
            "D=500, M=1000. A symbol placed before a larger one is subtracted, so 'IV' is 4 and "
            "'CM' is 900. roman_to_int('') returns 0."
        ),
        "tests": [
            ("roman_to_int('IV')", "4"),
            ("roman_to_int('')", "0"),
            ("roman_to_int('MCMXCIV')", "1994"),
            ("roman_to_int('III')", "3"),
            ("roman_to_int('LVIII')", "58"),
        ],
        "reference": '''
def roman_to_int(s):
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    for i, ch in enumerate(s):
        v = vals[ch]
        if i + 1 < len(s) and vals[s[i + 1]] > v:
            total -= v
        else:
            total += v
    return total
''',
    },
    {
        "id": "int_to_roman",
        "filename": "int_to_roman.py",
        "func_name": "int_to_roman",
        "desc": (
            "Build a Python module with a function int_to_roman(n) that converts an integer "
            "between 1 and 3999 inclusive to its uppercase Roman numeral string, using the "
            "standard subtractive forms IV, IX, XL, XC, CD and CM. int_to_roman(4) returns 'IV'."
        ),
        "tests": [
            ("int_to_roman(4)", "'IV'"),
            ("int_to_roman(1994)", "'MCMXCIV'"),
            ("int_to_roman(3999)", "'MMMCMXCIX'"),
            ("int_to_roman(1)", "'I'"),
            ("int_to_roman(40)", "'XL'"),
        ],
        "reference": '''
def int_to_roman(n):
    table = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
             (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
             (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = []
    for v, sym in table:
        while n >= v:
            out.append(sym)
            n -= v
    return "".join(out)
''',
    },
    {
        "id": "balanced_brackets",
        "filename": "balanced_brackets.py",
        "func_name": "is_balanced",
        "desc": (
            "Build a Python module with a function is_balanced(s) that returns True if every "
            "bracket in the string is closed by the matching kind in the correct order, and False "
            "otherwise. The bracket kinds are (), [] and {}. Any other character is ignored. "
            "is_balanced('') returns True. An unclosed opener returns False."
        ),
        "tests": [
            ("is_balanced('a(b[c]{d})e')", "True"),
            ("is_balanced('')", "True"),
            ("is_balanced('([)]')", "False"),
            ("is_balanced('(')", "False"),
            ("is_balanced(')(')", "False"),
        ],
        "reference": '''
def is_balanced(s):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in s:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack
''',
    },
    {
        "id": "longest_common_prefix",
        "filename": "longest_common_prefix.py",
        "func_name": "common_prefix",
        "desc": (
            "Build a Python module with a function common_prefix(strs) that returns the longest "
            "string that is a prefix of every string in the list strs. Return '' if there is no "
            "common prefix, if the list is empty, or if any string is empty. Comparison is "
            "case-sensitive."
        ),
        "tests": [
            ("common_prefix(['flower','flow','flight'])", "'fl'"),
            ("common_prefix([])", "''"),
            ("common_prefix(['dog','racecar'])", "''"),
            ("common_prefix(['same','same'])", "'same'"),
            ("common_prefix(['abc',''])", "''"),
        ],
        "reference": '''
def common_prefix(strs):
    if not strs:
        return ""
    out = []
    for chars in zip(*strs):
        if len(set(chars)) == 1:
            out.append(chars[0])
        else:
            break
    return "".join(out)
''',
    },
    {
        "id": "compress_ranges",
        "filename": "compress_ranges.py",
        "func_name": "compress",
        "desc": (
            "Build a Python module with a function compress(nums) that takes a sorted list of "
            "unique integers and returns a list of strings describing consecutive runs. A run of "
            "one number is reported as 'x'; a run of two or more as 'x->y' using its first and "
            "last values. compress([]) returns []. Negative numbers are allowed."
        ),
        "tests": [
            ("compress([0,1,2,4,5,7])", "['0->2','4->5','7']"),
            ("compress([])", "[]"),
            ("compress([5])", "['5']"),
            ("compress([-3,-2,-1,1])", "['-3->-1','1']"),
            ("compress([1,3,5])", "['1','3','5']"),
        ],
        "reference": '''
def compress(nums):
    if not nums:
        return []
    out = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        out.append(str(start) if start == prev else str(start) + "->" + str(prev))
        start = prev = n
    out.append(str(start) if start == prev else str(start) + "->" + str(prev))
    return out
''',
    },
    {
        "id": "camel_to_snake",
        "filename": "camel_to_snake.py",
        "func_name": "to_snake",
        "desc": (
            "Build a Python module with a function to_snake(name) that converts a CamelCase or "
            "camelCase identifier to snake_case. Insert an underscore before each uppercase letter "
            "that follows a lowercase letter or a digit, and before the last uppercase letter of a "
            "run of uppercase letters that is followed by a lowercase letter. Then lowercase "
            "everything. to_snake('HTTPServer') returns 'http_server'. to_snake('') returns ''."
        ),
        "tests": [
            ("to_snake('CamelCase')", "'camel_case'"),
            ("to_snake('HTTPServer')", "'http_server'"),
            ("to_snake('')", "''"),
            ("to_snake('parseHTTP2Response')", "'parse_http2_response'"),
            ("to_snake('already_snake')", "'already_snake'"),
        ],
        "reference": '''
import re


def to_snake(name):
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\\1_\\2", name)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\\1_\\2", s)
    return s.lower()
''',
    },
    {
        "id": "flatten_dict",
        "filename": "flatten_dict.py",
        "func_name": "flatten",
        "desc": (
            "Build a Python module with a function flatten(d) that flattens a nested dictionary "
            "into a single-level dictionary whose keys are the paths joined by '.'. Only dict "
            "values are recursed into; lists and every other value are left as they are. An empty "
            "dict as a value disappears entirely, contributing no key. flatten({}) returns {}."
        ),
        "tests": [
            ("flatten({'a': {'b': 1}, 'c': 2})", "{'a.b': 1, 'c': 2}"),
            ("flatten({})", "{}"),
            ("flatten({'a': {'b': {'c': 3}}})", "{'a.b.c': 3}"),
            ("flatten({'a': {}, 'b': 1})", "{'b': 1}"),
            ("flatten({'a': [1, {'b': 2}]})", "{'a': [1, {'b': 2}]}"),
        ],
        "reference": '''
def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = prefix + str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out
''',
    },
    {
        "id": "parse_query",
        "filename": "parse_query.py",
        "func_name": "parse_query",
        "desc": (
            "Build a Python module with a function parse_query(qs) that parses a URL query string "
            "into a dict. Pairs are separated by '&' and key from value by the first '=' only, so "
            "'a=b=c' gives the value 'b=c'. A key with no '=' maps to ''. A repeated key keeps the "
            "LAST value. Empty segments are skipped, so 'a=1&&b=2' has two keys. No percent-decoding "
            "is performed. parse_query('') returns {}."
        ),
        "tests": [
            ("parse_query('a=1&b=2')", "{'a': '1', 'b': '2'}"),
            ("parse_query('')", "{}"),
            ("parse_query('a=b=c')", "{'a': 'b=c'}"),
            ("parse_query('flag&x=1')", "{'flag': '', 'x': '1'}"),
            ("parse_query('k=1&&k=2')", "{'k': '2'}"),
        ],
        "reference": '''
def parse_query(qs):
    out = {}
    for part in qs.split("&"):
        if not part:
            continue
        k, sep, v = part.partition("=")
        out[k] = v if sep else ""
    return out
''',
    },
    {
        "id": "next_permutation",
        "filename": "next_permutation.py",
        "func_name": "next_permutation",
        "desc": (
            "Build a Python module with a function next_permutation(nums) that returns a NEW list "
            "holding the next lexicographically greater permutation of the list nums. If no greater "
            "permutation exists, return the list sorted ascending (the lowest permutation). The "
            "input list must not be modified. next_permutation([]) returns []."
        ),
        "tests": [
            ("next_permutation([1,2,3])", "[1,3,2]"),
            ("next_permutation([3,2,1])", "[1,2,3]"),
            ("next_permutation([1,1,5])", "[1,5,1]"),
            ("next_permutation([])", "[]"),
            ("next_permutation([2,3,1])", "[3,1,2]"),
        ],
        "reference": '''
def next_permutation(nums):
    a = list(nums)
    i = len(a) - 2
    while i >= 0 and a[i] >= a[i + 1]:
        i -= 1
    if i < 0:
        return sorted(a)
    j = len(a) - 1
    while a[j] <= a[i]:
        j -= 1
    a[i], a[j] = a[j], a[i]
    a[i + 1:] = reversed(a[i + 1:])
    return a
''',
    },
    {
        "id": "group_anagrams",
        "filename": "group_anagrams.py",
        "func_name": "group_anagrams",
        "desc": (
            "Build a Python module with a function group_anagrams(words) that groups words that are "
            "anagrams of each other. Return a list of groups; each group is a list of words in the "
            "order they appeared in the input, and the groups themselves are ordered by where their "
            "first member appeared. Comparison is case-sensitive. group_anagrams([]) returns []."
        ),
        "tests": [
            ("group_anagrams(['eat','tea','tan','ate','nat','bat'])",
             "[['eat','tea','ate'],['tan','nat'],['bat']]"),
            ("group_anagrams([])", "[]"),
            ("group_anagrams([''])", "[['']]"),
            ("group_anagrams(['a'])", "[['a']]"),
            ("group_anagrams(['ab','ba','AB'])", "[['ab','ba'],['AB']]"),
        ],
        "reference": '''
def group_anagrams(words):
    groups = {}
    order = []
    for w in words:
        key = "".join(sorted(w))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(w)
    return [groups[k] for k in order]
''',
    },
    {
        "id": "search_insert",
        "filename": "search_insert.py",
        "func_name": "search_insert",
        "desc": (
            "Build a Python module with a function search_insert(nums, target) that returns the "
            "index of target in the sorted list nums, or, if target is absent, the index where it "
            "would be inserted to keep the list sorted. If nums contains duplicates of target, "
            "return the index of the FIRST occurrence. search_insert([], 1) returns 0."
        ),
        "tests": [
            ("search_insert([1,3,5,6], 5)", "2"),
            ("search_insert([1,3,5,6], 2)", "1"),
            ("search_insert([], 1)", "0"),
            ("search_insert([1,3,5,6], 7)", "4"),
            ("search_insert([2,2,2], 2)", "0"),
        ],
        "reference": '''
def search_insert(nums, target):
    lo, hi = 0, len(nums)
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
''',
    },
    {
        "id": "rle_encode",
        "filename": "rle_encode.py",
        "func_name": "rle_encode",
        "desc": (
            "Build a Python module with a function rle_encode(s) that run-length encodes a string. "
            "Each run of the same character becomes the character followed by its count, but a run "
            "of length 1 is written as the bare character with no count. "
            "rle_encode('aaabb') returns 'a3b2'. rle_encode('abc') returns 'abc'. "
            "rle_encode('') returns ''."
        ),
        "tests": [
            ("rle_encode('aaabb')", "'a3b2'"),
            ("rle_encode('abc')", "'abc'"),
            ("rle_encode('')", "''"),
            ("rle_encode('aaaaaaaaaa')", "'a10'"),
            ("rle_encode('aabaa')", "'a2ba2'"),
        ],
        "reference": '''
def rle_encode(s):
    if not s:
        return ""
    out = []
    prev, count = s[0], 1
    for ch in s[1:]:
        if ch == prev:
            count += 1
        else:
            out.append(prev if count == 1 else prev + str(count))
            prev, count = ch, 1
    out.append(prev if count == 1 else prev + str(count))
    return "".join(out)
''',
    },
    {
        "id": "valid_ipv4",
        "filename": "valid_ipv4.py",
        "func_name": "is_valid_ipv4",
        "desc": (
            "Build a Python module with a function is_valid_ipv4(s) that returns True if s is a "
            "valid dotted-quad IPv4 address. There must be exactly four parts separated by '.', "
            "each part must be all digits, each must be between 0 and 255 inclusive, and no part "
            "may have a leading zero unless the part is exactly '0'. Anything else returns False."
        ),
        "tests": [
            ("is_valid_ipv4('192.168.0.1')", "True"),
            ("is_valid_ipv4('256.1.1.1')", "False"),
            ("is_valid_ipv4('01.1.1.1')", "False"),
            ("is_valid_ipv4('1.1.1')", "False"),
            ("is_valid_ipv4('0.0.0.0')", "True"),
        ],
        "reference": '''
def is_valid_ipv4(s):
    parts = s.split(".")
    if len(parts) != 4:
        return False
    for p in parts:
        if not p or not p.isdigit():
            return False
        if len(p) > 1 and p[0] == "0":
            return False
        if int(p) > 255:
            return False
    return True
''',
    },
    {
        "id": "rotate_matrix",
        "filename": "rotate_matrix.py",
        "func_name": "rotate",
        "desc": (
            "Build a Python module with a function rotate(matrix) that returns a NEW square matrix "
            "rotated 90 degrees clockwise. The input is a list of equal-length lists and must not "
            "be modified. rotate([]) returns []. A 1x1 matrix is returned unchanged."
        ),
        "tests": [
            ("rotate([[1,2],[3,4]])", "[[3,1],[4,2]]"),
            ("rotate([])", "[]"),
            ("rotate([[5]])", "[[5]]"),
            ("rotate([[1,2,3],[4,5,6],[7,8,9]])", "[[7,4,1],[8,5,2],[9,6,3]]"),
            ("rotate([[1,2],[3,4],[5,6]])", "[[5,3,1],[6,4,2]]"),
        ],
        "reference": '''
def rotate(matrix):
    if not matrix or not matrix[0]:
        return []
    return [list(row) for row in zip(*matrix[::-1])]
''',
    },
    {
        "id": "my_atoi",
        "filename": "my_atoi.py",
        "func_name": "my_atoi",
        "desc": (
            "Build a Python module with a function my_atoi(s) that parses a leading integer out of "
            "a string. Skip leading whitespace, then read an optional single '+' or '-' sign, then "
            "read digits until a non-digit or the end. Return the resulting integer. If there are "
            "no digits after the optional sign, return 0. Clamp the result to the 32-bit signed "
            "range, so anything above 2147483647 returns 2147483647 and anything below "
            "-2147483648 returns -2147483648."
        ),
        "tests": [
            ("my_atoi('   -42abc')", "-42"),
            ("my_atoi('words 99')", "0"),
            ("my_atoi('')", "0"),
            ("my_atoi('91283472332')", "2147483647"),
            ("my_atoi('+-12')", "0"),
        ],
        "reference": '''
def my_atoi(s):
    i, n = 0, len(s)
    while i < n and s[i].isspace():
        i += 1
    sign = 1
    if i < n and s[i] in "+-":
        sign = -1 if s[i] == "-" else 1
        i += 1
    start = i
    while i < n and s[i].isdigit():
        i += 1
    if i == start:
        return 0
    val = sign * int(s[start:i])
    return max(-2147483648, min(2147483647, val))
''',
    },
    {
        "id": "count_islands",
        "filename": "count_islands.py",
        "func_name": "count_islands",
        "desc": (
            "Build a Python module with a function count_islands(grid) that counts connected "
            "groups of the integer 1 in a rectangular grid of 0s and 1s. Cells are connected only "
            "horizontally and vertically, never diagonally. The grid must not be modified. "
            "count_islands([]) returns 0."
        ),
        "tests": [
            ("count_islands([[1,1,0],[0,1,0],[0,0,1]])", "2"),
            ("count_islands([])", "0"),
            ("count_islands([[0,0],[0,0]])", "0"),
            ("count_islands([[1,0,1],[0,0,0],[1,0,1]])", "4"),
            ("count_islands([[1,1],[1,1]])", "1"),
        ],
        "reference": '''
def count_islands(grid):
    if not grid or not grid[0]:
        return 0
    rows, cols = len(grid), len(grid[0])
    seen = set()
    count = 0
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] != 1 or (r, c) in seen:
                continue
            count += 1
            stack = [(r, c)]
            seen.add((r, c))
            while stack:
                y, x = stack.pop()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < rows and 0 <= nx < cols:
                        if grid[ny][nx] == 1 and (ny, nx) not in seen:
                            seen.add((ny, nx))
                            stack.append((ny, nx))
    return count
''',
    },
    {
        "id": "longest_unique_substring",
        "filename": "longest_unique_substring.py",
        "func_name": "longest_unique",
        "desc": (
            "Build a Python module with a function longest_unique(s) that returns the length of the "
            "longest substring of s containing no repeated character. longest_unique('') returns 0. "
            "Characters are compared case-sensitively, and whitespace counts as a character."
        ),
        "tests": [
            ("longest_unique('abcabcbb')", "3"),
            ("longest_unique('')", "0"),
            ("longest_unique('bbbbb')", "1"),
            ("longest_unique('pwwkew')", "3"),
            ("longest_unique('aAbB')", "4"),
        ],
        "reference": '''
def longest_unique(s):
    last = {}
    best = start = 0
    for i, ch in enumerate(s):
        if ch in last and last[ch] >= start:
            start = last[ch] + 1
        last[ch] = i
        best = max(best, i - start + 1)
    return best
''',
    },
    {
        "id": "merge_k_sorted",
        "filename": "merge_k_sorted.py",
        "func_name": "merge_sorted",
        "desc": (
            "Build a Python module with a function merge_sorted(lists) that merges any number of "
            "ascending-sorted integer lists into a single ascending-sorted list containing every "
            "element, duplicates included. Empty inner lists are allowed and contribute nothing. "
            "merge_sorted([]) returns []."
        ),
        "tests": [
            ("merge_sorted([[1,4,5],[1,3,4],[2,6]])", "[1,1,2,3,4,4,5,6]"),
            ("merge_sorted([])", "[]"),
            ("merge_sorted([[],[]])", "[]"),
            ("merge_sorted([[1]])", "[1]"),
            ("merge_sorted([[2,2],[2]])", "[2,2,2]"),
        ],
        "reference": '''
def merge_sorted(lists):
    out = []
    for lst in lists:
        out.extend(lst)
    return sorted(out)
''',
    },
    {
        "id": "eval_rpn",
        "filename": "eval_rpn.py",
        "func_name": "eval_rpn",
        "desc": (
            "Build a Python module with a function eval_rpn(tokens) that evaluates a list of "
            "reverse-Polish-notation tokens and returns an integer. Operators are '+', '-', '*' "
            "and '/'; every other token is an integer literal, possibly negative. Division "
            "truncates toward zero, so 7/-2 is -3. The expression is always valid. "
            "eval_rpn([]) returns 0."
        ),
        "tests": [
            ("eval_rpn(['2','1','+','3','*'])", "9"),
            ("eval_rpn([])", "0"),
            ("eval_rpn(['4','13','5','/','+'])", "6"),
            ("eval_rpn(['7','-2','/'])", "-3"),
            ("eval_rpn(['-5'])", "-5"),
        ],
        "reference": '''
def eval_rpn(tokens):
    if not tokens:
        return 0
    stack = []
    for t in tokens:
        if t in ("+", "-", "*", "/"):
            b = stack.pop()
            a = stack.pop()
            if t == "+":
                stack.append(a + b)
            elif t == "-":
                stack.append(a - b)
            elif t == "*":
                stack.append(a * b)
            else:
                stack.append(int(a / b))
        else:
            stack.append(int(t))
    return stack[-1]
''',
    },
    {
        "id": "edit_distance",
        "filename": "edit_distance.py",
        "func_name": "edit_distance",
        "desc": (
            "Build a Python module with a function edit_distance(a, b) that returns the Levenshtein "
            "distance between two strings: the least number of single-character insertions, "
            "deletions or substitutions needed to turn a into b. "
            "edit_distance('', '') returns 0 and edit_distance('abc', '') returns 3."
        ),
        "tests": [
            ("edit_distance('kitten','sitting')", "3"),
            ("edit_distance('','')", "0"),
            ("edit_distance('abc','')", "3"),
            ("edit_distance('same','same')", "0"),
            ("edit_distance('a','b')", "1"),
        ],
        "reference": '''
def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
''',
    },
    {
        "id": "chunk_list",
        "filename": "chunk_list.py",
        "func_name": "chunk",
        "desc": (
            "Build a Python module with a function chunk(items, size) that splits a list into "
            "consecutive chunks of length `size`, returned as a list of lists. The final chunk may "
            "be shorter if the list does not divide evenly. chunk([], 3) returns []. "
            "If size is less than 1, return []."
        ),
        "tests": [
            ("chunk([1,2,3,4,5], 2)", "[[1,2],[3,4],[5]]"),
            ("chunk([], 3)", "[]"),
            ("chunk([1,2,3], 5)", "[[1,2,3]]"),
            ("chunk([1,2,3], 0)", "[]"),
            ("chunk([1,2,3,4], 4)", "[[1,2,3,4]]"),
        ],
        "reference": '''
def chunk(items, size):
    if size < 1:
        return []
    return [list(items[i:i + size]) for i in range(0, len(items), size)]
''',
    },
    {
        "id": "sort_by_frequency",
        "filename": "sort_by_frequency.py",
        "func_name": "by_frequency",
        "desc": (
            "Build a Python module with a function by_frequency(items) that returns the distinct "
            "items ordered by how often they appear, most frequent first. Items with the same "
            "count keep the order in which they first appeared in the input. "
            "by_frequency([]) returns []."
        ),
        "tests": [
            ("by_frequency(['a','b','a','c','b','a'])", "['a','b','c']"),
            ("by_frequency([])", "[]"),
            ("by_frequency([1,2,3])", "[1,2,3]"),
            ("by_frequency([3,3,1,1,2])", "[3,1,2]"),
            ("by_frequency(['x'])", "['x']"),
        ],
        "reference": '''
def by_frequency(items):
    counts = {}
    order = []
    for it in items:
        if it not in counts:
            counts[it] = 0
            order.append(it)
        counts[it] += 1
    return sorted(order, key=lambda x: -counts[x])
''',
    },
    {
        "id": "product_except_self",
        "filename": "product_except_self.py",
        "func_name": "product_except_self",
        "desc": (
            "Build a Python module with a function product_except_self(nums) that returns a list "
            "where each position holds the product of every other element of nums. Do not use "
            "division. product_except_self([]) returns []. A single-element list returns [1]. "
            "Zeros in the input are handled by the same rule as any other value."
        ),
        "tests": [
            ("product_except_self([1,2,3,4])", "[24,12,8,6]"),
            ("product_except_self([])", "[]"),
            ("product_except_self([5])", "[1]"),
            ("product_except_self([0,4,0])", "[0,0,0]"),
            ("product_except_self([1,0,3])", "[0,3,0]"),
        ],
        "reference": '''
def product_except_self(nums):
    n = len(nums)
    if n == 0:
        return []
    out = [1] * n
    left = 1
    for i in range(n):
        out[i] = left
        left *= nums[i]
    right = 1
    for i in range(n - 1, -1, -1):
        out[i] *= right
        right *= nums[i]
    return out
''',
    },
    {
        "id": "interval_intersection",
        "filename": "interval_intersection.py",
        "func_name": "intersect",
        "desc": (
            "Build a Python module with a function intersect(a, b) that takes two lists of "
            "[start, end] intervals, each list already sorted by start and internally "
            "non-overlapping, and returns the list of intervals covered by both. Intervals are "
            "inclusive, so [1,3] and [3,5] intersect at [3,3]. Return [] if either list is empty."
        ),
        "tests": [
            ("intersect([[0,2],[5,10]], [[1,5],[8,12]])", "[[1,2],[5,5],[8,10]]"),
            ("intersect([], [[1,2]])", "[]"),
            ("intersect([[1,3]], [[3,5]])", "[[3,3]]"),
            ("intersect([[1,2]], [[3,4]])", "[]"),
            ("intersect([[1,10]], [[2,3],[5,6]])", "[[2,3],[5,6]]"),
        ],
        "reference": '''
def intersect(a, b):
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if lo <= hi:
            out.append([lo, hi])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out
''',
    },
    {
        "id": "justify_text",
        "filename": "justify_text.py",
        "func_name": "justify",
        "desc": (
            "Build a Python module with a function justify(words, width) that fully justifies text. "
            "Greedily pack as many words as fit on each line (words separated by at least one "
            "space). Pad each line to exactly `width` characters by distributing spaces as evenly "
            "as possible between words, giving the extra spaces to the LEFTMOST gaps first. The "
            "last line, and any line holding a single word, is left-justified with single spaces "
            "and padded on the right. Return a list of lines. justify([], 5) returns []."
        ),
        "tests": [
            ("justify(['This','is','an','example','of','text','justification.'], 16)",
             "['This    is    an','example  of text','justification.  ']"),
            ("justify([], 5)", "[]"),
            ("justify(['a'], 4)", "['a   ']"),
            ("justify(['what','must','be'], 6)", "['what  ','must  ','be    ']"),
            ("justify(['ab','cd','ef'], 5)", "['ab cd','ef   ']"),
        ],
        "reference": '''
def justify(words, width):
    if not words:
        return []
    lines = []
    cur = []
    cur_len = 0
    for w in words:
        if cur and cur_len + len(cur) + len(w) > width:
            lines.append(cur)
            cur, cur_len = [], 0
        cur.append(w)
        cur_len += len(w)
    lines.append(cur)
    out = []
    for idx, line in enumerate(lines):
        if idx == len(lines) - 1 or len(line) == 1:
            s = " ".join(line)
            out.append(s + " " * (width - len(s)))
        else:
            total_spaces = width - sum(len(w) for w in line)
            gaps = len(line) - 1
            base, extra = divmod(total_spaces, gaps)
            s = ""
            for i, w in enumerate(line[:-1]):
                s += w + " " * (base + (1 if i < extra else 0))
            s += line[-1]
            out.append(s)
    return out
''',
    },
    {
        "id": "caesar_cipher",
        "filename": "caesar_cipher.py",
        "func_name": "caesar",
        "desc": (
            "Build a Python module with a function caesar(text, shift) that shifts every ASCII "
            "letter forward by `shift` positions, wrapping within its own case. Non-letters are "
            "left unchanged. shift may be negative or larger than 26. "
            "caesar('abc', 1) returns 'bcd'. caesar('', 5) returns ''."
        ),
        "tests": [
            ("caesar('abc', 1)", "'bcd'"),
            ("caesar('', 5)", "''"),
            ("caesar('Zebra!', 1)", "'Afcsb!'"),
            ("caesar('abc', -1)", "'zab'"),
            ("caesar('abc', 27)", "'bcd'"),
        ],
        "reference": '''
def caesar(text, shift):
    out = []
    for ch in text:
        if "a" <= ch <= "z":
            out.append(chr((ord(ch) - 97 + shift) % 26 + 97))
        elif "A" <= ch <= "Z":
            out.append(chr((ord(ch) - 65 + shift) % 26 + 65))
        else:
            out.append(ch)
    return "".join(out)
''',
    },
    {
        "id": "palindrome_alnum",
        "filename": "palindrome_alnum.py",
        "func_name": "is_palindrome",
        "desc": (
            "Build a Python module with a function is_palindrome(s) that returns True if s reads "
            "the same forwards and backwards once every non-alphanumeric character is removed and "
            "case is ignored. The empty string is a palindrome. Digits count as alphanumeric."
        ),
        "tests": [
            ("is_palindrome('A man, a plan, a canal: Panama')", "True"),
            ("is_palindrome('')", "True"),
            ("is_palindrome('race a car')", "False"),
            ("is_palindrome('0P')", "False"),
            ("is_palindrome('12321')", "True"),
        ],
        "reference": '''
def is_palindrome(s):
    cleaned = [ch.lower() for ch in s if ch.isalnum()]
    return cleaned == cleaned[::-1]
''',
    },
    {
        "id": "pascal_row",
        "filename": "pascal_row.py",
        "func_name": "pascal_row",
        "desc": (
            "Build a Python module with a function pascal_row(n) that returns row n of Pascal's "
            "triangle as a list of integers, where row 0 is [1]. pascal_row(4) returns "
            "[1,4,6,4,1]. If n is negative, return []."
        ),
        "tests": [
            ("pascal_row(0)", "[1]"),
            ("pascal_row(4)", "[1,4,6,4,1]"),
            ("pascal_row(-1)", "[]"),
            ("pascal_row(1)", "[1,1]"),
            ("pascal_row(6)", "[1,6,15,20,15,6,1]"),
        ],
        "reference": '''
def pascal_row(n):
    if n < 0:
        return []
    row = [1]
    for k in range(n):
        row.append(row[-1] * (n - k) // (k + 1))
    return row
''',
    },
    {
        "id": "digital_root",
        "filename": "digital_root.py",
        "func_name": "digital_root",
        "desc": (
            "Build a Python module with a function digital_root(n) that repeatedly sums the "
            "decimal digits of the non-negative integer n until a single digit remains, and "
            "returns it. digital_root(0) returns 0. digital_root(9875) returns 2."
        ),
        "tests": [
            ("digital_root(0)", "0"),
            ("digital_root(9875)", "2"),
            ("digital_root(9)", "9"),
            ("digital_root(10)", "1"),
            ("digital_root(199)", "1"),
        ],
        "reference": '''
def digital_root(n):
    while n > 9:
        n = sum(int(c) for c in str(n))
    return n
''',
    },
    {
        "id": "min_jumps",
        "filename": "min_jumps.py",
        "func_name": "min_jumps",
        "desc": (
            "Build a Python module with a function min_jumps(nums) that returns the least number "
            "of jumps needed to reach the last index of the list, starting at index 0, where "
            "nums[i] is the maximum jump length from position i. If the last index cannot be "
            "reached, return -1. A list of length 0 or 1 needs 0 jumps."
        ),
        "tests": [
            ("min_jumps([2,3,1,1,4])", "2"),
            ("min_jumps([])", "0"),
            ("min_jumps([0])", "0"),
            ("min_jumps([3,2,1,0,4])", "-1"),
            ("min_jumps([1,1,1,1])", "3"),
        ],
        "reference": '''
def min_jumps(nums):
    n = len(nums)
    if n <= 1:
        return 0
    jumps = 0
    cur_end = 0
    farthest = 0
    for i in range(n - 1):
        if i > farthest:
            return -1
        farthest = max(farthest, i + nums[i])
        if i == cur_end:
            jumps += 1
            cur_end = farthest
            if cur_end >= n - 1:
                return jumps
    return -1 if farthest < n - 1 else jumps
''',
    },
    {
        "id": "topo_sort",
        "filename": "topo_sort.py",
        "func_name": "topo_sort",
        "desc": (
            "Build a Python module with a function topo_sort(nodes, edges) that returns a "
            "topological ordering of `nodes` (a list) given `edges` (a list of [a, b] pairs "
            "meaning a must come before b). When several nodes are ready at once, take the one "
            "that appears earliest in `nodes`. If the graph has a cycle, return []. "
            "topo_sort([], []) returns []."
        ),
        "tests": [
            ("topo_sort(['a','b','c'], [['a','b'],['b','c']])", "['a','b','c']"),
            ("topo_sort([], [])", "[]"),
            ("topo_sort(['a','b'], [['a','b'],['b','a']])", "[]"),
            ("topo_sort(['c','a','b'], [['a','b']])", "['c','a','b']"),
            ("topo_sort(['a','b','c'], [])", "['a','b','c']"),
        ],
        "reference": '''
def topo_sort(nodes, edges):
    indeg = {n: 0 for n in nodes}
    adj = {n: [] for n in nodes}
    for a, b in edges:
        adj[a].append(b)
        indeg[b] += 1
    out = []
    remaining = list(nodes)
    while remaining:
        pick = None
        for n in remaining:
            if indeg[n] == 0:
                pick = n
                break
        if pick is None:
            return []
        remaining.remove(pick)
        out.append(pick)
        for nb in adj[pick]:
            indeg[nb] -= 1
    return out
''',
    },
    {
        "id": "dedupe_ordered",
        "filename": "dedupe_ordered.py",
        "func_name": "dedupe",
        "desc": (
            "Build a Python module with a function dedupe(items) that returns a new list with "
            "duplicates removed, keeping the FIRST occurrence of each value and the original "
            "order. The input must not be modified. dedupe([]) returns []. "
            "Values that compare equal are treated as duplicates."
        ),
        "tests": [
            ("dedupe([1,2,1,3,2])", "[1,2,3]"),
            ("dedupe([])", "[]"),
            ("dedupe(['a','a','a'])", "['a']"),
            ("dedupe([3,2,1])", "[3,2,1]"),
            ("dedupe([0,False,1])", "[0,1]"),
        ],
        "reference": '''
def dedupe(items):
    seen = set()
    out = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out
''',
    },
    {
        "id": "moving_average",
        "filename": "moving_average.py",
        "func_name": "moving_average",
        "desc": (
            "Build a Python module with a function moving_average(nums, k) that returns the list "
            "of averages of every consecutive window of length k, each rounded to 2 decimal places "
            "with the built-in round. If k is less than 1 or greater than the length of nums, "
            "return []. moving_average([], 1) returns []."
        ),
        "tests": [
            ("moving_average([1,2,3,4], 2)", "[1.5, 2.5, 3.5]"),
            ("moving_average([], 1)", "[]"),
            ("moving_average([1,2], 3)", "[]"),
            ("moving_average([1,2,3], 3)", "[2.0]"),
            ("moving_average([1,1,4], 2)", "[1.0, 2.5]"),
        ],
        "reference": '''
def moving_average(nums, k):
    if k < 1 or k > len(nums):
        return []
    out = []
    for i in range(len(nums) - k + 1):
        out.append(round(sum(nums[i:i + k]) / k, 2))
    return out
''',
    },
    {
        "id": "gcd_lcm",
        "filename": "gcd_lcm.py",
        "func_name": "gcd_lcm",
        "desc": (
            "Build a Python module with a function gcd_lcm(a, b) that returns the tuple "
            "(gcd, lcm) of two non-negative integers. The gcd of 0 and 0 is 0, and their lcm is "
            "also 0. When either value is 0 the lcm is 0. gcd_lcm(12, 18) returns (6, 36)."
        ),
        "tests": [
            ("gcd_lcm(12, 18)", "(6, 36)"),
            ("gcd_lcm(0, 0)", "(0, 0)"),
            ("gcd_lcm(0, 5)", "(5, 0)"),
            ("gcd_lcm(7, 13)", "(1, 91)"),
            ("gcd_lcm(4, 4)", "(4, 4)"),
        ],
        "reference": '''
def gcd_lcm(a, b):
    x, y = a, b
    while y:
        x, y = y, x % y
    g = x
    lcm = 0 if (a == 0 or b == 0) else a * b // g
    return (g, lcm)
''',
    },
    {
        "id": "two_sum_sorted",
        "filename": "two_sum_sorted.py",
        "func_name": "two_sum",
        "desc": (
            "Build a Python module with a function two_sum(nums, target) that finds two DIFFERENT "
            "positions in the ascending-sorted list nums whose values add up to target, and "
            "returns them as a list of two zero-based indices in increasing order. If several "
            "pairs work, return the one with the smallest first index; if that ties, the smallest "
            "second index. Return [] if no pair works."
        ),
        "tests": [
            ("two_sum([2,7,11,15], 9)", "[0,1]"),
            ("two_sum([2,3,4], 6)", "[0,2]"),
            ("two_sum([], 1)", "[]"),
            ("two_sum([1,2], 100)", "[]"),
            ("two_sum([0,0,3], 0)", "[0,1]"),
        ],
        "reference": '''
def two_sum(nums, target):
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            if nums[i] + nums[j] == target:
                return [i, j]
    return []
''',
    },
    {
        "id": "expand_tabs",
        "filename": "expand_tabs.py",
        "func_name": "expand_tabs",
        "desc": (
            "Build a Python module with a function expand_tabs(line, tabsize) that replaces every "
            "tab character with spaces up to the next tab stop. Tab stops sit at every multiple of "
            "tabsize counted from the start of the line, so a tab always inserts at least one "
            "space. Other characters are copied unchanged and each advances the column by one. "
            "expand_tabs('', 4) returns ''. If tabsize is less than 1, return the line unchanged."
        ),
        "tests": [
            ("expand_tabs('a\\tb', 4)", "'a   b'"),
            ("expand_tabs('', 4)", "''"),
            ("expand_tabs('\\t', 4)", "'    '"),
            ("expand_tabs('abcd\\te', 4)", "'abcd    e'"),
            ("expand_tabs('a\\tb', 0)", "'a\\tb'"),
        ],
        "reference": '''
def expand_tabs(line, tabsize):
    if tabsize < 1:
        return line
    out = []
    col = 0
    for ch in line:
        if ch == "\\t":
            pad = tabsize - (col % tabsize)
            out.append(" " * pad)
            col += pad
        else:
            out.append(ch)
            col += 1
    return "".join(out)
''',
    },
    {
        "id": "version_compare",
        "filename": "version_compare.py",
        "func_name": "compare_versions",
        "desc": (
            "Build a Python module with a function compare_versions(a, b) that compares two "
            "dot-separated version strings numerically and returns -1 if a is older, 1 if a is "
            "newer, and 0 if they are equal. Each part is an integer, leading zeros are allowed "
            "and insignificant, and a missing trailing part counts as 0, so '1.0' equals '1'."
        ),
        "tests": [
            ("compare_versions('1.0', '1')", "0"),
            ("compare_versions('1.2', '1.10')", "-1"),
            ("compare_versions('2.0', '1.9.9')", "1"),
            ("compare_versions('1.01', '1.1')", "0"),
            ("compare_versions('1.0.0', '1.0.1')", "-1"),
        ],
        "reference": '''
def compare_versions(a, b):
    pa = [int(x) for x in a.split(".")]
    pb = [int(x) for x in b.split(".")]
    for i in range(max(len(pa), len(pb))):
        va = pa[i] if i < len(pa) else 0
        vb = pb[i] if i < len(pb) else 0
        if va < vb:
            return -1
        if va > vb:
            return 1
    return 0
''',
    },
    {
        "id": "csv_split",
        "filename": "csv_split.py",
        "func_name": "split_csv_line",
        "desc": (
            "Build a Python module with a function split_csv_line(line) that splits one line of "
            "CSV into a list of field strings. A field wrapped in double quotes may contain commas "
            "and doubled quotes: inside a quoted field, '\"\"' means one literal quote character. "
            "Quotes are removed from the result. Unquoted fields are taken as-is with no trimming. "
            "split_csv_line('') returns ['']."
        ),
        "tests": [
            ("split_csv_line('a,b,c')", "['a','b','c']"),
            ("split_csv_line('')", "['']"),
            ("split_csv_line('a,\"b,c\",d')", "['a','b,c','d']"),
            ("split_csv_line('\"say \"\"hi\"\"\",x')", "['say \"hi\"','x']"),
            ("split_csv_line('a,,b')", "['a','','b']"),
        ],
        "reference": '''
def split_csv_line(line):
    fields = []
    cur = []
    i = 0
    in_quotes = False
    while i < len(line):
        ch = line[i]
        if in_quotes:
            if ch == '"':
                if i + 1 < len(line) and line[i + 1] == '"':
                    cur.append('"')
                    i += 2
                    continue
                in_quotes = False
            else:
                cur.append(ch)
        else:
            if ch == '"':
                in_quotes = True
            elif ch == ",":
                fields.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        i += 1
    fields.append("".join(cur))
    return fields
''',
    },
    {
        "id": "binary_gap",
        "filename": "binary_gap.py",
        "func_name": "binary_gap",
        "desc": (
            "Build a Python module with a function binary_gap(n) that returns the length of the "
            "longest run of consecutive zeros in the binary representation of the positive integer "
            "n that is bounded by a 1 on both sides. If there is no such run, return 0. "
            "binary_gap(9) is 2 because 9 is 1001. binary_gap(0) returns 0."
        ),
        "tests": [
            ("binary_gap(9)", "2"),
            ("binary_gap(0)", "0"),
            ("binary_gap(529)", "4"),
            ("binary_gap(20)", "1"),
            ("binary_gap(15)", "0"),
        ],
        "reference": '''
def binary_gap(n):
    if n <= 0:
        return 0
    bits = bin(n)[2:]
    best = 0
    cur = None
    for ch in bits:
        if ch == "1":
            if cur is not None:
                best = max(best, cur)
            cur = 0
        elif cur is not None:
            cur += 1
    return best
''',
    },
]


# ─── Validation ─────────────────────────────────────────────────────────────

def validate(tasks=None, verbose=True):
    """Run every task's reference implementation against its own tests.

    Returns (n_ok, failures). A failure here means a task's expected value is
    wrong, which would be recorded as a model failure during calibration and
    would corrupt every statistic derived from it.
    """
    import os
    import tempfile
    import _arch_skel_hard as h

    tasks = tasks if tasks is not None else FUNCTION_TASKS
    ok, failures = 0, []
    seen_ids, seen_files = set(), set()
    for t in tasks:
        for field in ("id", "filename", "func_name", "desc", "tests"):
            if not t.get(field):
                failures.append(f"{t.get('id', '?')}: missing field {field}")
        if t["id"] in seen_ids:
            failures.append(f"{t['id']}: duplicate id")
        if t["filename"] in seen_files:
            failures.append(f"{t['id']}: duplicate filename {t['filename']}")
        seen_ids.add(t["id"])
        seen_files.add(t["filename"])
        if t["func_name"] not in t["desc"]:
            failures.append(f"{t['id']}: desc never names {t['func_name']}")
        ref = t.get("reference")
        if not ref:
            failures.append(f"{t['id']}: no reference implementation to verify against")
            continue
        with tempfile.TemporaryDirectory() as td:
            passed, total, fails = h.test_function_code(ref, t, td)
        if passed == total:
            ok += 1
            if verbose:
                print(f"  ok    {t['id']:<24} {passed}/{total}")
        else:
            failures.append(f"{t['id']}: reference passed only {passed}/{total} -- "
                            + "; ".join(fails)[:300])
            if verbose:
                print(f"  FAIL  {t['id']:<24} {passed}/{total}")
    return ok, failures


if __name__ == "__main__":
    import sys
    print(f"Validating {len(FUNCTION_TASKS)} tasks in the bank...")
    ok, failures = validate()
    print()
    if failures:
        print(f"{len(failures)} problem(s):")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print(f"All {ok} tasks validated: every expected value matches its reference.")
