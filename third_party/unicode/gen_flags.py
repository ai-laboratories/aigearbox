#!/usr/bin/env python3
"""Writes unicode_flags.c from llama.cpp's src/unicode-data.cpp: Unicode's category of every codepoint range, the codepoints that
are whitespace, each codepoint's lower case and each range's NFD (its base letter, for WordPiece's accents let go), the very tables
llama.cpp's tokenizers read, so AIGearbox's tokenizers make the same ids.
    python3 -I gen_flags.py <llama.cpp>/src/unicode-data.cpp > unicode_flags.c"""
import re
import sys

src = open(sys.argv[1], encoding="utf-8").read()


def block(name):
    start = src.index(name)
    return src[src.index("{", start) + 1:src.index("};", start)]


ranges = [(int(a, 16), int(b, 16)) for a, b in re.findall(r"\{0x([0-9A-Fa-f]+), 0x([0-9A-Fa-f]+)\}", block("unicode_ranges_flags"))]
space = [int(a, 16) for a in re.findall(r"0x([0-9A-Fa-f]+)", block("unicode_set_whitespace"))]
assert ranges[0][0] == 0 and ranges[-1][0] == 0x110000, "the ranges must run from 0 to 0x110000"
assert all(ranges[i][0] < ranges[i + 1][0] for i in range(len(ranges) - 1)), "the ranges must ascend"
space.sort()


def rows(values, fmt, per):
    return ",\n".join("    " + ", ".join(fmt % v for v in values[i:i + per]) for i in range(0, len(values), per))


print("/* Unicode's category of every codepoint range, and the codepoints that are whitespace, as llama.cpp's src/unicode-data.cpp")
print(" * (8e23278c7, MIT, LICENSE here) holds them; written by gen_flags.py from that file, never by hand. A range runs from its start")
print(" * to the next one's; its flags are llama.cpp's (0x01 undefined, 0x02 number, 0x04 letter, 0x08 separator, 0x10 mark,")
print(" * 0x20 punctuation, 0x40 symbol, 0x80 control). */")
print("#include <stdint.h>\n")
print("const int ag_ucd_n_ranges = %d;" % len(ranges))
print("const uint32_t ag_ucd_range_start[%d] = {\n%s\n};\n" % (len(ranges), rows([r[0] for r in ranges], "0x%06X", 8)))
print("const uint16_t ag_ucd_range_flags[%d] = {\n%s\n};\n" % (len(ranges), rows([r[1] for r in ranges], "0x%04X", 12)))
print("const int ag_ucd_n_whitespace = %d;" % len(space))
print("const uint32_t ag_ucd_whitespace[%d] = {\n%s\n};" % (len(space), rows(space, "0x%06X", 8)))

lower = [(int(a, 16), int(b, 16)) for a, b in re.findall(r"\{0x([0-9A-Fa-f]+), 0x([0-9A-Fa-f]+)\}", block("unicode_map_lowercase"))]
nfd = [tuple(int(x, 16) for x in m) for m in re.findall(r"\{0x([0-9A-Fa-f]+), 0x([0-9A-Fa-f]+), 0x([0-9A-Fa-f]+)\}", block("unicode_ranges_nfd"))]
lower.sort()
nfd.sort()
print("\n/* each codepoint's lower case, ascending by codepoint (llama.cpp's unicode_map_lowercase) */")
print("const int ag_ucd_n_lower = %d;" % len(lower))
print("const uint32_t ag_ucd_lower_from[%d] = {\n%s\n};\n" % (len(lower), rows([p[0] for p in lower], "0x%06X", 8)))
print("const uint32_t ag_ucd_lower_to[%d] = {\n%s\n};\n" % (len(lower), rows([p[1] for p in lower], "0x%06X", 8)))
print("/* each range's NFD, its base codepoint (llama.cpp's unicode_ranges_nfd: first, last, nfd), ascending */")
print("const int ag_ucd_n_nfd = %d;" % len(nfd))
print("const uint32_t ag_ucd_nfd_first[%d] = {\n%s\n};\n" % (len(nfd), rows([r[0] for r in nfd], "0x%06X", 8)))
print("const uint32_t ag_ucd_nfd_last[%d] = {\n%s\n};\n" % (len(nfd), rows([r[1] for r in nfd], "0x%06X", 8)))
print("const uint32_t ag_ucd_nfd_to[%d] = {\n%s\n};" % (len(nfd), rows([r[2] for r in nfd], "0x%06X", 8)))
