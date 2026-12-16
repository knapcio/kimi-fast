#pragma once

#include <string>

namespace kimi {

// `--verbs` holds exactly two entries, `<dev0>[:<gid>],<dev1>[:<gid>]`. A missing rail-0 index means 3
// and a missing rail-1 index means rail 0's. An index is a decimal 0..255 (the QP source GID index is
// 8-bit).
struct VerbsRails {
    std::string dev[2];
    int gid[2] = {3, 3};
};

inline bool parse_gid_index(const std::string& s, int& out) {
    if (s.empty() || s.size() > 3u) return false;
    int v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + (c - '0');
    }
    if (v > 255) return false;
    out = v;
    return true;
}

inline bool parse_verbs(const std::string& csv, VerbsRails& out, std::string& err) {
    const size_t comma = csv.find(',');
    if (comma == std::string::npos || csv.find(',', comma + 1) != std::string::npos) {
        err = "expected exactly two entries <dev0>[:<gid>],<dev1>[:<gid>]";
        return false;
    }
    const std::string entries[2] = {csv.substr(0, comma), csv.substr(comma + 1)};
    bool has_gid1 = false;
    for (int r = 0; r < 2; r++) {
        const size_t colon = entries[r].find(':');
        out.dev[r] = entries[r].substr(0, colon);
        if (out.dev[r].empty()) {
            err = "empty device name in \"" + entries[r] + "\"";
            return false;
        }
        if (colon == std::string::npos) continue;
        if (!parse_gid_index(entries[r].substr(colon + 1), out.gid[r])) {
            err = "GID index in \"" + entries[r] + "\" must be a decimal number 0..255";
            return false;
        }
        if (r == 1) has_gid1 = true;
    }
    if (!has_gid1) out.gid[1] = out.gid[0];
    return true;
}

}  // namespace kimi
