// Integer certificate for the one-bit K4 experiment. See ENUMERATION.md.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <utility>
#include <vector>

using Mask = unsigned;
using Partition = std::array<Mask, 4>;
constexpr std::array<std::pair<int, int>, 6> edges{{
    {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}
}};

// Enumerate unlabeled four-cell partitions. In each step the least
// remaining element belongs to the next cell, so labels never repeat.
template <class Visit>
void partitions(int elements, Visit visit) {
    const Mask all = (1u << elements) - 1;
    const Mask first = all & (all - 1);
    for (Mask bcd = first; bcd; bcd = (bcd - 1) & first) {
        const Mask second = bcd & (bcd - 1);
        for (Mask cd = second; cd; cd = (cd - 1) & second) {
            const Mask third = cd & (cd - 1);
            for (Mask d = third; d; d = (d - 1) & third)
                visit(Partition{all ^ bcd, bcd ^ cd, cd ^ d, d});
        }
    }
}

// A lower bound on 5 n h_2(k/n), including the empty cell.
int mass(int n, int k) {
    const int r = std::min(k, n - k);
    return std::min(16 * r, 3 * n + 4 * r);
}

struct Cell {
    int size = 0;
    std::array<int, 4> ones{};
    std::array<int, 4> entropy{};
    int total = 0;
};

// Prefix cell masks index four-bit inputs x = 0,...,15.
std::vector<Cell> prefix_cells() {
    std::vector<Cell> cells(1u << 16);
    for (Mask mask = 0; mask < cells.size(); ++mask) {
        auto& cell = cells[mask];
        for (int x = 0; x < 16; ++x) {
            if (!(mask & (1u << x))) continue;
            ++cell.size;
            for (int i = 0; i < 4; ++i) cell.ones[i] += (x >> i) & 1;
        }
        for (int i = 0; i < 4; ++i) {
            cell.entropy[i] = mass(cell.size, cell.ones[i]);
            cell.total += cell.entropy[i];
        }
    }
    return cells;
}

// Target = 7/24. Sum the six edge costs before dividing by 6 * 4.
// Each prefix entropy is scaled by 5 * 16. Each final entropy by 5 * 32.
constexpr int prefix_scale = 5 * 16;
constexpr int final_scale = 5 * 32;

bool pruned(const Partition& p, const std::vector<Cell>& cells) {
    int total = 0;
    for (Mask s : p) total += cells[s].total;
    if (3 * total >= 7 * prefix_scale) return true;  // Each vertex has degree 3.

    std::array<int, 4> h{};
    for (Mask s : p)
        for (int i = 0; i < 4; ++i) h[i] += cells[s].entropy[i];
    int bound = 0;
    for (auto [i, j] : edges) bound += std::max(prefix_scale, h[i] + h[j]);
    return bound >= 7 * prefix_scale;
}

// For each public edge, try every final partition of the eight pairs (S,Y).
// Counts are over the 32 equally likely (X,Y) strings, since S may be biased.
int final_bound(const Partition& p, const std::vector<Cell>& cells,
                const std::vector<Partition>& finals) {
    std::array<std::array<int, 256>, 6> cost{};
    for (Mask mask = 1; mask < 256; ++mask) {
        int n = 0, y = 0;
        std::array<int, 4> ones{};
        for (int s = 0; s < 4; ++s) {
            for (int bit = 0; bit < 2; ++bit) {
                if (!(mask & (1u << (2 * s + bit)))) continue;
                const auto& cell = cells[p[s]];
                n += cell.size;
                y += bit * cell.size;
                for (int i = 0; i < 4; ++i) ones[i] += cell.ones[i];
            }
        }
        for (int e = 0; e < 6; ++e) {
            auto [i, j] = edges[e];
            cost[e][mask] = mass(n, ones[i]) + mass(n, ones[j]) + 2 * mass(n, y);
        }
    }
    int sum = 0;
    for (const auto& row : cost) {
        int best = 4 * final_scale;
        for (const auto& f : finals) {
            const auto [a, b, c, d] = f;
            best = std::min(best, row[a] + row[b] + row[c] + row[d]);
        }
        sum += best;
    }
    return sum;
}

int main() {
    const auto cells = prefix_cells();
    std::vector<Partition> finals;
    partitions(8, [&](const Partition& p) { finals.push_back(p); });
    std::uint64_t prefixes = 0, expanded = 0;
    int lowest = 24 * final_scale;
    partitions(16, [&](const Partition& p) {
        ++prefixes;
        if (pruned(p, cells)) return;
        ++expanded;
        lowest = std::min(lowest, final_bound(p, cells, finals));
    });

    std::cout << "K4, one-bit records, two state bits\n"
              << "Prefix partitions: " << prefixes << '\n'
              << "Pruned by prefix bounds: " << prefixes - expanded << '\n'
              << "Expanded prefix partitions: " << expanded << '\n'
              << "Final partitions per edge: " << finals.size() << '\n'
              << "Final partitions checked across all six edges: "
              << expanded * 6 * finals.size() << '\n'
              << "Lowest expanded lower bound: " << lowest << "/" << 24 * final_scale << '\n'
              << "Required lower bound: " << 7 * final_scale << "/" << 24 * final_scale << '\n';
    if (prefixes != 171798901 || finals.size() != 1701 || lowest < 7 * final_scale) {
        std::cerr << "Certificate failed.\n";
        return 1;
    }
    std::cout << "Certified lower bound: 7/24 bits per query\n";
}
