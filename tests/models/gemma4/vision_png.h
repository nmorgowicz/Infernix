#pragma once

// Test image bytes.

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

// A solid-colour RGB PNG (stored deflate blocks, no compression): two of the same geometry and different colour have
// identical placeholder ids and different patches.
[[maybe_unused]] std::vector<std::uint8_t> solid_png(std::uint32_t width, std::uint32_t height, std::uint8_t r, std::uint8_t g,
                                    std::uint8_t b) {
    std::vector<std::uint8_t> out = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    std::uint32_t table[256];
    for (std::uint32_t n = 0; n < 256; ++n) {
        std::uint32_t c = n;
        for (int k = 0; k < 8; ++k) { c = (c & 1U) != 0 ? 0xedb88320U ^ (c >> 1U) : c >> 1U; }
        table[n] = c;
    }
    const auto be32 = [](std::vector<std::uint8_t>& to, std::uint32_t v) {
        for (int shift = 24; shift >= 0; shift -= 8) { to.push_back(static_cast<std::uint8_t>(v >> shift)); }
    };
    const auto chunk = [&](const char* type, const std::vector<std::uint8_t>& data) {
        be32(out, static_cast<std::uint32_t>(data.size()));
        std::vector<std::uint8_t> body(type, type + 4);
        body.insert(body.end(), data.begin(), data.end());
        std::uint32_t crc = 0xffffffffU;
        for (const std::uint8_t byte : body) { crc = table[(crc ^ byte) & 0xffU] ^ (crc >> 8U); }
        out.insert(out.end(), body.begin(), body.end());
        be32(out, crc ^ 0xffffffffU);
    };
    std::vector<std::uint8_t> header;
    be32(header, width);
    be32(header, height);
    header.insert(header.end(), {8, 2, 0, 0, 0});
    chunk("IHDR", header);
    std::vector<std::uint8_t> raw;
    for (std::uint32_t y = 0; y < height; ++y) {
        raw.push_back(0);
        for (std::uint32_t x = 0; x < width; ++x) { raw.insert(raw.end(), {r, g, b}); }
    }
    std::vector<std::uint8_t> z = {0x78, 0x01};
    std::uint32_t a = 1, s = 0;
    for (const std::uint8_t byte : raw) { a = (a + byte) % 65521U; s = (s + a) % 65521U; }
    for (std::size_t at = 0; at < raw.size(); at += 65535) {
        const std::size_t n = std::min<std::size_t>(65535, raw.size() - at);
        z.push_back(at + n == raw.size() ? 1 : 0);
        z.push_back(static_cast<std::uint8_t>(n & 0xffU));
        z.push_back(static_cast<std::uint8_t>(n >> 8U));
        z.push_back(static_cast<std::uint8_t>(~n & 0xffU));
        z.push_back(static_cast<std::uint8_t>((~n >> 8U) & 0xffU));
        z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(at),
                 raw.begin() + static_cast<std::ptrdiff_t>(at + n));
    }
    be32(z, (s << 16U) | a);
    chunk("IDAT", z);
    chunk("IEND", {});
    return out;
}

} // namespace
