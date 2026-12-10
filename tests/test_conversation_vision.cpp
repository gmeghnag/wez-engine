// Host unit tests (no GPU): prefix reuse with images. Two prompts that differ only in an image
// have identical tokens (the image is a run of <|image_pad|>), so the session store and the
// conversation cache must clip the reusable prefix at the first image whose hash differs, and a
// restore must put back the snapshot's mRoPE delta.
#include "core/model_dims.h"
#include "engine/conversation_cache.h"
#include "engine/session.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::engine;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

constexpr std::int32_t kImageOffset = 12;  // first <|image_pad|>
constexpr std::int32_t kImageTokens = 16;  // 8x8 patches after 2x2 merge
constexpr std::uint64_t kHashRed    = 0x1111;
constexpr std::uint64_t kHashBlue   = 0x2222;

// system/user text, <|vision_start|>, kImageTokens pads, <|vision_end|>, question, then `tail`.
std::vector<std::int32_t> chat(std::initializer_list<std::int32_t> tail) {
    std::vector<std::int32_t> t;
    for (std::int32_t i = 0; i < kImageOffset - 1; ++i) t.push_back(1000 + i);
    t.push_back(dims::kVisionStartToken);
    for (std::int32_t i = 0; i < kImageTokens; ++i) t.push_back(dims::kImagePadToken);
    t.push_back(dims::kVisionEndToken);
    for (std::int32_t i = 0; i < 10; ++i) t.push_back(2000 + i);  // "what is in the image?"
    t.insert(t.end(), tail);
    return t;
}

std::vector<VisionSpan> image(std::uint64_t hash) {
    return {VisionSpan{kImageOffset, kImageTokens, hash}};
}

// Snapshots of a parked conversation: before the image (delta 0), after it, at the end.
std::vector<SessionStore::Entry> snapshots(std::int32_t end, std::int32_t delta) {
    std::vector<SessionStore::Entry> e;
    e.push_back(SessionStore::Entry{.position = 8, .rope_delta = 0});
    e.push_back(SessionStore::Entry{.position = kImageOffset + kImageTokens + 4, .rope_delta = delta});
    e.push_back(SessionStore::Entry{.position = end, .rope_delta = delta});
    return e;
}

void test_vision_safe_prefix() {
    const auto red   = image(kHashRed);
    const auto blue  = image(kHashBlue);
    const auto seq   = chat({3000, 3001});
    const auto again = chat({3000, 3001, 3002});
    const std::size_t lcp = common_prefix(seq, again);
    require(lcp == seq.size(), "token prefix covers the image");
    require(reusable_prefix(seq, red, again, red) == lcp, "same image: full prefix reused");
    require(reusable_prefix(seq, red, again, blue) == std::size_t(kImageOffset),
            "different image: prefix clipped at the image");
    require(reusable_prefix(seq, red, again, {}) == std::size_t(kImageOffset),
            "image only in the cached sequence: clipped at it");
    require(reusable_prefix(seq, {}, again, blue) == std::size_t(kImageOffset),
            "image only in the prompt: clipped at it");
    // An image past the common prefix does not shorten it.
    const std::vector<VisionSpan> late{VisionSpan{40, 4, kHashRed}};
    const std::vector<VisionSpan> late_other{VisionSpan{40, 4, kHashBlue}};
    require(vision_safe_prefix(30, late, late_other) == 30, "difference past the prefix ignored");
    // Same pixels, different size (another resize) is a different image.
    const std::vector<VisionSpan> bigger{VisionSpan{kImageOffset, kImageTokens * 4, kHashRed}};
    require(vision_safe_prefix(lcp, red, bigger) == std::size_t(kImageOffset),
            "different token count: clipped");
    // Hash 0 means "no identity" (uncached): it never matches, not even another hash 0.
    const auto unknown = image(0);
    require(reusable_prefix(seq, unknown, again, unknown) == std::size_t(kImageOffset),
            "hash 0 on both sides: clipped at the image");
    require(reusable_prefix(seq, unknown, again, red) == std::size_t(kImageOffset),
            "hash 0 vs a real hash: clipped at the image");
    std::cout << "  vision_safe_prefix ok\n";
}

void test_parked_conversations() {
    // Two parked chats with the same text and different images, each answered.
    const auto seq_red  = chat({3000, 3001, 3002});
    const auto seq_blue = chat({3000, 3001, 3002});
    require(seq_red == seq_blue, "the two chats are token-identical");
    const auto vis_red  = image(kHashRed);
    const auto vis_blue = image(kHashBlue);
    // The generation-end snapshot sits one below the sequence end: seq also holds the pending
    // anchor token (see session.h, reuse rule).
    const auto end      = std::int32_t(seq_red.size()) - 1;
    const auto snap_red  = snapshots(end, 7);
    const auto snap_blue = snapshots(end, 9);

    // Only the red chat is parked; the next prompt continues the blue one.
    {
        const std::vector<ParkedCandidate> only_red{{seq_red, vis_red, snap_red}};
        const auto prompt = chat({3000, 3001, 3002, 4000});
        const ParkedMatch m = match_parked(only_red, prompt, vis_blue);
        require(m.position > 0 && m.position < kImageOffset,
                "other image: only the text before the image is reused");
        require(snap_red[m.entry].rope_delta == 0, "pre-image snapshot carries delta 0");
        const ParkedMatch same = match_parked(only_red, prompt, vis_red);
        require(same.position == end, "same image: the whole parked chat is reused");
        require(snap_red[same.entry].rope_delta == 7, "the matched snapshot carries its delta");
    }
    // Both parked: each continuation finds its own chat.
    {
        const std::vector<ParkedCandidate> both{{seq_red, vis_red, snap_red},
                                                {seq_blue, vis_blue, snap_blue}};
        const auto prompt = chat({3000, 3001, 3002, 4000});
        const ParkedMatch to_blue = match_parked(both, prompt, vis_blue);
        require(to_blue.index == 1 && to_blue.position == end, "blue continuation -> blue chat");
        require(both[to_blue.index].entries[to_blue.entry].rope_delta == 9, "blue delta");
        const ParkedMatch to_red = match_parked(both, prompt, vis_red);
        require(to_red.index == 0 && to_red.position == end, "red continuation -> red chat");
        // A text-only prompt with the same prefix must stop before either image.
        const ParkedMatch text_only = match_parked(both, prompt, {});
        require(text_only.position < kImageOffset, "text-only prompt: no image KV reused");
    }
    std::cout << "  parked conversations with images ok\n";
}

struct FakeRuntime {
    std::int32_t position   = -1;
    std::int32_t rope_delta = -1;
    void restore_from(const void*, std::int32_t p, const io::NgramHistory&, bool) { position = p; }
    void set_rope_delta(std::int32_t d) { rope_delta = d; }
};

void test_restore_sets_rope_delta() {
    const auto snaps = snapshots(40, 7);
    FakeRuntime rt;
    SessionStore::restore_entry(rt, snaps[2]);
    require(rt.position == 40 && rt.rope_delta == 7, "restore after the image sets its delta");
    SessionStore::restore_entry(rt, snaps[0]);
    require(rt.position == 8 && rt.rope_delta == 0, "restore before the image resets the delta");
    std::cout << "  restore_entry rope_delta ok\n";
}

} // namespace

int main() {
    std::cout << "conversation cache with images\n";
    test_vision_safe_prefix();
    test_parked_conversations();
    test_restore_sets_rope_delta();
    std::cout << "all ok\n";
    return 0;
}
