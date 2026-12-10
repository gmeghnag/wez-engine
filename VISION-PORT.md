# Vision port: native Qwen4-VL vision into wez-engine

Branch `feat/vision`, based on wez-engine `cc4de7a` ("compat: accept OpenAI reasoning_effort=medium").

## Source

qwengine (github.com/satellitedown/qwengine) pull request #1, "native Qwen4-VL vision",
head `96beb1ae9ff8bf5994169333ba388eafddbcff44` on base `8123f93`. Apache-2.0, like this repo;
`third_party/stb` (stb_image, MIT / public domain) comes with it and is listed in `NOTICE`.

wez-engine and qwengine share an origin (wez's first commit `674cd9b`, "base: pickle-engine
8279d33 baseline", is close to qwengine's tree) but no git history, so the port is a file-level
three-way merge: base = qwengine `8123f93`, ours = wez `cc4de7a`, theirs = PR #1 `96beb1a`.

## What was ported

1. **Copied unchanged** (10 new files): `src/kernels/vision/{CMakeLists.txt,vision.cu,vision.h}`,
   `src/model/vision_encoder.{h,cpp}`, `src/text/image_processor.{h,cpp}`,
   `tests/test_vision.cu`, `third_party/stb/{LICENSE,stb_image.h}`; `NOTICE` gains the stb line.
2. **PR #1's edits applied** to files wez never changed: the interleaved 3D mRoPE
   (`mrope_section = [11, 11, 10]`) and decode `rope_delta` in `kernels/qsa/{qsa_common.cuh,
   qk_norm_rope.cu, kv_append.cu, qsa.h}` (new arguments default to "off": text-only calls are
   unchanged); image content parts in the OpenAI parser, the request translation and the chat
   template; image preprocessing, `<|image_pad|>` expansion and the 3D position table in the
   text frontend; `--no-vision`; workspace room for the per-chunk mRoPE table.
3. **Merged by hand** where both sides changed the file (`engine/engine.cpp`, `engine/session.h`,
   `kernels/qsa/indexer.cu`, `model/{CMakeLists.txt, forward.{h,cpp}, runtime.{h,cpp},
   step_graph.cpp, step_kernels.h}`, `text/chat_template.cpp`). Every wez change is kept:
   the pipelined prefill (PLE gather overlap, DFlash context only near the end), the prefill
   profiler, the screened lm_head, the snapshot copy-skip (`state_version`), the conversation
   cache. PR #1's lines that belong to qwengine features wez does not have (the "loop" adapter,
   VRAM-resident PLE history in the step input) were left out.

## What was changed relative to PR #1, and why

- **Conversation cache is image-aware** (wez only; PR #1 has no conversation cache). A parked
  conversation is picked by the longest common *token* prefix, and two different images give the
  same placeholder tokens, so a token-only match could restore the KV of the wrong image.
  Now every sequence, resident or parked, carries its `VisionSpan`s (`offset, count, hash`), and
  the reusable prefix is clipped at the first image that differs (`engine::reusable_prefix`,
  the same rule as PR #1's inline clip, now shared by the session store and the cache:
  `best_match`, the resume check and the "extends the last prompt" check).
  One rule is stricter than PR #1: an image hash of 0 ("uncached", no identity) never
  matches, not even another 0.
- **`rope_delta` travels with every snapshot.** PR #1 adds it to `SessionStore::Entry`; parked
  conversations move those entries, so they keep it. Every restore now goes through
  `SessionStore::restore_entry`, which sets it back, including the conversation-cache restore
  (PR #1's single store had only one restore site).
- **`rope_delta` is updated after every prefill chunk** (`ModelRuntime::prefill_chunk`), not only
  at the end of the prompt. Snapshots are taken at chunk boundaries during prefill; with the
  end-only update they recorded the delta the runtime had when the prefill started (0, or that
  of the restored prefix), not the delta of their own prefix. Today no path consumes that value
  (a snapshot past an image is only restored for a prompt with the same image, whose prefill
  sets the delta again), so this keeps every snapshot self-consistent rather than fixing an
  observed bug. At the end of the prompt the per-chunk value equals the frontend's
  `mrope_delta`.
- `StepInDev` keeps a 16-byte multiple with `rope_delta` + 3 pad words (wez's struct has no
  `ple_history`).
- Not changed (as in PR #1): the MTP drafter runs on plain 1D positions, and the DFlash draft is
  not position-corrected after an image. Both only propose tokens; the target verifies them with
  the right positions, so the effect is on acceptance rate, not on output.

## Tests

- `tests/test_vision.cu` (from PR #1, needs a GPU): image decode/resize/patchify, the ViT kernels
  against FP64 host references, 3D mRoPE and `rope_delta` in the QSA kernels, request parsing and
  `--no-vision`.
- `tests/test_conversation_vision.cpp` (new, host only): two token-identical chats that differ in
  the image never reuse each other's image KV (resident clip and parked-conversation match), the
  same image is reused in full, a text-only prompt stops before any image, and a restore sets the
  snapshot's `rope_delta`.

Build with tests and run them:

```sh
cmake --preset dev            # or: cmake --preset install -B build -DQWENGINE_BUILD_TESTS=ON
cmake --build build --parallel
./build/tests/test_conversation_vision
./build/tests/test_vision     # GPU
```

The served model needs the `model.visual.*` tensors in the checkpoint (vision loads when they
are present; `--no-vision` skips them and saves about 0.85 GiB of VRAM).
