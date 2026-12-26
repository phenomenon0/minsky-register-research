---
zoom_level: 3
parent: "[[Turn the query and leave the keys still]]"
prerequisites:
  - "[[Turn the query and leave the keys still]]"
children:
  - "[[When compression changes predictions]]"
sources:
  - geometry
  - turn
takeaway: "Moving a whole passage preserves its internal positions while deleting a word can change everything that followed it."
epistemic_tier: "THEORY-SOURCE"
---

# Why moving text differs from deleting it

Suppose you cut a 30-token digression out of the middle of a saved prompt and slide the closing paragraph leftward by 30 positions to close the gap. Can a rotation of the saved keys make the remaining tokens behave as if the digression had never existed?

![[Why moving text differs from deleting it.svg]]

*Shifting an intact block of tokens together preserves every internal distance, so an orthogonal rotation leaves attention scores unchanged; cutting out an interior segment changes the positions cleanly, but leaves the deleted segment's causal influence baked into every later representation.*

Rotary position embeddings encode each token's index through block-diagonal two-by-two orthogonal rotations. Because rotation matrices form a group, rotating a query at position $i + 24$ against a key at position $j + 24$ depends only on their difference, $(i + 24) - (j + 24) = i - j$. Moving an entire passage forward or backward by 24 slots, or reading a shared prefix from two differently shifted draft branches, is an exact symmetry of the dot product. On an RTX 3090 running Gemma-4 26B with seeded layer-zero inputs, counter-rotating two branch queries by offsets $+24$ and $+96$ left all 1,572,864 saved key bytes untouched and matched physically rebased keys within a maximum absolute error of $2.421439 \times 10^{-8}$.

Deleting an interior passage breaks a deeper assumption than position indexing. During the original forward pass, every token in the trailing paragraph attended to the middle digression across all 30 layers, mixing the digression's values into its own hidden states and saved keys. Re-indexing or rotating the trailing keys fixes their positional coordinates, yet their stored vectors still carry the semantic carbon mark of the deleted text: the saved representation of suffix $C$ after $(A, B, C)$ does not equal its representation after $(A, C)$.

Exact zero-write query rotation therefore applies strictly to shared prefixes and uniform block shifts where causal history is intact. Excising an interior span without recomputing the trailing suffix is an approximation whose error grows whenever later tokens relied on the removed words, and any further lossy compression of those saved states must be tested rather than assumed harmless.

## Zoom in

- [[When compression changes predictions]]

## Evidence

- `geometry` · [classics_minsky_feynman_math.md](../../dossiers/classics_minsky_feynman_math.md#L303) (§4.1 orthogonal group homomorphism), [frontier_arxiv_twitter.md](../../dossiers/frontier_arxiv_twitter.md#L22) (§§1.1–1.2)
- `turn` · [w3_inv_qrot_rtx3090_receipt.json](../../receipts/w3-join-hogwild/w3_inv_qrot_rtx3090_receipt.json) (`ef188c83`: `test_gemma4_join_hogwild.c` lines 1314–1463; `8cc5f3bc`: `llb_kv_view.h`)

> **Up** · [[Turn the query and leave the keys still]]
> **Prerequisites** · [[Turn the query and leave the keys still]]
> **Built From** · [[Turn the query and leave the keys still]]
> **Next** · [[Check that a probe leaves the draft intact]]
