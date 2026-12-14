# Plan: VTSBrowse Toponymy — remaining signpost work

> **Background.** The signpost infrastructure is live (Phase 1: no-LLM,
> zero-shot-tag texts). `vtscore/projection/signpost_texts.py` computes and
> caches one text per media on the media dict (persisted in the dataset
> pickle; audio = CLAP top-5 AudioSet-527 tags, image = SigLIP top-5
> OpenImages-600 tags, text = content — providers are registered per media
> type); `signpost_build.py` wraps the Tutte Institute `toponymy` library
> (5-D cosine clusterable UMAP, `base_min_cluster_size ∝ n`, `KeyphraseNamer`
> no-LLM namer) and flattens the fitted topic tree into a `RegionLabelSet`
> (medoid anchors in the frozen layout, coarsest layer at zoom band 0);
> `signpost_prep.py` orchestrates texts → fit → cache and is hooked into all
> three build paths — the opt-in ingest stage (texts cached **before** the
> registry pickle write; rides the `build_projection` opt-in), the lazy
> Browse build, and the Find→Browse subset build (in-memory only).
> Full-dataset label sets persist in the dataset container next to the
> projection, stamped with a `labeler_signature`
> (`namer|texts_provider:embedder|toponymy=version`) and served only over a
> matching `projection_id` + signature. `toponymy==0.5.2` installs
> `--no-deps`; why, and what guards it, is in `docs/SETUP.md` ("Packages
> installed without their dependency pins").
> Decision evidence lives in the experiment reports:
> **`docs/experiments/2026-07-12-toponymy-audio-signposts/`** and
> **`docs/experiments/2026-07-12-toponymy-image-signposts/`**, with reusable
> frameworks at `scripts/experiments/toponymy_{audio,image}/`.
> **Image signposts are switched off** (#5741): `_SIGNPOSTS_OFF` in
> `signpost_texts.py` vetoes every image sign, tags, captions and ground truth
> alike, because the tag signs read poorly and slowed every image Browse open.
> The image providers stay registered for a revival.
> **Speech is not transcribed** (#5804, closed not planned): Browse lays
> speech datasets out in the CLAP map, which is near-random for them
> (ARI 0.05), and that is accepted. Routing speech to Whisper/ASR transcripts,
> as the audio report recommends, is ruled out; do not re-propose it.

Every open item is now an issue; this plan keeps the Background above and the
order the issues belong in.

## Phase 2 — real LLM namers + labeler settings

<!-- item-sep -->

- [ ] #5797 — Selectable LLM namer with keyphrase fallback, reported in projection meta

<!-- item-sep -->

- [ ] #5799 — LLM namer: 'preserve exact terms' instruction, re-measured

<!-- item-sep -->

- [ ] #5800 — LLM namer: detail-level sweep for signs of six words or fewer

<!-- item-sep -->

- [ ] #5801 — Async/batch LLM namers for 20k+ item datasets

<!-- item-sep -->

## Phase 3 — richer `object_to_text` providers

<!-- item-sep -->

The image (`Qwen2.5-VL-3B`) and audio (`MU-NLPC/whisper-small-audio-captioning`)
captioners exist opt-in (`vtscore/projection/signpost_captioners.py`, behind the
`browse_signpost_captioner` setting, falling back to tags); the first two items
below are the validation owed before either becomes the default.

<!-- item-sep -->

- [ ] #5802 — Audio captioner: validate, then make it the default

<!-- item-sep -->

- [ ] #5803 — Image VLM captioner: validate, then make it the default (the way back for image signposts)

<!-- item-sep -->

<!-- item-sep -->

- [ ] #5805 — Vocab-filtering ablation: drop music-genre tags for non-music audio

<!-- item-sep -->

## Pipeline follow-ups

<!-- item-sep -->

- [ ] #5806 — Post-hoc text persistence after a lazy Browse build

<!-- item-sep -->

- [ ] #5798 — Scale run at ~20k items

<!-- item-sep -->
