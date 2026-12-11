# Recovered video delivery tools

Source and compact audit metadata copied from the local `output/streaming-optimized` directory.

- `prepare-hls.py` prepares HLS outputs from the locally rendered 480p, 720p, and 1080p MP4s and writes playlists to the original presentation worktree.
- `verify-streaming.mjs` uses Playwright to audit the hosted player under network throttling and record playback evidence.
- JSON manifests and audit reports preserve the rendition metadata and the recorded baseline/streaming review.

The source scripts include machine-specific Windows paths and refer to media outputs that are not archived here. The `.ts` HLS payloads, MP4s, and screenshots were generated outputs and remain local.
