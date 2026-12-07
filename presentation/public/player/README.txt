HLS.js 1.7.3, vendored unchanged from its official npm release:
https://registry.npmjs.org/hls.js/-/hls.js-1.7.3.tgz
Source: https://github.com/video-dev/hls.js

hls-LICENSE.txt contains the upstream copyright notice.
Apache-2.0.txt contains the license text.

prelim-video.js initializes adaptive playback for prelim-video.html.
The HTML data-hls and data-fallback URLs identify the HLS manifest and
compressed MP4 fallback. Captions are burned into both media versions.

final-video.js initializes adaptive playback for final-video.html, the
final results film. It streams only: there is no MP4 fallback or file
link, the native controls hide their download button and the video's
context menu is off. final-v1/ holds its playlists; each rendition is one
MPEG-TS file in the comp5801-media Blob store, read by byte range and kept
under the CDN's 512 MB cache limit. Captions are burned into the media.
