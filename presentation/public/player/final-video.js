(() => {
  'use strict';

  // Streams only: there is no file link, the native controls hide their download button
  // (controlslist="nodownload"), and the video's context menu, which offers "Save video as", is off.
  const video = document.getElementById('final-video');
  const qualityControl = document.getElementById('quality-control');
  const quality = document.getElementById('video-quality');
  const status = document.getElementById('playback-status');
  const manifestUrl = video.dataset.hls;
  let hls = null;
  let mediaRecoveryAttempted = false;
  Object.defineProperty(window, 'finalHls', { get: () => hls });

  video.addEventListener('contextmenu', (event) => event.preventDefault());
  const fail = () => { status.hidden = false; };
  video.addEventListener('error', () => { if (!hls) fail(); });

  const nativeHls = video.canPlayType('application/vnd.apple.mpegurl');
  const useAppleNativeHls = nativeHls && navigator.vendor === 'Apple Computer, Inc.';

  // Apple browsers use their native HLS implementation. Other MSE browsers use
  // HLS.js: Chromium's partial native HLS support cannot play these TS ranges.
  if (useAppleNativeHls) {
    video.dataset.playbackMode = 'native-hls';
    video.src = manifestUrl;
  } else if (window.Hls && window.Hls.isSupported()) {
    hls = new window.Hls({
      startLevel: 0,
      capLevelToPlayerSize: true,
      abrEwmaDefaultEstimate: 800000,
      abrBandWidthFactor: 0.8,
      abrBandWidthUpFactor: 0.65,
      maxBufferLength: 30,
      maxMaxBufferLength: 60,
      backBufferLength: 30,
      lowLatencyMode: false,
    });
    video.dataset.playbackMode = 'hls';
    hls.on(window.Hls.Events.MANIFEST_PARSED, () => {
      const levels = hls.levels.map((level, index) => ({ height: level.height, index }));
      levels.sort((a, b) => b.height - a.height);
      levels.forEach(({ height, index }) => quality.add(new Option(`${height}p`, String(index))));
      qualityControl.hidden = levels.length < 2;
    });
    quality.addEventListener('change', () => {
      // Switch at a fragment boundary while preserving the playback position.
      if (hls) hls.nextLevel = Number(quality.value);
    });
    hls.on(window.Hls.Events.ERROR, (_event, data) => {
      if (!data.fatal) return;
      if (data.type === window.Hls.ErrorTypes.MEDIA_ERROR && !mediaRecoveryAttempted) {
        mediaRecoveryAttempted = true;
        hls.recoverMediaError();
      } else {
        // Fatal network errors have already exhausted the library's retries.
        fail();
      }
    });
    hls.loadSource(manifestUrl);
    hls.attachMedia(video);
  } else if (nativeHls) {
    video.dataset.playbackMode = 'native-hls';
    video.src = manifestUrl;
  } else {
    fail();
  }
})();
