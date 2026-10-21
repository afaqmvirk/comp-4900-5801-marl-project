(() => {
  'use strict';

  const video = document.getElementById('presentation-video');
  const qualityControl = document.getElementById('quality-control');
  const quality = document.getElementById('video-quality');
  const status = document.getElementById('playback-status');
  const manifestUrl = video.dataset.hls;
  const fallbackUrl = video.dataset.fallback;
  let hls = null;
  let fallbackActive = false;
  let switchingSource = false;
  let wantsPlayback = false;
  let mediaRecoveryAttempted = false;
  Object.defineProperty(window, 'prelimHls', { get: () => hls });

  video.addEventListener('play', () => { wantsPlayback = true; });
  video.addEventListener('pause', () => {
    if (!switchingSource && !video.error) wantsPlayback = false;
  });

  function useMp4() {
    if (fallbackActive) return;
    const position = Number.isFinite(video.currentTime) ? video.currentTime : 0;
    const resume = wantsPlayback || !video.paused;
    switchingSource = true;
    fallbackActive = true;
    qualityControl.hidden = true;
    if (hls) {
      hls.destroy();
      hls = null;
    }
    video.dataset.playbackMode = 'mp4';
    video.addEventListener('loadedmetadata', () => {
      if (position > 0 && Number.isFinite(video.duration)) {
        video.currentTime = Math.min(position, Math.max(0, video.duration - 0.1));
      }
      switchingSource = false;
      if (resume) video.play().catch(() => {});
    }, { once: true });
    video.src = fallbackUrl;
    video.load();
  }

  video.addEventListener('error', () => {
    if (fallbackActive) {
      switchingSource = false;
      status.hidden = false;
    } else if (!switchingSource && !hls) {
      useMp4();
    }
  });

  const nativeHls = video.canPlayType('application/vnd.apple.mpegurl');
  const useAppleNativeHls = nativeHls && navigator.vendor === 'Apple Computer, Inc.';

  // Apple browsers use their native HLS implementation. Other MSE browsers use
  // HLS.js: Chromium's partial native HLS support cannot play these TS ranges.
  if (useAppleNativeHls) {
    video.dataset.playbackMode = 'native-hls';
    video.src = manifestUrl;
  } else if (window.Hls && window.Hls.isSupported()) {
    try {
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
        levels.forEach(({ height, index }) => {
          quality.add(new Option(`${height}p`, String(index)));
        });
        qualityControl.hidden = levels.length < 2;
      });
      quality.addEventListener('change', () => {
        // Switch at a fragment boundary while preserving the playback position.
        if (hls) hls.nextLevel = Number(quality.value);
      });
      hls.on(window.Hls.Events.ERROR, (_event, data) => {
        if (!data.fatal) return;
        if (data.type === window.Hls.ErrorTypes.MEDIA_ERROR && video.error && !mediaRecoveryAttempted) {
          mediaRecoveryAttempted = true;
          hls.recoverMediaError();
        } else {
          // Fatal network errors have already exhausted the library's retries.
          useMp4();
        }
      });
      hls.loadSource(manifestUrl);
      hls.attachMedia(video);
    } catch {
      useMp4();
    }
  } else if (nativeHls) {
    video.dataset.playbackMode = 'native-hls';
    video.src = manifestUrl;
  } else {
    useMp4();
  }
})();
