/**
 * NeuroBreathe AI - Clinical Diagnostic Controller
 * Implements real-time PCM WAV audio recording, Maximum Phonation Time (MPT) calculation,
 * Chart.js spectral telemetry, preset calibration, and PredictCard rendering.
 */

const state = {
  currentTab: 'dashboard',
  
  // Respiratory Recording
  respRecording: false,
  respMediaStream: null,
  respProcessor: null,
  respPcmSamples: [],
  respPcmBlob: null,
  respAudioContext: null,
  respAnalyser: null,
  respAnimId: null,
  respStartTime: null,
  respTimerInterval: null,
  respSelectedFile: null,
  
  // Parkinson Phonation (MPT) Recording
  parkRecording: false,
  parkMediaStream: null,
  parkProcessor: null,
  parkPcmSamples: [],
  parkPcmBlob: null,
  parkAudioContext: null,
  parkAnalyser: null,
  parkAnimId: null,
  parkStartTime: null,
  parkTimerInterval: null,
  parkSelectedFile: null,

  // Multi-Modal Composite Diagnostics State
  respResults: {
    auscultation: null,
    spirometry: null,
    vitals: null
  },
  parkResults: {
    vocal: null,
    spiral: null
  },
  respComposite: null,
  parkComposite: null,

  // Visualizations
  respMfccChart: null,
  batchResults: null,

  // Clinician Auth & Diagnostic History State
  user: null,
  token: localStorage.getItem('nb_auth_token') || null,
  history: [],
  historyFilter: 'all',
  historySearchQuery: ''
};

document.addEventListener('DOMContentLoaded', async () => {
  if (window.lucide) {
    lucide.createIcons();
  }
  refreshMicrophoneDevices().catch(error => {
    console.warn('Could not list microphone inputs:', error);
  });
  if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
    navigator.mediaDevices.addEventListener('devicechange', () => {
      refreshMicrophoneDevices().catch(error => {
        console.warn('Could not refresh microphone inputs:', error);
      });
    });
  }
  await checkAuthOnLoad();
  setMicrophoneNoiseSuppression(localStorage.getItem('nb_noise_suppression') !== 'false');
  loadParkinsonPreset('healthy_female', false);
  initializeDefaultWeightageUI();

  // Close doctor report modal when clicking on backdrop or Esc key
  const modal = document.getElementById('report-modal');
  if (modal) {
    modal.addEventListener('click', (e) => {
      if (e.target === modal) closeDoctorReport();
    });
  }
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closeDoctorReport();
      closeAuthModal();
      closeUserDropdown();
    }
  });

  // Close auth modal when clicking on backdrop
  const authModal = document.getElementById('auth-modal');
  if (authModal) {
    authModal.addEventListener('click', (e) => {
      if (e.target === authModal) closeAuthModal();
    });
  }

  // Close user dropdown if clicking outside
  document.addEventListener('click', (e) => {
    const dropdown = document.getElementById('auth-user-dropdown');
    const dropdownBtn = document.getElementById('auth-user-dropdown-btn');
    if (dropdown && !dropdown.classList.contains('hidden')) {
      if (!dropdown.contains(e.target) && (!dropdownBtn || !dropdownBtn.contains(e.target))) {
        closeUserDropdown();
      }
    }
  });

  // Setup Respiratory Audio Dropzone drag-and-drop
  const dropzone = document.getElementById('resp-audio-dropzone');
  if (dropzone) {
    ['dragenter', 'dragover'].forEach(name => {
      dropzone.addEventListener(name, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.add('dropzone-active');
      });
    });
    ['dragleave', 'drop'].forEach(name => {
      dropzone.addEventListener(name, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove('dropzone-active');
      });
    });
    dropzone.addEventListener('drop', (e) => {
      const dt = e.dataTransfer;
      if (dt && dt.files && dt.files.length > 0) {
        handleAudioFileUpload(dt.files[0]);
      }
    });
  }
});

// Tab Routing
function switchTab(tabId) {
  // If user clicks a sub-test link, seamlessly map to parent Center and filter station
  let targetStation = null;
  if (tabId === 'spiral') {
    tabId = 'parkinson';
    targetStation = 'spiral';
  } else if (tabId === 'spirometry') {
    tabId = 'respiratory';
    targetStation = 'spiro';
  } else if (tabId === 'rppg') {
    tabId = 'respiratory';
    targetStation = 'rppg';
  }

  // Stop camera if leaving respiratory / rppg
  if (tabId !== 'respiratory' && window.rppgScanning) {
    stopRppgScan();
  }

  state.currentTab = tabId;

  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.classList.remove('active');
  });

  const activeBtn = document.getElementById(`nav-${tabId}`);
  if (activeBtn) {
    activeBtn.classList.add('active');
  }

  const tabs = ['dashboard', 'respiratory', 'parkinson', 'batch', 'history'];
  tabs.forEach(t => {
    const el = document.getElementById(`tab-${t}`);
    if (el) {
      el.classList.toggle('hidden', t !== tabId);
    }
  });

  if (tabId === 'history') {
    fetchAndRenderHistory();
  }

  if (tabId === 'parkinson') {
    setTimeout(initSpiralCanvas, 80);
    if (targetStation) {
      setTimeout(() => filterParkStation(targetStation), 60);
    }
  } else if (tabId === 'respiratory' && targetStation) {
    setTimeout(() => filterRespStation(targetStation), 60);
  }

  if (window.lucide) {
    lucide.createIcons();
  }
}

// =====================================================================
// UTILITY: Standards-Compliant 16-Bit PCM WAV Encoder
// Converts any Float32Array PCM samples directly into a pristine uncompressed WAV blob.
// =====================================================================
function encodePcmWav(float32Array, sampleRate) {
  const numChannels = 1;
  const bitDepth = 16;
  const dataLength = float32Array.length * 2;
  const buffer = new ArrayBuffer(44 + dataLength);
  const view = new DataView(buffer);

  function writeString(offset, string) {
    for (let i = 0; i < string.length; i++) {
      view.setUint8(offset + i, string.charCodeAt(i));
    }
  }

  writeString(0, 'RIFF');
  view.setUint32(4, 36 + dataLength, true);
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM Format
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numChannels * (bitDepth / 8), true);
  view.setUint16(32, numChannels * (bitDepth / 8), true);
  view.setUint16(34, bitDepth, true);
  writeString(36, 'data');
  view.setUint32(40, dataLength, true);

  let offset = 44;
  for (let i = 0; i < float32Array.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, float32Array[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }

  return new Blob([view], { type: 'audio/wav' });
}

// Global cross-compatibility aliases
window.encodePcmWav = encodePcmWav;
window.encodeWAV = encodePcmWav;

function audioBufferToPcmWav(audioBuffer) {
  return encodePcmWav(audioBuffer.getChannelData(0), audioBuffer.sampleRate);
}

async function createMicrophoneCapture(onAudioChunk) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error('Microphone access is unavailable. Open this app on localhost or HTTPS and allow microphone access.');
  }

  const selectedDeviceId = localStorage.getItem('nb_microphone_device') || '';
  const noiseSuppressionEnabled = localStorage.getItem('nb_noise_suppression') !== 'false';
  const audioConstraints = {
    channelCount: { ideal: 1 },
    echoCancellation: false,
    noiseSuppression: { ideal: noiseSuppressionEnabled },
    autoGainControl: true
  };
  if (selectedDeviceId) {
    audioConstraints.deviceId = { exact: selectedDeviceId };
  }

  const stream = await navigator.mediaDevices.getUserMedia({
    audio: audioConstraints,
    video: false
  });

  const audioTrack = stream.getAudioTracks()[0];
  if (!audioTrack || !audioTrack.enabled) {
    stream.getTracks().forEach(track => track.stop());
    throw new Error('No active microphone input was found. Check your microphone connection and browser permissions.');
  }

  let audioContext;
  try {
    await refreshMicrophoneDevices().catch(error => {
      console.warn('Could not refresh microphone inputs:', error);
    });
    const AudioContextConstructor = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextConstructor) {
      throw new Error('This browser does not support microphone audio capture. Try a current version of Chrome, Edge, or Firefox.');
    }

    audioContext = new AudioContextConstructor({ latencyHint: 'interactive' });
    if (audioContext.state === 'suspended') {
      await audioContext.resume();
    }

    const source = audioContext.createMediaStreamSource(stream);
    const analyser = audioContext.createAnalyser();
    analyser.fftSize = 1024;

    const processor = audioContext.createScriptProcessor(4096, 1, 1);
    processor.onaudioprocess = event => {
      onAudioChunk(new Float32Array(event.inputBuffer.getChannelData(0)));
      event.outputBuffer.getChannelData(0).fill(0);
    };

    source.connect(analyser);
    analyser.connect(processor);
    processor.connect(audioContext.destination);

    return { stream, audioContext, analyser, processor, sampleRate: audioContext.sampleRate };
  } catch (error) {
    stream.getTracks().forEach(track => track.stop());
    if (audioContext && audioContext.state !== 'closed') {
      await audioContext.close();
    }
    throw error;
  }
}

async function closeMicrophoneCapture(stream, processor, audioContext) {
  if (processor) {
    processor.disconnect();
    processor.onaudioprocess = null;
  }
  if (stream) {
    stream.getTracks().forEach(track => track.stop());
  }
  if (audioContext && audioContext.state !== 'closed') {
    await audioContext.close();
  }
}

function getRecordedPcm(chunks, sampleRate, inputType) {
  const sampleCount = chunks.reduce((total, chunk) => total + chunk.length, 0);
  if (sampleCount === 0) {
    throw new Error(`No input was captured. ${getPleaseProvideInputMessage(inputType)}`);
  }

  const samples = new Float32Array(sampleCount);
  let offset = 0;
  for (const chunk of chunks) {
    samples.set(chunk, offset);
    offset += chunk.length;
  }

  let peakLevel = 0;
  let squaredTotal = 0;
  for (const sample of samples) {
    const absoluteSample = Math.abs(sample);
    peakLevel = Math.max(peakLevel, absoluteSample);
    squaredTotal += sample * sample;
  }

  return {
    blob: encodePcmWav(samples, sampleRate),
    duration: sampleCount / sampleRate,
    peakLevel,
    rmsLevel: Math.sqrt(squaredTotal / sampleCount)
  };
}

function getPleaseProvideInputMessage(inputType) {
  const messages = {
    lungSound: 'Please provide lung-sound audio from a file or microphone, then try again.',
    phonation: 'Please provide sustained "ah" audio from a file or microphone, then try again.',
    exhalation: 'Please provide forced-breath audio from a microphone, then try again.'
  };
  return messages[inputType] || 'Please provide audio input for this assessment, then try again.';
}

function getMicrophoneErrorMessage(error) {
  if (error && error.name === 'NotAllowedError') {
    return 'Microphone permission was denied. Allow microphone access in your browser’s site settings and try again.';
  }
  if (error && error.name === 'NotFoundError') {
    return 'No microphone was found. Connect or select a microphone, then try again.';
  }
  if (error && error.name === 'NotReadableError') {
    return 'The microphone could not be opened. Close other apps using it and try again.';
  }
  if (error && (error.name === 'OverconstrainedError' || error.name === 'ConstraintNotSatisfiedError')) {
    return 'The selected microphone is unavailable. Choose another microphone or select “System default microphone”, then try again.';
  }
  return error && error.message ? error.message : 'The microphone could not be started. Check your device and try again.';
}

async function refreshMicrophoneDevices() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;

  const devices = await navigator.mediaDevices.enumerateDevices();
  const microphones = devices.filter(device => device.kind === 'audioinput');
  const selectedDeviceId = localStorage.getItem('nb_microphone_device') || '';

  document.querySelectorAll('.microphone-device-select').forEach(select => {
    const options = [new Option('System default microphone', '')];
    microphones.forEach((device, index) => {
      options.push(new Option(device.label || `Microphone ${index + 1}`, device.deviceId));
    });

    select.replaceChildren(...options);
    select.value = microphones.some(device => device.deviceId === selectedDeviceId)
      ? selectedDeviceId
      : '';
  });

  if (selectedDeviceId && !microphones.some(device => device.deviceId === selectedDeviceId)) {
    localStorage.removeItem('nb_microphone_device');
  }
}

function selectMicrophone(deviceId) {
  if (deviceId) {
    localStorage.setItem('nb_microphone_device', deviceId);
  } else {
    localStorage.removeItem('nb_microphone_device');
  }

  document.querySelectorAll('.microphone-device-select').forEach(select => {
    select.value = deviceId;
  });
}

function setMicrophoneSelectorsDisabled(disabled) {
  document.querySelectorAll('.microphone-device-select').forEach(select => {
    select.disabled = disabled;
  });
  document.querySelectorAll('.microphone-noise-reduction').forEach(input => {
    input.disabled = disabled;
  });
}

function setMicrophoneNoiseSuppression(enabled) {
  localStorage.setItem('nb_noise_suppression', String(enabled));
  document.querySelectorAll('.microphone-noise-reduction').forEach(input => {
    input.checked = enabled;
  });
}

function requireAudioInput(recording, inputType) {
  if (recording.rmsLevel <= 1e-5) {
    throw new Error(`No input was detected. ${getPleaseProvideInputMessage(inputType)}`);
  }
}

function renderModelFeatureImportance(containerId, items) {
  const container = document.getElementById(containerId);
  if (!container) return;
  container.replaceChildren();

  if (!Array.isArray(items) || items.length === 0) {
    const empty = document.createElement('li');
    empty.textContent = 'Feature importance is not available for this model.';
    container.appendChild(empty);
    return;
  }

  items.forEach(item => {
    const row = document.createElement('li');
    row.className = 'space-y-1';
    const label = document.createElement('div');
    label.className = 'flex items-center justify-between gap-3';
    const featureName = document.createElement('span');
    featureName.textContent = item.name || item.feature || 'Unnamed feature';
    const rawImportance = Number(item.importance);
    const importance = Number.isFinite(rawImportance)
      ? Math.max(0, Math.min(1, rawImportance))
      : 0;
    const percent = importance * 100;
    const value = document.createElement('span');
    value.className = 'shrink-0 font-mono text-slate-400';
    value.textContent = `${percent.toFixed(1)}%`;
    label.append(featureName, value);

    const bar = document.createElement('div');
    bar.className = 'h-1.5 overflow-hidden rounded-full bg-slate-800';
    bar.setAttribute('role', 'img');
    bar.setAttribute('aria-label', `${featureName.textContent}: ${percent.toFixed(1)}% global importance`);
    const fill = document.createElement('div');
    fill.className = 'h-full rounded-full bg-teal-500';
    fill.style.width = `${percent}%`;
    bar.appendChild(fill);
    row.append(label, bar);
    container.appendChild(row);
  });
}

function setRecordingFeedback(elementId, message, stateName = 'info') {
  const feedback = document.getElementById(elementId);
  if (!feedback) return;
  feedback.textContent = message;
  feedback.dataset.state = stateName;
  feedback.classList.toggle('hidden', !message);
}

// Decode raw recorded container chunks into pure PCM WAV with error resilience
async function convertChunksToWavBlob(chunks) {
  const rawBlob = new Blob(chunks);
  const arrayBuffer = await rawBlob.arrayBuffer();
  const audioContext = new (window.AudioContext || window.webkitAudioContext)();
  const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);
  const wavBlob = audioBufferToPcmWav(audioBuffer);
  audioContext.close();
  return wavBlob;
}

// =====================================================================
// MODULE 1: RESPIRATORY ACOUSTIC SCREENING
// =====================================================================

// 1-Click Clinical Sample Analysis
async function selectAndAnalyzeSample(sampleId) {
  const timeBadge = document.getElementById('resp-badge-timestamp');
  timeBadge.textContent = 'Analyzing sample...';

  // Generate waves while providing sample audio
  generateWavesFromAudio(`/api/respiratory/sample-audio/${sampleId}`, 'resp-audio-canvas', `Sample: ${sampleId} — audio waves`);

  try {
    const res = await fetch(`/api/respiratory/predict-sample/${sampleId}`, { method: 'POST' });
    const json = await res.json();

    if (json.status !== 'success') {
      throw new Error(json.detail || 'Analysis error');
    }

    renderRespiratoryResults(json.data, `Sample: ${json.filename}`);
  } catch (err) {
    alert(`Respiratory analysis error: ${err.message}`);
    timeBadge.textContent = 'Analysis halted';
  }
}

// File Upload Handler (Supports both file input change event and drag-and-drop File object)
function handleAudioFileUpload(eventOrFile) {
  let file = null;
  if (eventOrFile instanceof File) {
    file = eventOrFile;
  } else if (eventOrFile && eventOrFile.target && eventOrFile.target.files) {
    file = eventOrFile.target.files[0];
  } else if (eventOrFile && eventOrFile.dataTransfer && eventOrFile.dataTransfer.files) {
    file = eventOrFile.dataTransfer.files[0];
  }
  if (!file) return;

  state.respSelectedFile = file;

  const label = document.getElementById('uploaded-file-name');
  if (label) {
    label.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    label.classList.remove('hidden');
  }

  const previewBox = document.getElementById('uploaded-file-preview-box');
  if (previewBox) {
    previewBox.classList.remove('hidden');
  }

  const audioPlayback = document.getElementById('uploaded-audio-playback');
  if (audioPlayback) {
    audioPlayback.src = URL.createObjectURL(file);
    audioPlayback.classList.remove('hidden');
    // Generate waves while providing audio input
    generateWavesFromAudio(file, 'resp-audio-canvas', `Audio waves: ${file.name}`);
    setupAudioElementWavePlayback(audioPlayback, 'resp-audio-canvas');
  }

  const btn = document.getElementById('btn-analyze-uploaded');
  if (btn) {
    btn.classList.remove('hidden');
  }

  if (window.lucide) {
    lucide.createIcons();
  }
}

async function submitUploadedAudio() {
  if (!state.respSelectedFile) {
    setRecordingFeedback('resp-recording-feedback', getPleaseProvideInputMessage('lungSound'), 'error');
    return;
  }

  const btn = document.getElementById('btn-analyze-uploaded');
  if (btn) {
    btn.innerHTML = '<span class="inline-block animate-spin h-3.5 w-3.5 border-2 border-white border-t-transparent rounded-full mr-1.5"></span> Analyzing audio...';
    btn.disabled = true;
  }

  const formData = new FormData();
  formData.append('file', state.respSelectedFile);

  try {
    const res = await fetch('/api/respiratory/predict-audio', {
      method: 'POST',
      body: formData
    });
    const json = await res.json().catch(() => ({}));
    if (!res.ok || json.status !== 'success') {
      const detailMsg = json.detail || (json.message || `Audio analysis failed (HTTP ${res.status}).`);
      if (res.status === 400 || (detailMsg && detailMsg.toLowerCase().includes('breath'))) {
        renderNoBreathDetectedUI(detailMsg, state.respSelectedFile.name);
        return;
      }
      throw new Error(detailMsg);
    }
    renderRespiratoryResults(json.data, state.respSelectedFile.name);
    setRecordingFeedback('resp-recording-feedback', 'Screening complete. Review the result and its limitations below.', 'success');
  } catch (err) {
    if (err.message && (err.message.toLowerCase().includes('breath') || err.message.toLowerCase().includes('lung-sound'))) {
      renderNoBreathDetectedUI(err.message, state.respSelectedFile ? state.respSelectedFile.name : 'Uploaded Audio');
    } else {
      setRecordingFeedback('resp-recording-feedback', `Could not analyze this audio: ${err.message}`, 'error');
    }
  } finally {
    if (btn) {
      btn.innerHTML = '<i data-lucide="activity" class="h-3.5 w-3.5 mr-1.5 inline"></i> Analyze Lung Sound Recording';
      btn.disabled = false;
      if (window.lucide) lucide.createIcons();
    }
  }
}

// Live Stethoscope / Microphone Recording
async function toggleRespRecording() {
  const btn = document.getElementById('btn-resp-record-toggle');
  const label = document.getElementById('btn-resp-record-label');
  const timerEl = document.getElementById('resp-recording-timer');
  const msg = document.getElementById('resp-mic-idle-msg');

  if (!state.respRecording) {
    btn.disabled = true;
    setMicrophoneSelectorsDisabled(true);
    state.respPcmSamples = [];
    state.respPcmBlob = null;
    document.getElementById('resp-recorded-playback').classList.add('hidden');
    document.getElementById('btn-analyze-resp-recorded').classList.add('hidden');
    setRecordingFeedback('resp-recording-feedback', 'Allow microphone access, then record 8–10 seconds of steady breathing with the microphone held against the chest or stethoscope.', 'info');
    try {
      const capture = await createMicrophoneCapture(chunk => {
        state.respPcmSamples.push(chunk);
      });
      state.respMediaStream = capture.stream;
      state.respAudioContext = capture.audioContext;
      state.respAnalyser = capture.analyser;
      state.respProcessor = capture.processor;
      btn.disabled = false;

      // Taking breath generates live dynamic acoustic waves
      state.respAnimId = drawOscilloscope('resp-audio-canvas', state.respAnalyser, { boost: 3.2, label: 'Taking breath — live acoustic waves' });
      msg.classList.add('hidden');

      state.respRecording = true;
      state.respStartTime = Date.now();

      btn.classList.add('bg-red-700', 'text-white');
      btn.classList.remove('bg-slate-800');
      label.textContent = 'Stop recording';

      state.respTimerInterval = setInterval(() => {
        const elapsed = Math.floor((Date.now() - state.respStartTime) / 1000);
        const mins = String(Math.floor(elapsed / 60)).padStart(2, '0');
        const secs = String(elapsed % 60).padStart(2, '0');
        timerEl.textContent = `${mins}:${secs}`;
      }, 500);

    } catch (err) {
      btn.disabled = false;
      setMicrophoneSelectorsDisabled(false);
      setRecordingFeedback('resp-recording-feedback', getMicrophoneErrorMessage(err), 'error');
      btn.classList.remove('bg-red-700', 'text-white');
      btn.classList.add('bg-slate-800');
      label.textContent = 'Record lung sound';
    }
  } else {
    // Stop recording
    state.respRecording = false;
    clearInterval(state.respTimerInterval);
    if (state.respAnimId) state.respAnimId();
    state.respAnimId = null;

    const capture = {
      stream: state.respMediaStream,
      processor: state.respProcessor,
      audioContext: state.respAudioContext
    };
    const sampleRate = capture.audioContext ? capture.audioContext.sampleRate : 0;
    state.respMediaStream = null;
    state.respProcessor = null;
    state.respAudioContext = null;

    try {
      const recording = getRecordedPcm(state.respPcmSamples, sampleRate, 'lungSound');
      if (recording.duration < 0.5) {
        throw new Error('The recording is too short. Capture at least one full breath cycle and try again.');
      }
      requireAudioInput(recording, 'lungSound');
      state.respPcmBlob = recording.blob;

      const player = document.getElementById('resp-recorded-playback');
      player.src = URL.createObjectURL(state.respPcmBlob);
      player.classList.remove('hidden');
      setupAudioElementWavePlayback(player, 'resp-audio-canvas');
      document.getElementById('btn-analyze-resp-recorded').classList.remove('hidden');

      msg.classList.remove('hidden');
      msg.textContent = `Captured ${recording.duration.toFixed(1)} seconds of audio. Play it back before analysis if needed.`;
      const level = recording.peakLevel < 0.0008 ? 'very quiet' : recording.peakLevel < 0.005 ? 'quiet' : 'clear';
      setRecordingFeedback(
        'resp-recording-feedback',
        `Recording captured (${recording.duration.toFixed(1)}s, ${level} microphone level). If playback is faint, move the microphone closer to the chest and record again.`,
        recording.peakLevel < 0.0008 ? 'warning' : 'success'
      );
    } catch (err) {
      msg.classList.remove('hidden');
      msg.textContent = getMicrophoneErrorMessage(err);
      setRecordingFeedback('resp-recording-feedback', getMicrophoneErrorMessage(err), 'error');
      document.getElementById('btn-analyze-resp-recorded').classList.add('hidden');
      renderNoBreathDetectedUI(getMicrophoneErrorMessage(err), 'Microphone Recording');
    } finally {
      await closeMicrophoneCapture(capture.stream, capture.processor, capture.audioContext);
      setMicrophoneSelectorsDisabled(false);
    }

    btn.classList.remove('bg-red-700');
    btn.classList.add('bg-slate-800');
    label.textContent = 'Record new sample';
  }
}

// Analyze Recorded Lung Sound
async function analyzeRecordedRespAudio() {
  if (!state.respPcmBlob) {
    setRecordingFeedback('resp-recording-feedback', getPleaseProvideInputMessage('lungSound'), 'error');
    renderNoBreathDetectedUI('No breath audio captured. Please provide breath audio through microphone.', 'Microphone Recording');
    return;
  }

  const btn = document.getElementById('btn-analyze-resp-recorded');
  btn.textContent = 'Processing acoustic features...';
  btn.disabled = true;

  const formData = new FormData();
  formData.append('file', state.respPcmBlob, 'recorded_lung_sound.wav');
  formData.append('is_live_mic', 'true');

  try {
    const res = await fetch('/api/respiratory/predict-audio', {
      method: 'POST',
      body: formData
    });
    const json = await res.json().catch(() => ({}));
    if (!res.ok || json.status !== 'success') {
      const detail = Array.isArray(json.detail)
        ? json.detail.map(item => item.msg).join('; ')
        : json.detail;
      const detailMsg = detail || (json.message || `Audio analysis failed (HTTP ${res.status}).`);
      if (res.status === 400 || (detailMsg && detailMsg.toLowerCase().includes('breath'))) {
        renderNoBreathDetectedUI(detailMsg, 'Live Microphone Recording');
        return;
      }
      throw new Error(detailMsg);
    }
    renderRespiratoryResults(json.data, 'Live Microphone Recording');
    setRecordingFeedback('resp-recording-feedback', 'Screening complete. Review the result and its limitations below.', 'success');
  } catch (err) {
    if (err.message && (err.message.toLowerCase().includes('breath') || err.message.toLowerCase().includes('lung-sound'))) {
      renderNoBreathDetectedUI(err.message, 'Live Microphone Recording');
    } else {
      setRecordingFeedback('resp-recording-feedback', `Could not analyze this recording: ${err.message}`, 'error');
    }
  } finally {
    btn.textContent = 'Analyze lung sound';
    btn.disabled = false;
  }
}

// Render Respiratory PredictCard
function renderRespiratoryResults(data, sourceLabel) {
  const noBreathAlert = document.getElementById('resp-nobreath-alert');
  if (data.breath_detected === false || data.status === 'no_breath') {
    renderNoBreathDetectedUI(data.message || data.interpretation, sourceLabel);
    return;
  } else if (noBreathAlert) {
    noBreathAlert.classList.add('hidden');
  }

  document.getElementById('resp-placeholder').classList.add('hidden');
  document.getElementById('resp-result-details').classList.remove('hidden');

  const banner = document.getElementById('resp-diagnosis-banner');
  const badge = document.getElementById('resp-risk-badge');
  const diagText = document.getElementById('resp-diagnosis-text');
  const confText = document.getElementById('resp-confidence-text');
  const timeBadge = document.getElementById('resp-badge-timestamp');

  timeBadge.textContent = `${sourceLabel}, ${new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})}`;

  const isFastBreathing = Boolean(
    data.respiratory_rate && (data.respiratory_rate.is_fast || data.respiratory_rate.bpm >= 22.0)
  );

  const isCopd = (data.prediction === 'COPD');
  diagText.textContent = data.diagnosis || (isCopd ? 'Chronic Obstructive Pulmonary Disease (COPD)' : 'Non-COPD Respiratory Profile');
  confText.textContent = `Classification confidence: ${(data.confidence * 100).toFixed(1)}%`;

  const isHighRisk = isFastBreathing || data.risk_color === 'red' || (isCopd && data.confidence >= 0.70);
  const riskColor = isHighRisk ? 'red' : (data.risk_color || (isCopd ? 'amber' : 'emerald'));

  if (isHighRisk || riskColor === 'red') {
    banner.className = 'p-3.5 rounded-xl border border-red-800/90 bg-red-950/35 shadow-sm';
    badge.className = 'px-2.5 py-0.5 rounded text-xs font-bold bg-red-950 text-red-200 border border-red-700 animate-pulse';
    badge.textContent = isFastBreathing
      ? (data.risk_badge || 'High Risk (Fast Breath Detected)')
      : (data.risk_badge || 'High Risk / Action Required');
  } else if (riskColor === 'amber') {
    banner.className = 'p-3.5 rounded-xl border border-amber-800/80 bg-amber-950/25 shadow-sm';
    badge.className = 'px-2.5 py-0.5 rounded text-xs font-semibold bg-amber-950 text-amber-300 border border-amber-800';
    badge.textContent = data.risk_badge || 'Moderate Suspicion';
  } else {
    banner.className = 'p-3.5 rounded-xl border border-green-800/80 bg-green-950/25 shadow-sm';
    badge.className = 'px-2.5 py-0.5 rounded text-xs font-semibold bg-green-950 text-green-300 border border-green-800';
    badge.textContent = data.risk_badge || 'Normal / Low Risk';
  }

  // Probabilities
  const copdPct = Math.round((data.probabilities.COPD || 0) * 100);
  const notCopdPct = Math.round((data.probabilities.Not_COPD || 0) * 100);

  document.getElementById('resp-copd-pct').textContent = `${copdPct}%`;
  document.getElementById('resp-notcopd-pct').textContent = `${notCopdPct}%`;
  document.getElementById('resp-bar-copd').style.width = `${copdPct}%`;
  document.getElementById('resp-bar-notcopd').style.width = `${notCopdPct}%`;

  // Respiratory Cadence (BPM)
  const rateCard = document.getElementById('resp-rate-card');
  if (data.respiratory_rate && rateCard) {
    rateCard.classList.remove('hidden');
    const bpmEl = document.getElementById('metric-resp-bpm');
    const badgeEl = document.getElementById('metric-resp-bpm-badge');
    const descEl = document.getElementById('metric-resp-tempo-desc');

    bpmEl.textContent = data.respiratory_rate.bpm;
    badgeEl.textContent = data.respiratory_rate.tempo;

    if (isFastBreathing) {
      badgeEl.className = 'px-2.5 py-0.5 rounded text-[11px] font-bold bg-red-950 text-red-200 border border-red-700 animate-pulse';
      badgeEl.textContent = 'Fast Breathing (Tachypnea) — High Risk';
      descEl.textContent = `Rapid breathing detected at ${data.respiratory_rate.bpm} breaths/min (${data.respiratory_rate.cycle_duration_sec}s cycle). Normal: 12-20 breaths/min. High Risk assigned due to tachypnea.`;
    } else {
      badgeEl.className = 'px-2.5 py-0.5 rounded text-[11px] font-semibold bg-green-950 text-green-300 border border-green-800';
      descEl.textContent = `Stable breathing rhythm (${data.respiratory_rate.cycle_duration_sec}s cycle). Normal: 12-20 breaths/min.`;
    }
  }

  // Interpretation
  document.getElementById('resp-interpretation-text').textContent = data.interpretation;
  renderModelFeatureImportance('resp-model-feature-importance', data.model_feature_importance);

  // Extracted Acoustic Metrics
  if (data.acoustic_metrics) {
    document.getElementById('metric-resp-duration').textContent = `${data.acoustic_metrics.duration_seconds} s`;
    document.getElementById('metric-resp-centroid').textContent = `${data.acoustic_metrics.spectral_centroid_hz} Hz`;
    document.getElementById('metric-resp-rms').textContent = data.acoustic_metrics.rms_energy;
    document.getElementById('metric-resp-zcr').textContent = data.acoustic_metrics.zero_crossing_rate;
  }

  // Waveform Envelope
  if (data.waveform && data.waveform.length > 0) {
    renderWaveformEnvelope('resp-waveform-canvas', data.waveform);
  }

  // MFCC Chart
  if (data.mfcc_summary && data.mfcc_summary.length > 0) {
    renderMfccBarChart(data.mfcc_summary);
  }

  // Update multi-modal respiratory state
  state.respResults.auscultation = data;
  evaluateRespiratoryComposite();

  // Persist individual auscultation lung sound screening
  saveTestToHistory({
    disease: 'respiratory',
    test_type: 'auscultation',
    test_title: `Lung Sound Auscultation (${sourceLabel || 'Stethoscope Audio'})`,
    diagnosis: data.diagnosis || (data.prediction === 'COPD' ? 'Obstructive Wheezing / Crackles (COPD Pattern)' : 'Normal Vesicular Lung Sounds'),
    risk_level: data.risk_level || (data.prediction === 'COPD' ? 'High Risk / Actionable' : 'Normal / Low Risk'),
    risk_color: data.risk_color || (data.prediction === 'COPD' ? 'red' : 'emerald'),
    score: data.probabilities ? Math.round((data.probabilities.COPD || 0) * 100) : 15.0,
    summary: data.interpretation || 'Acoustic lung sound screening completed.',
    metrics: {
      prediction: data.prediction,
      probabilities: data.probabilities,
      acoustic_metrics: data.acoustic_metrics,
      source: sourceLabel
    }
  });

  if (window.lucide) {
    lucide.createIcons();
  }
}

// =====================================================================
// MODULE 2: PARKINSON'S VOICE BIOMARKERS & MPT TEST
// =====================================================================

// Live Phonation Recording & MPT Test
async function toggleParkinsonRecording() {
  const btn = document.getElementById('btn-park-record-toggle');
  const label = document.getElementById('btn-park-record-label');
  const timerEl = document.getElementById('park-recording-timer');
  const msg = document.getElementById('park-mic-idle-msg');

  if (!state.parkRecording) {
    btn.disabled = true;
    setMicrophoneSelectorsDisabled(true);
    state.parkPcmSamples = [];
    state.parkPcmBlob = null;
    document.getElementById('park-recorded-playback').classList.add('hidden');
    document.getElementById('btn-analyze-park-recorded').classList.add('hidden');
    setRecordingFeedback('park-recording-feedback', 'Allow microphone access. When ready, sustain a clear “aaah” sound at a comfortable pitch, then stop recording.', 'info');
    try {
      const capture = await createMicrophoneCapture(chunk => {
        state.parkPcmSamples.push(chunk);
      });
      state.parkMediaStream = capture.stream;
      state.parkAudioContext = capture.audioContext;
      state.parkAnalyser = capture.analyser;
      state.parkProcessor = capture.processor;
      btn.disabled = false;

      state.parkAnimId = drawOscilloscope('park-audio-canvas', state.parkAnalyser);
      msg.classList.add('hidden');

      state.parkRecording = true;
      state.parkStartTime = Date.now();

      btn.classList.add('bg-red-700', 'text-white');
      btn.classList.remove('bg-slate-800');
      label.textContent = 'Stop phonation test';

      state.parkTimerInterval = setInterval(() => {
        const elapsed = Math.floor((Date.now() - state.parkStartTime) / 1000);
        const mins = String(Math.floor(elapsed / 60)).padStart(2, '0');
        const secs = String(elapsed % 60).padStart(2, '0');
        timerEl.textContent = `${mins}:${secs}`;
      }, 500);

    } catch (err) {
      btn.disabled = false;
      setMicrophoneSelectorsDisabled(false);
      setRecordingFeedback('park-recording-feedback', getMicrophoneErrorMessage(err), 'error');
      btn.classList.remove('bg-red-700', 'text-white');
      btn.classList.add('bg-slate-800');
      label.textContent = 'Record sustained phonation';
    }
  } else {
    // Stop phonation test
    state.parkRecording = false;
    clearInterval(state.parkTimerInterval);
    if (state.parkAnimId) state.parkAnimId();
    state.parkAnimId = null;

    const capture = {
      stream: state.parkMediaStream,
      processor: state.parkProcessor,
      audioContext: state.parkAudioContext
    };
    const sampleRate = capture.audioContext ? capture.audioContext.sampleRate : 0;
    state.parkMediaStream = null;
    state.parkProcessor = null;
    state.parkAudioContext = null;

    try {
      const recording = getRecordedPcm(state.parkPcmSamples, sampleRate, 'phonation');
      if (recording.duration < 0.5) {
        throw new Error('The recording is too short. Sustain the "ah" sound for at least 1 second and try again.');
      }
      requireAudioInput(recording, 'phonation');
      state.parkPcmBlob = recording.blob;

      const player = document.getElementById('park-recorded-playback');
      player.src = URL.createObjectURL(state.parkPcmBlob);
      player.classList.remove('hidden');
      document.getElementById('btn-analyze-park-recorded').classList.remove('hidden');

      msg.classList.remove('hidden');
      msg.textContent = `Captured ${recording.duration.toFixed(1)} seconds of voice audio. Play it back before analysis if needed.`;
      const level = recording.peakLevel < 0.005 ? 'very quiet' : 'clear';
      setRecordingFeedback(
        'park-recording-feedback',
        recording.peakLevel < 0.005
          ? `The captured voice is very quiet (peak level ${(recording.peakLevel * 100).toFixed(2)}%). Move closer to the microphone, speak clearly, and record again.`
          : `Voice captured (${recording.duration.toFixed(1)}s, ${level} microphone level). Listen to the recording before analysis.`,
        recording.peakLevel < 0.005 ? 'warning' : 'success'
      );
    } catch (err) {
      msg.classList.remove('hidden');
      msg.textContent = getMicrophoneErrorMessage(err);
      setRecordingFeedback('park-recording-feedback', getMicrophoneErrorMessage(err), 'error');
      document.getElementById('btn-analyze-park-recorded').classList.add('hidden');
    } finally {
      await closeMicrophoneCapture(capture.stream, capture.processor, capture.audioContext);
      setMicrophoneSelectorsDisabled(false);
    }

    btn.classList.remove('bg-red-700');
    btn.classList.add('bg-slate-800');
    label.textContent = 'Record new phonation';
  }
}

// Analyze Recorded Phonation Audio for MPT and Parkinson's
async function analyzeRecordedParkinsonAudio() {
  if (!state.parkPcmBlob) {
    setRecordingFeedback('park-recording-feedback', getPleaseProvideInputMessage('phonation'), 'error');
    return;
  }

  const btn = document.getElementById('btn-analyze-park-recorded');
  btn.textContent = 'Analyzing phonation acoustics & MPT...';
  btn.disabled = true;

  const formData = new FormData();
  formData.append('file', state.parkPcmBlob, 'mpt_phonation.wav');

  try {
    const res = await fetch('/api/parkinson/predict-audio', {
      method: 'POST',
      body: formData
    });
    const json = await res.json().catch(() => ({}));
    if (!res.ok || json.status !== 'success') {
      const detail = Array.isArray(json.detail)
        ? json.detail.map(item => item.msg).join('; ')
        : json.detail;
      throw new Error(detail || `Phonation analysis failed (HTTP ${res.status}).`);
    }
    renderParkinsonResults(json.data, 'Live Maximum Phonation Time (MPT) Test');
    setRecordingFeedback('park-recording-feedback', 'Screening complete. Review the result and its limitations below.', 'success');
  } catch (err) {
    setRecordingFeedback('park-recording-feedback', `Could not analyze this recording: ${err.message}`, 'error');
  } finally {
    btn.textContent = 'Analyze phonation test';
    btn.disabled = false;
  }
}

const PARKINSON_PRESETS = {
  healthy_female: {
    "MDVP:Fo(Hz)": 197.076,
    "MDVP:Fhi(Hz)": 206.896,
    "MDVP:Flo(Hz)": 192.055,
    "MDVP:Jitter(%)": 0.00289,
    "MDVP:Jitter(Abs)": 0.00001,
    "MDVP:RAP": 0.00166,
    "MDVP:PPQ": 0.00168,
    "Jitter:DDP": 0.00498,
    "MDVP:Shimmer": 0.01098,
    "MDVP:Shimmer(dB)": 0.097,
    "Shimmer:APQ3": 0.00563,
    "Shimmer:APQ5": 0.0068,
    "MDVP:APQ": 0.00802,
    "Shimmer:DDA": 0.01689,
    "NHR": 0.00339,
    "HNR": 26.775,
    "RPDE": 0.422229,
    "DFA": 0.741367,
    "spread1": -7.3483,
    "spread2": 0.177551,
    "D2": 1.743867,
    "PPE": 0.085569
  },
  healthy_male: {
    "MDVP:Fo(Hz)": 198.383,
    "MDVP:Fhi(Hz)": 215.203,
    "MDVP:Flo(Hz)": 193.104,
    "MDVP:Jitter(%)": 0.00212,
    "MDVP:Jitter(Abs)": 0.00001,
    "MDVP:RAP": 0.00113,
    "MDVP:PPQ": 0.00135,
    "Jitter:DDP": 0.00339,
    "MDVP:Shimmer": 0.01263,
    "MDVP:Shimmer(dB)": 0.111,
    "Shimmer:APQ3": 0.0064,
    "Shimmer:APQ5": 0.00825,
    "MDVP:APQ": 0.00951,
    "Shimmer:DDA": 0.01919,
    "NHR": 0.00119,
    "HNR": 30.08,
    "RPDE": 0.34761,
    "DFA": 0.64413,
    "spread1": -7.389537,
    "spread2": 0.120712,
    "D2": 1.82298,
    "PPE": 0.084505
  },
  parkinson_moderate: {
    "MDVP:Fo(Hz)": 119.992,
    "MDVP:Fhi(Hz)": 157.302,
    "MDVP:Flo(Hz)": 74.997,
    "MDVP:Jitter(%)": 0.00784,
    "MDVP:Jitter(Abs)": 0.00007,
    "MDVP:RAP": 0.0037,
    "MDVP:PPQ": 0.00554,
    "Jitter:DDP": 0.01109,
    "MDVP:Shimmer": 0.04374,
    "MDVP:Shimmer(dB)": 0.426,
    "Shimmer:APQ3": 0.02182,
    "Shimmer:APQ5": 0.0313,
    "MDVP:APQ": 0.02971,
    "Shimmer:DDA": 0.06545,
    "NHR": 0.02211,
    "HNR": 21.033,
    "RPDE": 0.414783,
    "DFA": 0.815285,
    "spread1": -4.813031,
    "spread2": 0.266482,
    "D2": 2.301442,
    "PPE": 0.284654
  },
  parkinson_severe: {
    "MDVP:Fo(Hz)": 116.676,
    "MDVP:Fhi(Hz)": 137.871,
    "MDVP:Flo(Hz)": 111.366,
    "MDVP:Jitter(%)": 0.00997,
    "MDVP:Jitter(Abs)": 0.00009,
    "MDVP:RAP": 0.00502,
    "MDVP:PPQ": 0.00698,
    "Jitter:DDP": 0.01505,
    "MDVP:Shimmer": 0.05492,
    "MDVP:Shimmer(dB)": 0.517,
    "Shimmer:APQ3": 0.02924,
    "Shimmer:APQ5": 0.04005,
    "MDVP:APQ": 0.03772,
    "Shimmer:DDA": 0.08771,
    "NHR": 0.01353,
    "HNR": 20.644,
    "RPDE": 0.434969,
    "DFA": 0.819235,
    "spread1": -4.117501,
    "spread2": 0.334147,
    "D2": 2.405554,
    "PPE": 0.368975
  }
};

function loadParkinsonPreset(presetKey, autoSubmit = true) {
  const preset = PARKINSON_PRESETS[presetKey];
  if (!preset) return;

  for (const [feat, val] of Object.entries(preset)) {
    const input = document.getElementById(`feat_${feat}`);
    if (input) {
      input.value = val;
    }
  }

  if (autoSubmit) {
    const titles = {
      healthy_female: 'Healthy Control (Female Profile)',
      healthy_male: 'Healthy Control (Male Profile)',
      parkinson_moderate: 'Parkinson Moderate Case',
      parkinson_severe: 'Parkinson Severe Dysphonia'
    };
    submitParkinsonPrediction(`Preset: ${titles[presetKey] || presetKey}`);
  }
}

async function submitParkinsonPrediction(sourceHint = 'Clinical Biomarkers Evaluation') {
  const features = {};
  const featureKeys = [
    'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)',
    'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP',
    'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA',
    'NHR', 'HNR',
    'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE'
  ];

  for (const key of featureKeys) {
    const input = document.getElementById(`feat_${key}`);
    if (!input || input.value === '') {
      alert(`Please provide a value for ${key}`);
      return;
    }
    features[key] = parseFloat(input.value);
  }

  try {
    const res = await fetch('/api/parkinson/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ features })
    });
    const json = await res.json();
    if (json.status !== 'success') {
      throw new Error(json.detail || 'Prediction failed');
    }
    renderParkinsonResults(json.data, sourceHint);
  } catch (err) {
    alert(`Parkinson assessment error: ${err.message}`);
  }
}

// Render Parkinson PredictCard
function renderParkinsonResults(data, sourceHint) {
  document.getElementById('parkinson-placeholder').classList.add('hidden');
  document.getElementById('parkinson-result-details').classList.remove('hidden');

  const banner = document.getElementById('parkinson-diagnosis-banner');
  const badge = document.getElementById('parkinson-risk-badge');
  const diagText = document.getElementById('parkinson-diagnosis-text');
  const confText = document.getElementById('parkinson-confidence-text');
  const timeBadge = document.getElementById('parkinson-badge-timestamp');

  timeBadge.textContent = `${sourceHint}, ${new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})}`;

  const isParkinson = (data.status === 1);
  const mptRisk = data.mpt
    ? (data.mpt.risk_level || (data.mpt.duration_seconds >= 15 ? 'Low Risk' : 'High Risk'))
    : null;
  const lowMptRisk = mptRisk === 'Low Risk';
  const classificationLabel = document.getElementById('parkinson-classification-label');
  if (data.mpt) {
    classificationLabel.textContent = 'Sustained phonation result';
    diagText.textContent = lowMptRisk
      ? "Low Risk — continuous 'ah' sustained"
      : "High Risk — continuous 'ah' not sustained";
    confText.textContent = `Continuous phonation: ${data.mpt.duration_seconds}s (15-second low-risk threshold)`;
  } else {
    classificationLabel.textContent = 'Voice Model Classification';
    diagText.textContent = isParkinson ? "Parkinson's Phonation Dysphonia Detected" : "Healthy Vocal Phonation Pattern";
    confText.textContent = `Model confidence: ${(data.confidence * 100).toFixed(1)}%`;
  }

  if (data.mpt ? !lowMptRisk : isParkinson) {
    banner.className = 'p-3.5 rounded border border-red-800/80 bg-red-950/20';
    badge.className = 'px-2 py-0.5 rounded text-xs font-medium bg-red-950 text-red-300 border border-red-800';
    badge.textContent = data.mpt ? mptRisk : (data.risk_level || 'High Risk');
  } else {
    banner.className = 'p-3.5 rounded border border-green-800/80 bg-green-950/20';
    badge.className = 'px-2 py-0.5 rounded text-xs font-medium bg-green-950 text-green-300 border border-green-800';
    badge.textContent = data.mpt ? mptRisk : (data.risk_level || 'Low Risk / Normal');
  }

  // Probabilities
  const pdPct = Math.round((data.probability_parkinson || 0) * 100);
  const hPct = Math.round((data.probability_healthy || 0) * 100);

  document.getElementById('parkinson-pd-pct').textContent = `${pdPct}%`;
  document.getElementById('parkinson-h-pct').textContent = `${hPct}%`;
  document.getElementById('parkinson-bar-pd').style.width = `${pdPct}%`;
  document.getElementById('parkinson-bar-h').style.width = `${hPct}%`;

  // MPT Telemetry Panel (if available from audio recording)
  const mptBox = document.getElementById('parkinson-mpt-box');
  if (data.mpt) {
    mptBox.classList.remove('hidden');
    document.getElementById('mpt-val-seconds').textContent = `${data.mpt.duration_seconds} s`;
    const mptStatus = document.getElementById('mpt-val-status');
    mptStatus.textContent = data.mpt.risk_level || data.mpt.status;
    mptStatus.className = `text-xs font-mono font-semibold ${data.mpt.risk_color === 'emerald' ? 'text-emerald-700' : 'text-red-700'}`;
    document.getElementById('mpt-val-pitch').textContent = `${data.mpt.mean_pitch_hz} Hz`;
    document.getElementById('mpt-clinical-note').textContent = data.mpt.clinical_note;
  } else {
    mptBox.classList.add('hidden');
  }

  // Clinical Interpretation
  document.getElementById('parkinson-interpretation-text').textContent = data.interpretation;
  renderModelFeatureImportance('park-model-feature-importance', data.model_feature_importance);

  // Biomarker Deviation Table
  const tbody = document.getElementById('biomarker-table-body');
  if (tbody) {
    tbody.innerHTML = '';
    (data.biomarker_analysis || []).forEach(item => {
      const tr = document.createElement('tr');

      let statusHtml = '<span class="text-green-400 font-medium">Normal</span>';
      if (item.status === 'elevated') {
        statusHtml = '<span class="text-red-400 font-semibold">Elevated</span>';
      } else if (item.status === 'depressed') {
        statusHtml = '<span class="text-amber-400 font-semibold">Low</span>';
      }

      tr.innerHTML = `
        <td class="text-slate-300">${item.feature}</td>
        <td class="text-slate-100 font-medium">${item.value}</td>
        <td class="text-slate-400">${item.normal_range || '-'}</td>
        <td class="text-right">${statusHtml}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  // Update multi-modal parkinson state
  state.parkResults.vocal = data;
  evaluateParkinsonComposite();

  // Persist individual vocal phonation screening
  saveTestToHistory({
    disease: 'parkinson',
    test_type: 'vocal',
    test_title: `Parkinson Vocal Screening (${sourceHint || 'Voice Phonation'})`,
    diagnosis: isParkinson ? "Parkinson's Phonation Dysphonia Detected" : "Healthy Vocal Phonation Pattern",
    risk_level: data.risk_level || (isParkinson ? 'High Risk' : 'Low Risk / Normal'),
    risk_color: isParkinson ? 'red' : 'emerald',
    score: Math.round((data.probability_parkinson || (1 - (data.probability_healthy || 0))) * 100),
    summary: data.interpretation || 'Voice acoustic biomarker screening completed.',
    metrics: {
      probability_parkinson: data.probability_parkinson,
      probability_healthy: data.probability_healthy,
      confidence: data.confidence,
      mpt_duration: data.mpt ? data.mpt.duration_seconds : null,
      source: sourceHint
    }
  });

  if (window.lucide) {
    lucide.createIcons();
  }
}

// =====================================================================
// MODULE 3: BATCH CSV SCREENING
// =====================================================================

function handleBatchFileUpload(event) {
  const file = event.target.files[0];
  if (!file) return;

  state.batchFile = file;
  const label = document.getElementById('batch-file-name');
  label.textContent = `Selected cohort file: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  label.classList.remove('hidden');

  document.getElementById('btn-analyze-batch').classList.remove('hidden');
}

async function submitBatchCSV() {
  if (!state.batchFile) {
    alert('Please select a batch CSV file first.');
    return;
  }

  const btn = document.getElementById('btn-analyze-batch');
  btn.textContent = 'Processing cohort dataset...';
  btn.disabled = true;

  const formData = new FormData();
  formData.append('file', state.batchFile);

  try {
    const res = await fetch('/api/parkinson/predict-batch', {
      method: 'POST',
      body: formData
    });
    const json = await res.json();
    if (json.status !== 'success') {
      throw new Error(json.detail || 'Failed to process cohort CSV');
    }
    state.batchResults = json.data;
    renderBatchResults(json.data);
  } catch (err) {
    alert(`Batch processing error: ${err.message}`);
  } finally {
    btn.textContent = 'Process cohort dataset';
    btn.disabled = false;
  }
}

function renderBatchResults(data) {
  const container = document.getElementById('batch-results-container');
  container.classList.remove('hidden');

  document.getElementById('batch-stat-total').textContent = data.summary.total_patients;
  document.getElementById('batch-stat-positive').textContent = data.summary.parkinson_detected;
  document.getElementById('batch-stat-negative').textContent = data.summary.healthy_detected;
  document.getElementById('batch-stat-rate').textContent = `${data.summary.positivity_rate}%`;

  const tbody = document.getElementById('batch-table-body');
  tbody.innerHTML = '';

  data.patients.forEach(patient => {
    const tr = document.createElement('tr');
    const isPd = (patient.prediction === 1);

    let statusText = isPd
      ? '<span class="text-red-400 font-semibold">Parkinson Detected</span>'
      : '<span class="text-green-400">Healthy Control</span>';

    tr.innerHTML = `
      <td class="text-slate-200">${patient.id}</td>
      <td>${statusText}</td>
      <td class="text-slate-300">${(patient.probability_parkinson * 100).toFixed(1)}%</td>
      <td class="text-slate-300">${(patient.probability_healthy * 100).toFixed(1)}%</td>
      <td class="text-right text-slate-300">${patient.risk_level}</td>
    `;
    tbody.appendChild(tr);
  });

  if (window.lucide) {
    lucide.createIcons();
  }
}

function downloadSampleParkinsonCSV() {
  const headers = "name,MDVP:Fo(Hz),MDVP:Fhi(Hz),MDVP:Flo(Hz),MDVP:Jitter(%),MDVP:Jitter(Abs),MDVP:RAP,MDVP:PPQ,Jitter:DDP,MDVP:Shimmer,MDVP:Shimmer(dB),Shimmer:APQ3,Shimmer:APQ5,MDVP:APQ,Shimmer:DDA,NHR,HNR,RPDE,DFA,spread1,spread2,D2,PPE\n";
  const row1 = "Patient_A,197.076,206.896,192.055,0.00289,0.00001,0.00166,0.00168,0.00498,0.01098,0.097,0.00563,0.0068,0.00802,0.01689,0.00339,26.775,0.422229,0.741367,-7.3483,0.177551,1.743867,0.085569\n";
  const row2 = "Patient_B,119.992,157.302,74.997,0.00784,0.00007,0.0037,0.00554,0.01109,0.04374,0.426,0.02182,0.0313,0.02971,0.06545,0.02211,21.033,0.414783,0.815285,-4.813031,0.266482,2.301442,0.284654\n";

  const blob = new Blob([headers + row1 + row2], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'parkinsons_sample_cohort.csv';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

function exportBatchResultsCSV() {
  if (!state.batchResults || !state.batchResults.patients) return;

  let csv = "Patient_ID,Diagnosis,Parkinson_Probability,Healthy_Probability,Risk_Level\n";
  state.batchResults.patients.forEach(p => {
    csv += `"${p.id}","${p.diagnosis}",${p.probability_parkinson},${p.probability_healthy},"${p.risk_level}"\n`;
  });

  const blob = new Blob([csv], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `neurobreathe_cohort_results_${Date.now()}.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

// =====================================================================
// CANVAS DRAWING HELPERS
// =====================================================================

let currentAudioWaveStop = null;

function promptMicrophoneForBreath() {
  const station = document.getElementById('station-resp-auscultation');
  if (station) {
    station.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
  setRecordingFeedback('resp-recording-feedback', 'Microphone active: Hold microphone firmly to chest or breathe steadily into microphone.', 'info');
  if (!state.respRecording) {
    toggleRespRecording();
  }
}

function renderNoBreathDetectedUI(message, sourceLabel) {
  const placeholder = document.getElementById('resp-placeholder');
  const details = document.getElementById('resp-result-details');
  if (placeholder) placeholder.classList.add('hidden');
  if (details) details.classList.remove('hidden');

  const banner = document.getElementById('resp-diagnosis-banner');
  const badge = document.getElementById('resp-risk-badge');
  const diagText = document.getElementById('resp-diagnosis-text');
  const confText = document.getElementById('resp-confidence-text');
  const timeBadge = document.getElementById('resp-badge-timestamp');
  const noBreathAlert = document.getElementById('resp-nobreath-alert');
  const summaryEl = document.getElementById('resp-nobreath-summary');

  if (timeBadge) timeBadge.textContent = `${sourceLabel || 'Audio Input'}, ${new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})}`;

  if (noBreathAlert) {
    noBreathAlert.classList.remove('hidden');
    if (summaryEl) {
      summaryEl.innerHTML = `<strong>Breathing audio check:</strong> ${message || 'No breath audio detected. Physiological breathing sounds were absent from this recording.'} Please provide breath audio through your microphone.`;
    }
  }

  if (banner) {
    banner.className = 'p-3.5 rounded-xl border border-amber-800/80 bg-amber-950/30 shadow-sm';
  }
  if (badge) {
    badge.className = 'px-2.5 py-0.5 rounded text-xs font-semibold bg-amber-950 text-amber-200 border border-amber-800';
    badge.textContent = 'No Breath Audio Detected';
  }
  if (diagText) {
    diagText.textContent = 'No breath audio detected — Please provide breath audio through microphone';
  }
  if (confText) {
    confText.textContent = 'Diagnostic confidence: 0.0% (Valid physiological breath sound required)';
  }

  // Plain-language audio check summary
  const interpEl = document.getElementById('resp-interpretation-text');
  if (interpEl) {
    interpEl.textContent = 'No breathing sounds were detected in this recording. Please check the microphone position and try again.';
  }

  // Model feature importance explaining breath detection factors
  renderModelFeatureImportance('resp-model-feature-importance', [
    { feature: 'Respiratory Cycle Periodicity (Modulation Depth)', importance: 0.45 },
    { feature: 'Pulmonary Breath Band Energy (80-1200 Hz)', importance: 0.35 },
    { feature: 'Acoustic Airflow RMS Level', importance: 0.20 }
  ]);

  const copdEl = document.getElementById('resp-copd-pct');
  const notCopdEl = document.getElementById('resp-notcopd-pct');
  const barCopd = document.getElementById('resp-bar-copd');
  const barNotCopd = document.getElementById('resp-bar-notcopd');
  if (copdEl) copdEl.textContent = '0%';
  if (notCopdEl) notCopdEl.textContent = '0%';
  if (barCopd) barCopd.style.width = '0%';
  if (barNotCopd) barNotCopd.style.width = '0%';

  const rateCard = document.getElementById('resp-rate-card');
  if (rateCard) {
    rateCard.classList.remove('hidden');
    const bpmNum = document.getElementById('metric-resp-bpm');
    if (bpmNum) bpmNum.textContent = '0';
    const bpmBadge = document.getElementById('metric-resp-bpm-badge');
    if (bpmBadge) {
      bpmBadge.className = 'px-2.5 py-0.5 rounded text-xs font-semibold bg-amber-950 text-amber-300 border border-amber-800';
      bpmBadge.textContent = 'No Breath Detected';
    }
    const tempoDesc = document.getElementById('metric-resp-tempo-desc');
    if (tempoDesc) {
      tempoDesc.textContent = 'No breathing cycle or breath sound detected in audio. Please provide breath sound through microphone.';
    }
  }

  setRecordingFeedback('resp-recording-feedback', 'No breath audio detected. Please provide breath audio through microphone.', 'error');
  if (window.lucide) lucide.createIcons();
}

function generateWavesFromAudio(audioSource, canvasId = 'resp-audio-canvas', labelText = 'Generating audio waves') {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;

  if (currentAudioWaveStop) {
    currentAudioWaveStop();
    currentAudioWaveStop = null;
  }

  const idleMsg = document.getElementById('resp-mic-idle-msg');
  if (idleMsg) idleMsg.classList.add('hidden');
  const waveStatus = document.getElementById('resp-wave-status');
  const waveStatusText = document.getElementById('resp-wave-status-text');
  if (waveStatus) waveStatus.classList.remove('hidden');
  if (waveStatusText) waveStatusText.textContent = labelText;

  if (audioSource instanceof Blob || audioSource instanceof File) {
    const reader = new FileReader();
    reader.onload = async (e) => {
      try {
        const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        const buffer = await audioCtx.decodeAudioData(e.target.result.slice(0));
        const channelData = buffer.getChannelData(0);
        audioCtx.close();
        currentAudioWaveStop = startWaveformAnimation(canvas, channelData, labelText);
      } catch (err) {
        currentAudioWaveStop = startSyntheticWaveAnimation(canvas, labelText);
      }
    };
    reader.readAsArrayBuffer(audioSource);
  } else if (typeof audioSource === 'string') {
    fetch(audioSource)
      .then(res => res.arrayBuffer())
      .then(async (ab) => {
        const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        const buffer = await audioCtx.decodeAudioData(ab);
        const channelData = buffer.getChannelData(0);
        audioCtx.close();
        currentAudioWaveStop = startWaveformAnimation(canvas, channelData, labelText);
      })
      .catch(() => {
        currentAudioWaveStop = startSyntheticWaveAnimation(canvas, labelText);
      });
  } else {
    currentAudioWaveStop = startSyntheticWaveAnimation(canvas, labelText);
  }
}

function startWaveformAnimation(canvas, channelData, label) {
  const ctx = canvas.getContext('2d');
  let offset = 0;
  let stopped = false;
  let animId = null;

  function loop() {
    if (stopped) return;
    animId = requestAnimationFrame(loop);

    const bounds = canvas.getBoundingClientRect();
    const pixelRatio = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.round(bounds.width * pixelRatio));
    const height = Math.max(1, Math.round(bounds.height * pixelRatio));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);

    ctx.fillStyle = '#070a12';
    ctx.fillRect(0, 0, bounds.width, bounds.height);

    ctx.strokeStyle = 'rgba(30, 41, 59, 0.4)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, bounds.height / 2);
    ctx.lineTo(bounds.width, bounds.height / 2);
    ctx.stroke();

    const midY = bounds.height / 2;
    const windowSize = Math.min(channelData.length, 1200);
    const step = channelData.length / windowSize;
    offset = (offset + 4) % channelData.length;

    ctx.beginPath();
    for (let x = 0; x < bounds.width; x++) {
      const idx = Math.floor((offset + (x / bounds.width) * windowSize * step)) % channelData.length;
      const val = channelData[idx] || 0;
      const y = midY + val * (midY * 0.85);
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }

    const grad = ctx.createLinearGradient(0, 0, 0, bounds.height);
    grad.addColorStop(0, 'rgba(6, 182, 212, 0.22)');
    grad.addColorStop(0.5, 'rgba(13, 148, 136, 0.10)');
    grad.addColorStop(1, 'rgba(7, 10, 18, 0)');
    ctx.fillStyle = grad;
    ctx.lineTo(bounds.width, midY);
    ctx.fill();

    ctx.lineWidth = 2.0;
    ctx.strokeStyle = '#06b6d4';
    ctx.shadowColor = '#14b8a6';
    ctx.shadowBlur = 6;
    ctx.stroke();
    ctx.shadowBlur = 0;
  }
  loop();

  return () => {
    stopped = true;
    if (animId !== null) cancelAnimationFrame(animId);
  };
}

function startSyntheticWaveAnimation(canvas, label) {
  const ctx = canvas.getContext('2d');
  let phase = 0;
  let stopped = false;
  let animId = null;

  function loop() {
    if (stopped) return;
    animId = requestAnimationFrame(loop);
    phase += 0.05;

    const bounds = canvas.getBoundingClientRect();
    const pixelRatio = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.round(bounds.width * pixelRatio));
    const height = Math.max(1, Math.round(bounds.height * pixelRatio));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);

    ctx.fillStyle = '#070a12';
    ctx.fillRect(0, 0, bounds.width, bounds.height);

    const midY = bounds.height / 2;
    ctx.beginPath();
    for (let x = 0; x < bounds.width; x++) {
      const angle = (x / bounds.width) * 4 * Math.PI + phase;
      const y = midY + (Math.sin(angle) * 0.4 + Math.sin(angle * 2.3) * 0.25 + Math.sin(angle * 0.5) * 0.35) * (midY * 0.7);
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }

    ctx.lineWidth = 2.0;
    ctx.strokeStyle = '#06b6d4';
    ctx.shadowColor = '#14b8a6';
    ctx.shadowBlur = 6;
    ctx.stroke();
    ctx.shadowBlur = 0;
  }
  loop();

  return () => {
    stopped = true;
    if (animId !== null) cancelAnimationFrame(animId);
  };
}

function setupAudioElementWavePlayback(audioEl, canvasId = 'resp-audio-canvas') {
  if (!audioEl || audioEl._waveHooked) return;
  audioEl._waveHooked = true;

  audioEl.addEventListener('play', () => {
    generateWavesFromAudio(audioEl.src, canvasId, 'Audio playback active — live waves');
  });

  audioEl.addEventListener('pause', () => {
    const waveStatus = document.getElementById('resp-wave-status');
    const waveStatusText = document.getElementById('resp-wave-status-text');
    if (waveStatusText) waveStatusText.textContent = 'Playback paused';
  });

  audioEl.addEventListener('ended', () => {
    if (currentAudioWaveStop) {
      currentAudioWaveStop();
      currentAudioWaveStop = null;
    }
    const waveStatus = document.getElementById('resp-wave-status');
    if (waveStatus) waveStatus.classList.add('hidden');
  });
}

function drawOscilloscope(canvasId, analyser, options = {}) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !analyser) return null;
  const ctx = canvas.getContext('2d');
  const bufferLength = analyser.frequencyBinCount;
  const dataArray = new Uint8Array(bufferLength);
  let animationFrameId = null;
  let stopped = false;
  const isRespCanvas = (canvasId === 'resp-audio-canvas');
  const boost = options.boost || (isRespCanvas ? 2.8 : 1.8);

  const waveStatus = document.getElementById('resp-wave-status');
  const waveStatusText = document.getElementById('resp-wave-status-text');
  const idleMsg = document.getElementById('resp-mic-idle-msg');

  if (isRespCanvas) {
    if (waveStatus) waveStatus.classList.remove('hidden');
    if (waveStatusText) waveStatusText.textContent = options.label || 'Taking breath — live acoustic waves';
    if (idleMsg) idleMsg.classList.add('hidden');
  }

  function render() {
    if (stopped) return;
    animationFrameId = requestAnimationFrame(render);
    analyser.getByteTimeDomainData(dataArray);

    const bounds = canvas.getBoundingClientRect();
    const pixelRatio = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.round(bounds.width * pixelRatio));
    const height = Math.max(1, Math.round(bounds.height * pixelRatio));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);

    ctx.fillStyle = '#070a12';
    ctx.fillRect(0, 0, bounds.width, bounds.height);

    ctx.strokeStyle = 'rgba(30, 41, 59, 0.4)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, bounds.height / 2);
    ctx.lineTo(bounds.width, bounds.height / 2);
    ctx.stroke();

    const midY = bounds.height / 2;
    const sliceWidth = bounds.width / bufferLength;

    ctx.beginPath();
    let x = 0;
    for (let i = 0; i < bufferLength; i++) {
      const deviation = (dataArray[i] - 128.0) / 128.0;
      const y = midY + (deviation * boost * midY);

      if (i === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
      x += sliceWidth;
    }
    ctx.lineTo(bounds.width, midY);

    const grad = ctx.createLinearGradient(0, 0, 0, bounds.height);
    grad.addColorStop(0, 'rgba(6, 182, 212, 0.25)');
    grad.addColorStop(0.5, 'rgba(13, 148, 136, 0.12)');
    grad.addColorStop(1, 'rgba(7, 10, 18, 0)');
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.lineWidth = 2.2;
    ctx.strokeStyle = '#14b8a6';
    ctx.shadowColor = '#06b6d4';
    ctx.shadowBlur = 8;
    ctx.stroke();
    ctx.shadowBlur = 0;
  }

  render();
  return () => {
    stopped = true;
    if (animationFrameId !== null) cancelAnimationFrame(animationFrameId);
    if (isRespCanvas && waveStatus) {
      waveStatus.classList.add('hidden');
    }
  };
}

function renderWaveformEnvelope(canvasId, points) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  canvas.width = canvas.offsetWidth;
  canvas.height = canvas.offsetHeight;

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const midY = canvas.height / 2;
  const step = canvas.width / points.length;

  ctx.fillStyle = '#0d9488';
  points.forEach((val, i) => {
    const barHeight = Math.max(1.5, val * (canvas.height * 0.85));
    const x = i * step;
    ctx.fillRect(x, midY - barHeight / 2, Math.max(1, step - 1), barHeight);
  });
}

function renderMfccBarChart(mfccValues) {
  const canvas = document.getElementById('resp-mfcc-chart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');

  if (state.respMfccChart) {
    state.respMfccChart.destroy();
  }
  if (typeof window.Chart !== 'function') {
    state.respMfccChart = null;
    return;
  }

  const labels = mfccValues.map((_, i) => `C${i + 1}`);

  state.respMfccChart = new window.Chart(ctx, {
    type: 'bar',
    data: {
      labels: labels,
      datasets: [{
        data: mfccValues,
        backgroundColor: '#0d9488',
        borderWidth: 0,
        borderRadius: 2
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false }
      },
      scales: {
        x: {
          ticks: { color: '#64748b', font: { size: 10 } },
          grid: { display: false }
        },
        y: {
          ticks: { color: '#64748b', font: { size: 10 } },
          grid: { color: '#1e293b' }
        }
      }
    }
  });
}

// =====================================================================
// MODULE 3: DIGITAL ARCHIMEDES SPIRAL & MICROGRAPHIA KINEMATICS
// =====================================================================

let spiralPoints = [];
let isDrawingSpiral = false;
let spiralStartTime = null;
let spiralTimerInterval = null;
let spiralCanvasInitialized = false;

function initSpiralCanvas() {
  const canvas = document.getElementById('spiral-canvas');
  if (!canvas) return;

  const rect = canvas.getBoundingClientRect();
  const width = rect.width > 0 ? Math.floor(rect.width) : 520;
  const height = rect.height > 0 ? Math.floor(rect.height) : 360;
  canvas.width = width;
  canvas.height = height;

  drawSpiralTemplate(canvas);

  if (!spiralCanvasInitialized) {
    spiralCanvasInitialized = true;

    // Mouse handlers
    canvas.addEventListener('mousedown', (e) => startSpiralDrawing(getCanvasPos(canvas, e)));
    canvas.addEventListener('mousemove', (e) => {
      if (isDrawingSpiral) drawSpiralPoint(getCanvasPos(canvas, e));
    });
    window.addEventListener('mouseup', stopSpiralDrawing);

    // Touch handlers
    canvas.addEventListener('touchstart', (e) => {
      e.preventDefault();
      if (e.touches.length > 0) startSpiralDrawing(getCanvasPos(canvas, e.touches[0]));
    }, { passive: false });
    canvas.addEventListener('touchmove', (e) => {
      e.preventDefault();
      if (isDrawingSpiral && e.touches.length > 0) drawSpiralPoint(getCanvasPos(canvas, e.touches[0]));
    }, { passive: false });
    window.addEventListener('touchend', stopSpiralDrawing);
  }
}

function getCanvasPos(canvas, evt) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: evt.clientX - rect.left,
    y: evt.clientY - rect.top,
    t: performance.now()
  };
}

function drawSpiralTemplate(canvas) {
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#060913';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const cx = canvas.width / 2;
  const cy = canvas.height / 2;

  // Draw faint reference spiral
  ctx.beginPath();
  ctx.strokeStyle = 'rgba(13, 148, 136, 0.18)';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 4]);

  const a = 2.0;
  const b = 3.5;
  const maxTheta = 6.2 * Math.PI;
  for (let theta = 0; theta <= maxTheta; theta += 0.05) {
    const r = a + b * theta;
    const x = cx + r * Math.cos(theta);
    const y = cy + r * Math.sin(theta);
    if (theta === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.setLineDash([]);

  // Center start indicator
  ctx.beginPath();
  ctx.fillStyle = '#2dd4bf';
  ctx.arc(cx, cy, 4.5, 0, 2 * Math.PI);
  ctx.fill();
}

function startSpiralDrawing(pos) {
  isDrawingSpiral = true;
  spiralPoints = [pos];
  spiralStartTime = Date.now();

  const guideMsg = document.getElementById('spiral-guide-msg');
  if (guideMsg) guideMsg.classList.add('hidden');

  const ptsSpan = document.getElementById('spiral-points-count');
  if (ptsSpan) ptsSpan.textContent = '1 pts';

  const timerSpan = document.getElementById('spiral-timer');
  if (spiralTimerInterval) clearInterval(spiralTimerInterval);
  spiralTimerInterval = setInterval(() => {
    if (!spiralStartTime) return;
    const sec = Math.floor((Date.now() - spiralStartTime) / 1000);
    const ms = Math.floor(((Date.now() - spiralStartTime) % 1000) / 100);
    if (timerSpan) timerSpan.textContent = `00:0${sec}.${ms}`;
  }, 100);

  const canvas = document.getElementById('spiral-canvas');
  const ctx = canvas.getContext('2d');
  ctx.beginPath();
  ctx.moveTo(pos.x, pos.y);
}

function drawSpiralPoint(pos) {
  spiralPoints.push(pos);

  const canvas = document.getElementById('spiral-canvas');
  const ctx = canvas.getContext('2d');

  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 2.2;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  const prev = spiralPoints[spiralPoints.length - 2];
  if (prev) {
    ctx.beginPath();
    ctx.moveTo(prev.x, prev.y);
    ctx.lineTo(pos.x, pos.y);
    ctx.stroke();
  }

  const ptsSpan = document.getElementById('spiral-points-count');
  if (ptsSpan) ptsSpan.textContent = `${spiralPoints.length} pts`;
}

function stopSpiralDrawing() {
  if (!isDrawingSpiral) return;
  isDrawingSpiral = false;
  if (spiralTimerInterval) clearInterval(spiralTimerInterval);
}

function clearSpiralCanvas() {
  spiralPoints = [];
  isDrawingSpiral = false;
  spiralStartTime = null;
  if (spiralTimerInterval) clearInterval(spiralTimerInterval);

  const canvas = document.getElementById('spiral-canvas');
  if (canvas) drawSpiralTemplate(canvas);

  const guideMsg = document.getElementById('spiral-guide-msg');
  if (guideMsg) guideMsg.classList.remove('hidden');

  const ptsSpan = document.getElementById('spiral-points-count');
  if (ptsSpan) ptsSpan.textContent = '0 pts';

  const timerSpan = document.getElementById('spiral-timer');
  if (timerSpan) timerSpan.textContent = '00:00';
}

function loadPresetSpiral(type) {
  clearSpiralCanvas();
  const canvas = document.getElementById('spiral-canvas');
  if (!canvas) return;

  const cx = canvas.width / 2;
  const cy = canvas.height / 2;
  const ctx = canvas.getContext('2d');

  const guideMsg = document.getElementById('spiral-guide-msg');
  if (guideMsg) guideMsg.classList.add('hidden');

  spiralPoints = [];
  const startTime = performance.now();

  const totalPoints = 180;
  const maxTheta = 6.2 * Math.PI;

  for (let i = 0; i < totalPoints; i++) {
    const progress = i / totalPoints;
    const theta = progress * maxTheta;
    const t = startTime + progress * 4500; // 4.5s duration

    let r;
    if (type === 'healthy') {
      r = 3.0 + 3.4 * theta + 1.2 * Math.sin(theta * 2.0);
    } else {
      const decayFactor = 1.0 - progress * 0.45;
      const tremor = 3.8 * Math.sin(2 * Math.PI * 5.2 * (progress * 4.5));
      r = Math.max(3.0, (3.0 + 3.2 * theta * decayFactor) + tremor);
    }

    const x = cx + r * Math.cos(theta);
    const y = cy + r * Math.sin(theta);
    spiralPoints.push({ x, y, t });
  }

  ctx.strokeStyle = type === 'healthy' ? '#2dd4bf' : '#f59e0b';
  ctx.lineWidth = 2.2;
  ctx.lineCap = 'round';
  ctx.beginPath();
  for (let i = 0; i < spiralPoints.length; i++) {
    const pt = spiralPoints[i];
    if (i === 0) ctx.moveTo(pt.x, pt.y);
    else ctx.lineTo(pt.x, pt.y);
  }
  ctx.stroke();

  const ptsSpan = document.getElementById('spiral-points-count');
  if (ptsSpan) ptsSpan.textContent = `${spiralPoints.length} pts (preset)`;

  const timerSpan = document.getElementById('spiral-timer');
  if (timerSpan) timerSpan.textContent = '00:04.5';

  analyzeSpiralDrawing();
}

async function analyzeSpiralDrawing() {
  if (spiralPoints.length < 15) {
    alert("Please draw a continuous spiral on the canvas (or load a preset) before analyzing.");
    return;
  }

  const btn = document.getElementById('btn-analyze-spiral');
  if (btn) {
    btn.disabled = true;
    btn.innerHTML = '<span class="animate-spin mr-1">↻</span> Analyzing...';
  }

  try {
    const res = await fetch('/api/parkinson/test-spiral', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ points: spiralPoints })
    });

    const result = await res.json();
    if (result.status === 'success') {
      renderSpiralResults(result.data);
    } else {
      alert(result.detail || "Spiral kinematic analysis failed.");
    }
  } catch (err) {
    alert("Analysis failed: " + err.message);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = '<i data-lucide="activity" class="h-3.5 w-3.5 mr-1.5"></i><span>Analyze Kinematics</span>';
      if (window.lucide) lucide.createIcons();
    }
  }
}

function renderSpiralResults(data) {
  const badge = document.getElementById('spiral-risk-badge');
  if (badge) {
    badge.textContent = data.risk_badge;
    if (data.risk_color === 'red') {
      badge.className = 'px-2.5 py-0.5 rounded text-xs font-semibold bg-red-950/80 text-red-400 border border-red-800';
    } else if (data.risk_color === 'amber') {
      badge.className = 'px-2.5 py-0.5 rounded text-xs font-semibold bg-amber-950/80 text-amber-400 border border-amber-800';
    } else {
      badge.className = 'px-2.5 py-0.5 rounded text-xs font-semibold bg-emerald-950/80 text-emerald-400 border border-emerald-800';
    }
  }

  const scoreVal = document.getElementById('spiral-score-val');
  if (scoreVal) scoreVal.textContent = `${Math.round(data.risk_score * 100)}% (${data.risk_level})`;

  const scoreBar = document.getElementById('spiral-score-bar');
  if (scoreBar) {
    scoreBar.style.width = `${Math.min(100, Math.round(data.risk_score * 100))}%`;
    scoreBar.className = data.risk_color === 'red' ? 'h-full bg-red-500' : (data.risk_color === 'amber' ? 'h-full bg-amber-500' : 'h-full bg-emerald-500');
  }

  const m = data.metrics;
  if (m) {
    const jerkEl = document.getElementById('spiral-metric-jerk');
    if (jerkEl) jerkEl.textContent = m.drawing_jerk;
    const jerkStat = document.getElementById('spiral-jerk-status');
    if (jerkStat) jerkStat.textContent = `Status: ${m.jerk_status}`;

    const decayEl = document.getElementById('spiral-metric-decay');
    if (decayEl) decayEl.textContent = `${m.micrographia_decay_pct}%`;
    const decayStat = document.getElementById('spiral-decay-status');
    if (decayStat) decayStat.textContent = `Pattern: ${m.micrographia_status}`;

    const tremorEl = document.getElementById('spiral-metric-tremor');
    if (tremorEl) tremorEl.textContent = `${m.peak_tremor_hz} Hz (${m.tremor_power_pct}%)`;

    const durEl = document.getElementById('spiral-metric-duration');
    if (durEl) durEl.textContent = `${m.drawing_duration_sec}s`;
    const stallEl = document.getElementById('spiral-stalls-val');
    if (stallEl) stallEl.textContent = `${m.micro_stalls_count} sub-sec stalls`;
  }

  const interp = document.getElementById('spiral-interpretation');
  if (interp) interp.textContent = data.interpretation;

  // Update multi-modal parkinson state
  state.parkResults.spiral = data;
  evaluateParkinsonComposite();

  // Persist Archimedes spiral kinematic test
  saveTestToHistory({
    disease: 'parkinson',
    test_type: 'spiral',
    test_title: 'Archimedes Spiral Motor Kinematic Test',
    diagnosis: data.risk_badge || 'Archimedes Spiral Motor Kinematics Evaluated',
    risk_level: data.risk_level || (data.risk_color === 'red' ? 'High Risk' : (data.risk_color === 'amber' ? 'Moderate Risk' : 'Normal / Low Risk')),
    risk_color: data.risk_color || 'emerald',
    score: Math.round((data.risk_score || 0.15) * 100),
    summary: data.interpretation || 'Archimedes spiral drawing motor kinematics assessed.',
    metrics: data.metrics || {}
  });
}

// =====================================================================
// MODULE 4: VIRTUAL DYNAMIC ACOUSTIC SPIROMETRY (FEV1 / FVC)
// =====================================================================

let spiroRecording = false;
let spiroMediaStream = null;
let spiroAudioContext = null;
let spiroAnalyser = null;
let spiroProcessor = null;
let spiroPcmSamples = [];
let spiroRecordedBlob = null;
let spiroStartTime = null;
let spiroTimerInterval = null;
let spiroAnimId = null;
let spiroChartInstance = null;

async function toggleSpiroRecording() {
  if (spiroRecording) {
    await stopSpiroRecording();
  } else {
    await startSpiroRecording();
  }
}

async function startSpiroRecording() {
  const startButton = document.getElementById('btn-spiro-record-toggle');
  startButton.disabled = true;
  setMicrophoneSelectorsDisabled(true);
  spiroPcmSamples = [];
  spiroRecordedBlob = null;
  document.getElementById('spiro-recorded-playback').classList.add('hidden');
  document.getElementById('btn-analyze-spiro-recorded').classList.add('hidden');
  setRecordingFeedback('spiro-recording-feedback', 'Allow microphone access. When ready, inhale deeply and blow firmly toward the microphone for about 3–4 seconds.', 'info');

  try {
    const capture = await createMicrophoneCapture(chunk => {
      spiroPcmSamples.push(chunk);
    });
    spiroMediaStream = capture.stream;
    spiroAudioContext = capture.audioContext;
    spiroAnalyser = capture.analyser;
    spiroProcessor = capture.processor;
    startButton.disabled = false;

    spiroRecording = true;
    spiroStartTime = Date.now();

    const recordBtn = document.getElementById('btn-spiro-record-toggle');
    const recordLabel = document.getElementById('btn-spiro-record-label');
    if (recordBtn) recordBtn.className = 'px-3.5 py-1.5 rounded bg-red-900/80 hover:bg-red-800 text-red-200 text-xs font-medium border border-red-700 transition-colors flex items-center gap-2';
    if (recordLabel) recordLabel.textContent = 'Stop recording';

    const idleMsg = document.getElementById('spiro-mic-idle-msg');
    if (idleMsg) idleMsg.classList.add('hidden');
    setRecordingFeedback('spiro-recording-feedback', 'Recording. Take a deep breath, then blow firmly toward the microphone. Select Stop recording when finished.', 'info');

    spiroAnimId = drawSpiroOscilloscope();

    if (spiroTimerInterval) clearInterval(spiroTimerInterval);
    spiroTimerInterval = setInterval(() => {
      const elapsedSec = (Date.now() - spiroStartTime) / 1000.0;
      const timerSpan = document.getElementById('spiro-recording-timer');
      if (timerSpan) {
        const seconds = Math.min(8, Math.floor(elapsedSec));
        timerSpan.textContent = `00:${String(seconds).padStart(2, '0')}`;
      }

      if (elapsedSec >= 8.0) {
        stopSpiroRecording();
      }
    }, 100);
  } catch (err) {
    startButton.disabled = false;
    setMicrophoneSelectorsDisabled(false);
    setRecordingFeedback('spiro-recording-feedback', getMicrophoneErrorMessage(err), 'error');
    const recordLabel = document.getElementById('btn-spiro-record-label');
    if (recordLabel) recordLabel.textContent = 'Record Candle Blow (up to 8s)';
  }
}

async function stopSpiroRecording() {
  if (!spiroRecording) return;
  spiroRecording = false;

  if (spiroTimerInterval) clearInterval(spiroTimerInterval);
  if (spiroAnimId) spiroAnimId();
  spiroAnimId = null;

  const capture = {
    stream: spiroMediaStream,
    processor: spiroProcessor,
    audioContext: spiroAudioContext
  };
  const sampleRate = capture.audioContext ? capture.audioContext.sampleRate : 0;
  spiroMediaStream = null;
  spiroProcessor = null;
  spiroAudioContext = null;

  const recordBtn = document.getElementById('btn-spiro-record-toggle');
  const recordLabel = document.getElementById('btn-spiro-record-label');
  if (recordBtn) recordBtn.className = 'px-3.5 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium border border-slate-700 transition-colors flex items-center gap-2';
  if (recordLabel) recordLabel.textContent = 'Record Candle Blow (up to 8s)';

  try {
    const recording = getRecordedPcm(spiroPcmSamples, sampleRate, 'exhalation');
    if (recording.duration < 1.0) {
      throw new Error('The recording is too short. Record the full exhalation for at least 1 second, then try again.');
    }
    requireAudioInput(recording, 'exhalation');

    spiroRecordedBlob = recording.blob;
    const playback = document.getElementById('spiro-recorded-playback');
    const analyzeBtn = document.getElementById('btn-analyze-spiro-recorded');
    playback.src = URL.createObjectURL(spiroRecordedBlob);
    playback.classList.remove('hidden');
    analyzeBtn.classList.remove('hidden');
    setRecordingFeedback(
      'spiro-recording-feedback',
      `Exhalation captured (${recording.duration.toFixed(1)}s, peak input ${(recording.peakLevel * 100).toFixed(2)}%). Listen to the recording, then analyze it.`,
      recording.peakLevel < 0.0008 ? 'warning' : 'success'
    );
  } catch (err) {
    setRecordingFeedback('spiro-recording-feedback', err.message, 'error');
    document.getElementById('btn-analyze-spiro-recorded').classList.add('hidden');
  } finally {
    await closeMicrophoneCapture(capture.stream, capture.processor, capture.audioContext);
    setMicrophoneSelectorsDisabled(false);
  }
}

function drawSpiroOscilloscope() {
  return drawOscilloscope('spiro-audio-canvas', spiroAnalyser);
}

async function analyzeRecordedSpiroAudio() {
  if (!spiroRecordedBlob) {
    setRecordingFeedback('spiro-recording-feedback', getPleaseProvideInputMessage('exhalation'), 'error');
    return;
  }

  const analyzeBtn = document.getElementById('btn-analyze-spiro-recorded');
  if (analyzeBtn) {
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = 'Processing Flow Dynamics...';
  }

  const formData = new FormData();
  formData.append('file', spiroRecordedBlob, 'forced_exhalation.wav');

  try {
    const res = await fetch('/api/respiratory/test-spirometry', {
      method: 'POST',
      body: formData
    });

    const result = await res.json();
    if (!res.ok || result.status !== 'success') {
      const detail = Array.isArray(result.detail)
        ? result.detail.map(item => item.msg).join('; ')
        : result.detail;
      throw new Error(detail || `Spirometry analysis failed (HTTP ${res.status}).`);
    }
    renderSpirometryResults(result.data);
    setRecordingFeedback('spiro-recording-feedback', 'Analysis complete. Review the result and its limitations below.', 'success');
  } catch (err) {
    setRecordingFeedback('spiro-recording-feedback', `Could not analyze this recording: ${err.message}`, 'error');
  } finally {
    if (analyzeBtn) {
      analyzeBtn.disabled = false;
      analyzeBtn.textContent = 'Analyze Spirometry';
    }
  }
}

async function simulateSpirometryPreset(type) {
  try {
    const res = await fetch(`/api/respiratory/spirometry-preset/${type}`, {
      method: 'POST'
    });
    const json = await res.json();
    if (json.status === 'success') {
      renderSpirometryResults(json.data);
    } else {
      alert(json.detail || "Spirometry preset simulation failed.");
    }
  } catch (err) {
    alert("Spirometry preset error: " + err.message);
  }
}

function renderSpirometryResults(data) {
  const badge = document.getElementById('spiro-risk-badge');
  if (badge) {
    badge.textContent = data.risk_badge;
    if (data.risk_color === 'red') {
      badge.className = 'px-2.5 py-0.5 rounded text-xs font-semibold bg-red-950/80 text-red-400 border border-red-800';
    } else if (data.risk_color === 'amber') {
      badge.className = 'px-2.5 py-0.5 rounded text-xs font-semibold bg-amber-950/80 text-amber-400 border border-amber-800';
    } else {
      badge.className = 'px-2.5 py-0.5 rounded text-xs font-semibold bg-emerald-950/80 text-emerald-400 border border-emerald-800';
    }
  }

  const fev1El = document.getElementById('spiro-metric-fev1');
  if (fev1El) fev1El.textContent = `${data.fev1_liters} L`;

  const fvcEl = document.getElementById('spiro-metric-fvc');
  if (fvcEl) fvcEl.textContent = `${data.fvc_liters} L`;

  const ratioEl = document.getElementById('spiro-metric-ratio');
  if (ratioEl) ratioEl.textContent = `${data.fev1_fvc_percent}%`;

  const pefEl = document.getElementById('spiro-metric-pef');
  if (pefEl) pefEl.textContent = `${data.pef_lps} L/s`;

  const concavityTag = document.getElementById('spiro-concavity-tag');
  if (concavityTag) concavityTag.textContent = `Concavity: ${data.concavity_depth} (${data.concavity_depth > 0.25 ? 'Scooped' : 'Linear'})`;

  const gradeTitle = document.getElementById('spiro-grade-title');
  if (gradeTitle) {
    gradeTitle.textContent = data.simple_status ? `${data.simple_status} (${data.obstruction_grade})` : data.obstruction_grade;
  }

  const interp = document.getElementById('spiro-interpretation');
  if (interp) {
    interp.textContent = data.what_this_means || data.interpretation;
  }

  // Render Flow-Volume Loop Chart (Chart.js)
  renderFlowVolumeChart(data.flow_volume_curve, data.normal_reference_curve);

  // Update multi-modal respiratory state
  state.respResults.spirometry = data;
  evaluateRespiratoryComposite();

  // Persist Virtual Spirometry test
  saveTestToHistory({
    disease: 'respiratory',
    test_type: 'spirometry',
    test_title: 'Virtual Dynamic Acoustic Spirometry Test',
    diagnosis: data.simple_status || (data.fev1_fvc_percent < 70 ? 'Airflow Limitation Detected' : 'Normal Airflow Dynamics'),
    risk_level: data.risk_badge || (data.fev1_fvc_percent < 70 ? 'Obstructive Airflow Pattern' : 'Normal / Low Risk'),
    risk_color: data.risk_color || (data.fev1_fvc_percent < 70 ? 'red' : 'emerald'),
    score: data.fev1_fvc_percent < 70 ? 75.0 : 15.0,
    summary: data.what_this_means || 'Virtual acoustic spirometry test completed.',
    metrics: {
      fev1_liters: data.fev1_liters,
      fvc_liters: data.fvc_liters,
      fev1_fvc_percent: data.fev1_fvc_percent,
      pef_lps: data.pef_lps,
      obstruction_grade: data.obstruction_grade
    }
  });
}

function renderFlowVolumeChart(patientCurve, normalCurve) {
  const canvas = document.getElementById('spiro-chart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const unavailableMessage = document.getElementById('spiro-chart-unavailable');

  if (spiroChartInstance) {
    spiroChartInstance.destroy();
    spiroChartInstance = null;
  }
  if (typeof window.Chart !== 'function') {
    canvas.classList.add('hidden');
    if (unavailableMessage) unavailableMessage.classList.remove('hidden');
    return;
  }

  canvas.classList.remove('hidden');
  if (unavailableMessage) unavailableMessage.classList.add('hidden');
  spiroChartInstance = new window.Chart(ctx, {
    type: 'scatter',
    data: {
      datasets: [
        {
          label: 'Patient Flow Curve',
          data: patientCurve,
          showLine: true,
          borderColor: '#2dd4bf',
          backgroundColor: 'rgba(45, 212, 191, 0.1)',
          borderWidth: 2.5,
          pointRadius: 0,
          tension: 0.2
        },
        {
          label: 'Normal Reference Curve',
          data: normalCurve,
          showLine: true,
          borderColor: '#64748b',
          borderWidth: 1.5,
          borderDash: [5, 5],
          pointRadius: 0,
          tension: 0
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false }
      },
      scales: {
        x: {
          title: { display: true, text: 'Expired Volume (Liters)', color: '#64748b', font: { size: 10 } },
          ticks: { color: '#64748b', font: { size: 10 } },
          grid: { color: '#1e293b' }
        },
        y: {
          title: { display: true, text: 'Flow Rate (L/s)', color: '#64748b', font: { size: 10 } },
          ticks: { color: '#64748b', font: { size: 10 } },
          grid: { color: '#1e293b' },
          min: 0
        }
      }
    }
  });
}

// =====================================================================
// MODULE 5: CONTACTLESS WEBCAM rPPG & RSA CARDIOPULMONARY COUPLING
// =====================================================================

window.rppgScanning = false;
let rppgMediaStream = null;
let rppgAnimFrameId = null;
let rppgStartTime = null;
let rppgSamplesBuffer = [];
let rppgChartInstance = null;

async function startRppgScan() {
  const video = document.getElementById('rppg-video');
  const idleMsg = document.getElementById('rppg-idle-msg');
  const startBtn = document.getElementById('btn-rppg-start');
  const stopBtn = document.getElementById('btn-rppg-stop');
  const faceGuide = document.getElementById('rppg-face-guide');

  try {
    rppgMediaStream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: 'user' },
      audio: false
    });
    if (video) video.srcObject = rppgMediaStream;
  } catch (err) {
    alert("Camera permission denied. Please allow webcam access to evaluate optical capillary perfusion.");
    return;
  }

  window.rppgScanning = true;
  rppgStartTime = Date.now();
  rppgSamplesBuffer = [];

  if (idleMsg) idleMsg.classList.add('hidden');
  if (startBtn) startBtn.classList.add('hidden');
  if (stopBtn) stopBtn.classList.remove('hidden');
  if (faceGuide) faceGuide.classList.add('tracking');

  const pulseDot = document.getElementById('rppg-pulse-dot');
  if (pulseDot) pulseDot.className = 'h-2 w-2 rounded-full bg-emerald-400 pulse-indicator';

  // Off-screen canvas for pixel sampling
  const hiddenCanvas = document.getElementById('rppg-hidden-canvas') || document.createElement('canvas');
  hiddenCanvas.width = 64;
  hiddenCanvas.height = 48;
  const hCtx = hiddenCanvas.getContext('2d', { willReadFrequently: true });

  const scanDurationMs = 15000; // 15 seconds

  const processFrame = () => {
    if (!window.rppgScanning) return;

    const elapsed = Date.now() - rppgStartTime;
    const progress = Math.min(100, Math.round((elapsed / scanDurationMs) * 100));

    const pBar = document.getElementById('rppg-progress-bar');
    const pText = document.getElementById('rppg-progress-text');
    const timer = document.getElementById('rppg-timer');
    if (pBar) pBar.style.width = `${progress}%`;
    if (pText) pText.textContent = `${progress}%`;
    if (timer) timer.textContent = `00:${String(Math.floor(elapsed / 1000)).padStart(2, '0')}`;

    // Sample Green channel ROI (forehead region: center-top 30% of frame)
    if (video && video.readyState >= 2) {
      hCtx.drawImage(video, 0, 0, 64, 48);
      // Sample center rectangle (x: 20..44, y: 10..26)
      const frameData = hCtx.getImageData(20, 10, 24, 16).data;
      let sumGreen = 0;
      const count = frameData.length / 4;
      for (let i = 0; i < frameData.length; i += 4) {
        sumGreen += frameData[i + 1]; // Green channel
      }
      const avgGreen = sumGreen / count;
      rppgSamplesBuffer.push({ t: elapsed, val: avgGreen });
    }

    if (elapsed >= scanDurationMs) {
      finishRppgScan();
    } else {
      rppgAnimFrameId = requestAnimationFrame(processFrame);
    }
  };

  rppgAnimFrameId = requestAnimationFrame(processFrame);
}

function stopRppgScan() {
  window.rppgScanning = false;
  if (rppgAnimFrameId) cancelAnimationFrame(rppgAnimFrameId);

  if (rppgMediaStream) {
    rppgMediaStream.getTracks().forEach(track => track.stop());
    rppgMediaStream = null;
  }

  const startBtn = document.getElementById('btn-rppg-start');
  const stopBtn = document.getElementById('btn-rppg-stop');
  const faceGuide = document.getElementById('rppg-face-guide');
  const pulseDot = document.getElementById('rppg-pulse-dot');

  if (startBtn) startBtn.classList.remove('hidden');
  if (stopBtn) stopBtn.classList.add('hidden');
  if (faceGuide) faceGuide.classList.remove('tracking');
  if (pulseDot) pulseDot.className = 'h-2 w-2 rounded-full bg-slate-600';
}

async function finishRppgScan() {
  stopRppgScan();

  if (rppgSamplesBuffer.length < 90) {
    alert("Insufficient optical scan frames captured. Please ensure steady lighting.");
    return;
  }

  const timer = document.getElementById('rppg-timer');
  if (timer) timer.textContent = 'Analyzing...';

  try {
    const res = await fetch('/api/respiratory/test-rppg', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ samples: rppgSamplesBuffer })
    });

    const result = await res.json();
    if (result.status === 'success') {
      renderRppgResults(result.data);
    } else {
      alert(result.detail || "rPPG telemetry processing failed.");
    }
  } catch (err) {
    alert("rPPG processing error: " + err.message);
  } finally {
    if (timer) timer.textContent = '00:15';
  }
}

async function simulateRppgPreset(type) {
  // Generate 15.0 seconds of synthetic green channel capillary timeseries at 30 fps (450 frames)
  const fs = 30.0;
  const dur = 15.0;
  const numPts = Math.floor(fs * dur);
  const syntheticSamples = [];

  for (let i = 0; i < numPts; i++) {
    const t = i / fs;
    let val;
    if (type === 'healthy') {
      // 72 BPM cardiac pulse coupled with 15 BPM respiration (strong RSA modulation)
      const respFreq = 15.0 / 60.0; // 0.25 Hz
      const respWave = Math.sin(2 * Math.PI * respFreq * t);
      // Instantaneous heart rate modulates with resp wave (62 to 82 BPM)
      const instHr = 72.0 + 12.0 * respWave;
      const cardiacWave = Math.sin(2 * Math.PI * (instHr / 60.0) * t);
      val = 140.0 + 4.5 * cardiacWave + 2.8 * respWave + (Math.random() - 0.5) * 0.4;
    } else {
      // Decoupled / Blunted RSA: 82 BPM pulse monotone with no respiratory rhythm response
      const cardiacWave = Math.sin(2 * Math.PI * (82.0 / 60.0) * t);
      const respWave = 0.5 * Math.sin(2 * Math.PI * 0.35 * t); // weak irregular breath
      val = 138.0 + 4.2 * cardiacWave + respWave + (Math.random() - 0.5) * 0.6;
    }
    syntheticSamples.push({ t: Math.round(t * 1000), val: Math.round(val * 100) / 100 });
  }

  try {
    const res = await fetch('/api/respiratory/test-rppg', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ samples: syntheticSamples })
    });

    const result = await res.json();
    if (result.status === 'success') {
      renderRppgResults(result.data);
    }
  } catch (err) {
    alert("rPPG simulation error: " + err.message);
  }
}

function renderRppgResults(data) {
  const badge = document.getElementById('rppg-risk-badge');
  if (badge) {
    badge.textContent = data.risk_badge;
    if (data.risk_color === 'red') {
      badge.className = 'px-2.5 py-0.5 rounded text-xs font-semibold bg-red-950/80 text-red-400 border border-red-800';
    } else if (data.risk_color === 'amber') {
      badge.className = 'px-2.5 py-0.5 rounded text-xs font-semibold bg-amber-950/80 text-amber-400 border border-amber-800';
    } else {
      badge.className = 'px-2.5 py-0.5 rounded text-xs font-semibold bg-emerald-950/80 text-emerald-400 border border-emerald-800';
    }
  }

  const hrEl = document.getElementById('rppg-metric-hr');
  if (hrEl) hrEl.textContent = `${data.heart_rate_bpm} BPM`;

  const rrEl = document.getElementById('rppg-metric-rr');
  if (rrEl) rrEl.textContent = `${data.respiratory_rate_bpm} BPM`;

  const eiEl = document.getElementById('rppg-metric-ei');
  if (eiEl) eiEl.textContent = data.ei_ratio;

  const rmssdEl = document.getElementById('rppg-metric-rmssd');
  if (rmssdEl) rmssdEl.textContent = `${data.hrv_rmssd_ms} ms`;

  const coherenceTag = document.getElementById('rppg-coherence-tag');
  if (coherenceTag) coherenceTag.textContent = `Coherence: ${data.coherence_score} (${data.autonomic_status})`;

  const statusTitle = document.getElementById('rppg-status-title');
  if (statusTitle) statusTitle.textContent = data.autonomic_status;

  const interp = document.getElementById('rppg-interpretation');
  if (interp) interp.textContent = data.interpretation;

  // Render Chart.js Synchronous Dual Waveforms
  if (data.waveforms) {
    renderRppgChart(data.waveforms.pulse, data.waveforms.respiration);
  }

  // Update multi-modal respiratory state
  state.respResults.vitals = data;
  evaluateRespiratoryComposite();
}

function renderRppgChart(pulseData, respData) {
  const canvas = document.getElementById('rppg-chart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');

  if (rppgChartInstance) {
    rppgChartInstance.destroy();
  }

  rppgChartInstance = new Chart(ctx, {
    type: 'scatter',
    data: {
      datasets: [
        {
          label: 'Cardiac Pulse (rPPG)',
          data: pulseData,
          showLine: true,
          borderColor: '#f87171',
          borderWidth: 2,
          pointRadius: 0,
          tension: 0.3
        },
        {
          label: 'Respiration Rhythm',
          data: respData,
          showLine: true,
          borderColor: '#38bdf8',
          borderWidth: 2.2,
          pointRadius: 0,
          tension: 0.4
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false }
      },
      scales: {
        x: {
          title: { display: true, text: 'Time (seconds)', color: '#64748b', font: { size: 10 } },
          ticks: { color: '#64748b', font: { size: 10 } },
          grid: { color: '#1e293b' }
        },
        y: {
          display: false,
          grid: { display: false }
        }
      }
    }
  });
}

// =====================================================================
// MODULE NAVIGATION & INTERACTIVE GUIDES
// =====================================================================

function toggleGuide(guideId) {
  const guide = document.getElementById(guideId);
  const icon = document.getElementById(`${guideId}-icon`);
  if (!guide) return;
  const isHidden = guide.classList.toggle('hidden');
  const toggle = document.querySelector(`[aria-controls="${guideId}"]`);
  if (toggle) toggle.setAttribute('aria-expanded', String(!isHidden));
  if (icon) {
    icon.style.transform = isHidden ? 'rotate(0deg)' : 'rotate(180deg)';
  }
}

function filterRespStation(station) {
  // Normalize alias
  if (station === 'steth') station = 'auscultation';
  if (station === 'spiro') station = 'spirometry';

  const pillMap = {
    'all': 'pill-resp-all',
    'auscultation': 'pill-resp-ausc',
    'spirometry': 'pill-resp-spiro',
    'rppg': 'pill-resp-rppg'
  };

  Object.entries(pillMap).forEach(([stKey, pillId]) => {
    const pill = document.getElementById(pillId);
    if (pill) {
      if (stKey === station) {
        pill.className = 'px-3 py-1 rounded font-medium bg-teal-900/60 text-teal-300 border border-teal-700 transition-colors';
      } else {
        pill.className = 'px-3 py-1 rounded font-medium text-slate-400 hover:text-slate-200 transition-colors';
      }
    }
  });

  const ausc = document.getElementById('station-resp-auscultation') || document.getElementById('station-resp-steth');
  const spiro = document.getElementById('station-resp-spirometry') || document.getElementById('station-resp-spiro');
  const rppg = document.getElementById('station-resp-rppg');

  if (station === 'all') {
    if (ausc) ausc.classList.remove('hidden');
    if (spiro) spiro.classList.remove('hidden');
    if (rppg) rppg.classList.remove('hidden');
  } else if (station === 'auscultation') {
    if (ausc) ausc.classList.remove('hidden');
    if (spiro) spiro.classList.add('hidden');
    if (rppg) rppg.classList.add('hidden');
  } else if (station === 'spirometry') {
    if (ausc) ausc.classList.add('hidden');
    if (spiro) spiro.classList.remove('hidden');
    if (rppg) rppg.classList.add('hidden');
  } else if (station === 'rppg') {
    if (ausc) ausc.classList.add('hidden');
    if (spiro) spiro.classList.add('hidden');
    if (rppg) rppg.classList.remove('hidden');
  }
}

function filterParkStation(station) {
  // Normalize alias
  if (station === 'vocal') station = 'phonation';
  if (station === 'calib') station = 'calibration';

  const pillMap = {
    'all': 'pill-park-all',
    'phonation': 'pill-park-phon',
    'spiral': 'pill-park-spiral',
    'calibration': 'pill-park-calib'
  };

  Object.entries(pillMap).forEach(([stKey, pillId]) => {
    const pill = document.getElementById(pillId);
    if (pill) {
      if (stKey === station) {
        pill.className = 'px-3 py-1 rounded font-medium bg-amber-950/60 text-amber-300 border border-amber-800 transition-colors';
      } else {
        pill.className = 'px-3 py-1 rounded font-medium text-slate-400 hover:text-slate-200 transition-colors';
      }
    }
  });

  const phon = document.getElementById('station-park-phonation') || document.getElementById('station-park-vocal');
  const spiral = document.getElementById('station-park-spiral');
  const calib = document.getElementById('station-park-calibration');

  if (station === 'all') {
    if (phon) phon.classList.remove('hidden');
    if (spiral) spiral.classList.remove('hidden');
    if (calib) calib.classList.remove('hidden');
  } else if (station === 'phonation') {
    if (phon) phon.classList.remove('hidden');
    if (spiral) spiral.classList.add('hidden');
    if (calib) calib.classList.add('hidden');
  } else if (station === 'spiral') {
    if (phon) phon.classList.add('hidden');
    if (spiral) spiral.classList.remove('hidden');
    if (calib) calib.classList.add('hidden');
    setTimeout(initSpiralCanvas, 50);
  } else if (station === 'calibration') {
    if (phon) phon.classList.add('hidden');
    if (spiral) spiral.classList.add('hidden');
    if (calib) calib.classList.remove('hidden');
  }
}

// =====================================================================
// MULTI-MODAL COMPOSITE DIAGNOSTICS & EVALUATION
// =====================================================================

async function evaluateRespiratoryComposite() {
  if (!state.respResults.auscultation && !state.respResults.spirometry && !state.respResults.vitals && !state.respResults.other) {
    return;
  }

  try {
    const res = await fetch('/api/respiratory/composite-predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        auscultation: state.respResults.auscultation,
        spirometry: state.respResults.spirometry,
        vitals: state.respResults.vitals,
        other: state.respResults.other || null
      })
    });
    const json = await res.json();
    if (json.status === 'success') {
      const data = json.data || json;
      state.respComposite = data;
      renderRespiratoryCompositeUI(data);

      // Persist to diagnostic history
      saveTestToHistory({
        disease_category: 'respiratory',
        test_type: 'Multi-Modal Respiratory Panel',
        primary_verdict: data.overall_status || data.composite_risk_level || data.risk_badge || 'Respiratory Screening',
        risk_level: data.composite_risk_level || (data.risk_color === 'red' ? 'High Risk' : (data.risk_color === 'amber' ? 'Moderate Risk' : 'Low Risk')),
        risk_score: data.composite_score,
        summary: data.plain_language_summary || data.plain_summary || 'Multi-modal respiratory evaluation completed.',
        test_data: {
          composite: data,
          auscultation: state.respResults.auscultation,
          spirometry: state.respResults.spirometry,
          vitals: state.respResults.vitals
        }
      });
    }
  } catch (err) {
    console.warn("Respiratory composite prediction failed:", err);
  }
}

function renderRespiratoryCompositeUI(data) {
  const badge = document.getElementById('resp-composite-badge');
  const summary = document.getElementById('resp-composite-summary');
  const findings = document.getElementById('resp-composite-findings');
  const indexVal = document.getElementById('resp-weighted-index-val');
  const distBar = document.getElementById('resp-weight-distribution-bar');
  const cardsContainer = document.getElementById('resp-weight-cards');
  const rationaleNote = document.getElementById('resp-weight-rationale-note');

  const riskBadge = data.risk_badge || data.overall_badge || data.composite_risk_level || 'Awaiting Test Data';
  if (badge) {
    badge.textContent = riskBadge;
    if (data.risk_color === 'red') {
      badge.className = 'px-3 py-1 rounded-full text-xs font-bold bg-red-950 text-red-300 border border-red-800';
    } else if (data.risk_color === 'amber') {
      badge.className = 'px-3 py-1 rounded-full text-xs font-bold bg-amber-950 text-amber-300 border border-amber-800';
    } else {
      badge.className = 'px-3 py-1 rounded-full text-xs font-bold bg-emerald-950 text-emerald-300 border border-emerald-800';
    }
  }

  if (summary) {
    summary.textContent = data.plain_language_summary || data.plain_summary || 'All completed tests evaluated.';
  }

  // Render Weighted Risk Index
  if (indexVal && data.composite_score !== undefined) {
    indexVal.textContent = `Experimental weighted summary: ${data.composite_score}%`;
    indexVal.className = `font-bold text-sm ${data.risk_color === 'red' ? 'text-red-400' : (data.risk_color === 'amber' ? 'text-amber-400' : 'text-teal-300')}`;
  }

  // Render Dynamic Weight Distribution Bar
  if (distBar && data.weight_breakdown && data.weight_breakdown.length > 0) {
    distBar.innerHTML = data.weight_breakdown.map(wb => {
      const color = wb.rank === 1 ? 'bg-teal-500' : (wb.rank === 2 ? 'bg-cyan-500' : 'bg-blue-500');
      return `<div class="h-full ${color} transition-all duration-500" style="width: ${wb.assigned_weight_pct}%" title="${wb.test_name}: ${wb.assigned_weight_pct}%"></div>`;
    }).join('');
  }

  // Render Individual Station Weight Cards
  if (cardsContainer && data.weight_breakdown && data.weight_breakdown.length > 0) {
    cardsContainer.innerHTML = data.weight_breakdown.map(wb => {
      const isTop = wb.rank === 1;
      const borderCol = isTop ? 'border-teal-500/60 bg-teal-950/40' : 'border-slate-800 bg-slate-900/80';
      const badgeCol = isTop ? 'bg-teal-500/20 text-teal-300 border border-teal-500/40' : 'bg-slate-800 text-slate-300 border border-slate-700';
      const statusCol = wb.risk_color === 'red' ? 'text-red-400' : (wb.risk_color === 'amber' ? 'text-amber-400' : 'text-emerald-400');

      return `
        <div class="rounded-lg p-3 border ${borderCol} space-y-2 flex flex-col justify-between">
          <div class="space-y-1">
            <div class="flex items-center justify-between gap-1">
              <span class="text-xs font-bold text-slate-100">${wb.test_name}</span>
              <span class="text-[10px] font-bold px-1.5 py-0.5 rounded ${badgeCol}">
                ${isTop ? '★ HIGHEST: ' : ''}${wb.assigned_weight_pct}% Weight
              </span>
            </div>
            <div class="text-[10px] ${isTop ? 'text-teal-400 font-semibold' : 'text-slate-400'}">${wb.priority}</div>
          </div>
          <div class="pt-2 border-t border-slate-800/80 space-y-1 text-xs">
            <div class="flex justify-between">
              <span class="text-slate-400 text-[11px]">Station Risk Score:</span>
              <span class="font-mono font-semibold ${statusCol}">${wb.individual_score}%</span>
            </div>
            <div class="flex justify-between">
              <span class="text-slate-400 text-[11px]">Weighted Impact:</span>
              <span class="font-mono font-bold text-slate-200">+${wb.weighted_contribution}%</span>
            </div>
            <div class="text-[10px] text-slate-300 font-medium truncate pt-0.5" title="${wb.status}">
              Status: <span class="${statusCol}">${wb.status}</span>
            </div>
          </div>
        </div>
      `;
    }).join('');
  }

  if (rationaleNote && data.clinical_evidence_rationale) {
    rationaleNote.textContent = `Experimental heuristic: ${data.clinical_evidence_rationale}`;
  }

  const items = data.findings || data.individual_findings;
  if (findings && items && items.length > 0) {
    findings.classList.remove('hidden');
    findings.innerHTML = items.map(f => {
      if (typeof f === 'string') {
        return `<div class="flex items-start gap-2 py-1.5 border-t border-slate-800/80">
          <span class="h-2 w-2 rounded-full bg-teal-400 mt-1 shrink-0"></span>
          <span class="text-xs text-slate-200">${f}</span>
        </div>`;
      } else {
        return `<div class="flex items-start gap-2 py-1.5 border-t border-slate-800/80">
          <span class="font-bold text-teal-400 shrink-0 text-xs">${f.station || f.test || 'Finding'}:</span>
          <span class="text-xs text-slate-200">${f.finding} ${f.clinical_meaning ? `<span class="text-slate-400">(${f.clinical_meaning})</span>` : ''}</span>
        </div>`;
      }
    }).join('');
  }

  if (window.lucide) {
    lucide.createIcons();
  }
}

async function evaluateParkinsonComposite() {
  if (!state.parkResults.vocal && !state.parkResults.spiral && !state.parkResults.other) {
    return;
  }

  try {
    const res = await fetch('/api/parkinson/composite-predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        vocal: state.parkResults.vocal,
        spiral: state.parkResults.spiral,
        other: state.parkResults.other || null
      })
    });
    const json = await res.json();
    if (json.status === 'success') {
      const data = json.data || json;
      state.parkComposite = data;
      renderParkinsonCompositeUI(data);

      // Persist to diagnostic history
      saveTestToHistory({
        disease_category: 'parkinson',
        test_type: 'Multi-Modal Parkinson Panel',
        primary_verdict: data.overall_status || data.composite_risk_level || data.risk_badge || "Parkinson's Assessment",
        risk_level: data.composite_risk_level || (data.risk_color === 'red' ? 'High Risk' : (data.risk_color === 'amber' ? 'Moderate Risk' : 'Low Risk')),
        risk_score: data.composite_score,
        summary: data.plain_language_summary || data.plain_summary || "Multi-modal Parkinson's motor & voice evaluation completed.",
        test_data: {
          composite: data,
          vocal: state.parkResults.vocal,
          spiral: state.parkResults.spiral
        }
      });
    }
  } catch (err) {
    console.warn("Parkinson composite prediction failed:", err);
  }
}

function renderParkinsonCompositeUI(data) {
  const badge = document.getElementById('park-composite-badge');
  const summary = document.getElementById('park-composite-summary');
  const findings = document.getElementById('park-composite-findings');
  const indexVal = document.getElementById('park-weighted-index-val');
  const distBar = document.getElementById('park-weight-distribution-bar');
  const cardsContainer = document.getElementById('park-weight-cards');
  const rationaleNote = document.getElementById('park-weight-rationale-note');

  const riskBadge = data.risk_badge || data.overall_badge || data.composite_risk_level || 'Awaiting Test Data';
  if (badge) {
    badge.textContent = riskBadge;
    if (data.risk_color === 'red') {
      badge.className = 'px-3 py-1 rounded-full text-xs font-bold bg-red-950 text-red-300 border border-red-800';
    } else if (data.risk_color === 'amber') {
      badge.className = 'px-3 py-1 rounded-full text-xs font-bold bg-amber-950 text-amber-300 border border-amber-800';
    } else {
      badge.className = 'px-3 py-1 rounded-full text-xs font-bold bg-emerald-950 text-emerald-300 border border-emerald-800';
    }
  }

  if (summary) {
    summary.textContent = data.plain_language_summary || data.plain_summary || 'All completed tests evaluated.';
  }

  // Render Weighted Risk Index
  if (indexVal && data.composite_score !== undefined) {
    indexVal.textContent = `Experimental weighted summary: ${data.composite_score}%`;
    indexVal.className = `font-bold text-sm ${data.risk_color === 'red' ? 'text-red-400' : (data.risk_color === 'amber' ? 'text-amber-400' : 'text-amber-300')}`;
  }

  // Render Dynamic Weight Distribution Bar
  if (distBar && data.weight_breakdown && data.weight_breakdown.length > 0) {
    distBar.innerHTML = data.weight_breakdown.map(wb => {
      const color = wb.rank === 1 ? 'bg-amber-500' : (wb.rank === 2 ? 'bg-orange-500' : 'bg-yellow-500');
      return `<div class="h-full ${color} transition-all duration-500" style="width: ${wb.assigned_weight_pct}%" title="${wb.test_name}: ${wb.assigned_weight_pct}%"></div>`;
    }).join('');
  }

  // Render Individual Station Weight Cards
  if (cardsContainer && data.weight_breakdown && data.weight_breakdown.length > 0) {
    cardsContainer.innerHTML = data.weight_breakdown.map(wb => {
      const isTop = wb.rank === 1;
      const borderCol = isTop ? 'border-amber-500/60 bg-amber-950/40' : 'border-slate-800 bg-slate-900/80';
      const badgeCol = isTop ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40' : 'bg-slate-800 text-slate-300 border border-slate-700';
      const statusCol = wb.risk_color === 'red' ? 'text-red-400' : (wb.risk_color === 'amber' ? 'text-amber-400' : 'text-emerald-400');

      return `
        <div class="rounded-lg p-3 border ${borderCol} space-y-2 flex flex-col justify-between">
          <div class="space-y-1">
            <div class="flex items-center justify-between gap-1">
              <span class="text-xs font-bold text-slate-100">${wb.test_name}</span>
              <span class="text-[10px] font-bold px-1.5 py-0.5 rounded ${badgeCol}">
                ${isTop ? '★ HIGHEST: ' : ''}${wb.assigned_weight_pct}% Weight
              </span>
            </div>
            <div class="text-[10px] ${isTop ? 'text-amber-400 font-semibold' : 'text-slate-400'}">${wb.priority}</div>
          </div>
          <div class="pt-2 border-t border-slate-800/80 space-y-1 text-xs">
            <div class="flex justify-between">
              <span class="text-slate-400 text-[11px]">Station Risk Score:</span>
              <span class="font-mono font-semibold ${statusCol}">${wb.individual_score}%</span>
            </div>
            <div class="flex justify-between">
              <span class="text-slate-400 text-[11px]">Weighted Impact:</span>
              <span class="font-mono font-bold text-slate-200">+${wb.weighted_contribution}%</span>
            </div>
            <div class="text-[10px] text-slate-300 font-medium truncate pt-0.5" title="${wb.status}">
              Status: <span class="${statusCol}">${wb.status}</span>
            </div>
          </div>
        </div>
      `;
    }).join('');
  }

  if (rationaleNote && data.clinical_evidence_rationale) {
    rationaleNote.textContent = `Experimental heuristic: ${data.clinical_evidence_rationale}`;
  }

  const items = data.findings || data.individual_findings;
  if (findings && items && items.length > 0) {
    findings.classList.remove('hidden');
    findings.innerHTML = items.map(f => {
      if (typeof f === 'string') {
        return `<div class="flex items-start gap-2 py-1.5 border-t border-slate-800/80">
          <span class="h-2 w-2 rounded-full bg-amber-400 mt-1 shrink-0"></span>
          <span class="text-xs text-slate-200">${f}</span>
        </div>`;
      } else {
        return `<div class="flex items-start gap-2 py-1.5 border-t border-slate-800/80">
          <span class="font-bold text-amber-400 shrink-0 text-xs">${f.test || f.station || 'Finding'}:</span>
          <span class="text-xs text-slate-200">${f.finding} ${f.clinical_meaning ? `<span class="text-slate-400">(${f.clinical_meaning})</span>` : ''}</span>
        </div>`;
      }
    }).join('');
  }

  if (window.lucide) {
    lucide.createIcons();
  }
}

function initializeDefaultWeightageUI() {
  const respCards = document.getElementById('resp-weight-cards');
  if (respCards && respCards.children.length === 0) {
    respCards.innerHTML = `
      <div class="rounded-lg p-3 border border-teal-500/50 bg-teal-950/30 space-y-2">
        <div class="flex items-center justify-between">
          <span class="text-xs font-bold text-slate-100">Lung Audio & Breath Sound</span>
          <span class="text-[10px] font-bold px-1.5 py-0.5 rounded bg-teal-500/20 text-teal-300 border border-teal-500/40">★ HIGHEST: 55-65%</span>
        </div>
        <div class="text-[10px] text-teal-400 font-semibold">Frontline Physical Biomarker (ICBHI / GOLD)</div>
        <p class="text-[11px] text-slate-300 pt-1 border-t border-slate-800/80">Directly detects wheezing and crackles from narrowed bronchi before irreversible airflow loss.</p>
      </div>
      <div class="rounded-lg p-3 border border-slate-800 bg-slate-900/80 space-y-2">
        <div class="flex items-center justify-between">
          <span class="text-xs font-bold text-slate-100">Virtual Dynamic Spirometry</span>
          <span class="text-[10px] font-bold px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">30-35% Weight</span>
        </div>
        <div class="text-[10px] text-slate-400">Aeroacoustic Airflow (FEV1/FVC)</div>
        <p class="text-[11px] text-slate-300 pt-1 border-t border-slate-800/80">Quantifies dynamic exhalation volume and airflow limitation against standard 70% threshold.</p>
      </div>
      <div class="rounded-lg p-3 border border-slate-800 bg-slate-900/80 space-y-2">
        <div class="flex items-center justify-between">
          <span class="text-xs font-bold text-slate-100">Cardiopulmonary Vitals</span>
          <span class="text-[10px] font-bold px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">15% Weight</span>
        </div>
        <div class="text-[10px] text-slate-400">Autonomic Coupling & Breathing Rate</div>
        <p class="text-[11px] text-slate-300 pt-1 border-t border-slate-800/80">Monitors resting tachypnea (>22 BPM) and vagal respiratory sinus arrhythmia (RSA) E:I ratio.</p>
      </div>
    `;
  }

  const parkCards = document.getElementById('park-weight-cards');
  if (parkCards && parkCards.children.length === 0) {
    parkCards.innerHTML = `
      <div class="rounded-lg p-3 border border-amber-500/50 bg-amber-950/30 space-y-2">
        <div class="flex items-center justify-between">
          <span class="text-xs font-bold text-slate-100">Sustained 'Ahhh' Phonation</span>
          <span class="text-[10px] font-bold px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/40">★ HIGHEST: 60-65%</span>
        </div>
        <div class="text-[10px] text-amber-400 font-semibold">Earliest Prodromal Biomarker (Oxford Study)</div>
        <p class="text-[11px] text-slate-300 pt-1 border-t border-slate-800/80">Vocal fold micro-tremors and dysphonia appear 5-10 years prior to skeletal motor signs.</p>
      </div>
      <div class="rounded-lg p-3 border border-slate-800 bg-slate-900/80 space-y-2">
        <div class="flex items-center justify-between">
          <span class="text-xs font-bold text-slate-100">Archimedes Spiral Draw</span>
          <span class="text-[10px] font-bold px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">30-35% Weight</span>
        </div>
        <div class="text-[10px] text-slate-400">Fine-Motor Tremor & Kinematics</div>
        <p class="text-[11px] text-slate-300 pt-1 border-t border-slate-800/80">Detects 4-7 Hz action tremor, kinematic drawing jerk, and micrographia loop amplitude decay.</p>
      </div>
      <div class="rounded-lg p-3 border border-slate-800 bg-slate-900/80 space-y-2">
        <div class="flex items-center justify-between">
          <span class="text-xs font-bold text-slate-100">Secondary Biomarkers</span>
          <span class="text-[10px] font-bold px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">10% Weight</span>
        </div>
        <div class="text-[10px] text-slate-400">Nonlinear Entropy & Presets</div>
        <p class="text-[11px] text-slate-300 pt-1 border-t border-slate-800/80">Cross-validates RPDE, DFA, PPE entropy and baseline motor clinical profiles.</p>
      </div>
    `;
  }
}

// =====================================================================
// CLINICAL DOCTOR REPORT GENERATOR (PRINT & PDF)
// =====================================================================

function openDoctorReport(centerType) {
  const container = document.getElementById('report-paper-content');
  const modal = document.getElementById('report-modal');
  if (!container || !modal) return;

  const dateStr = new Date().toLocaleDateString('en-US', {
    weekday: 'long',
    year: 'numeric',
    month: 'long',
    day: 'numeric'
  });
  const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  const reportId = `NB-${centerType === 'respiratory' ? 'RESP' : 'PARK'}-${Math.floor(100000 + Math.random() * 900000)}`;

  let html = '';

  if (centerType === 'respiratory') {
    const comp = state.respComposite || {
      overall_status: 'Awaiting Completed Station',
      composite_risk_level: 'Screening Incomplete',
      risk_badge: 'Awaiting Completed Station',
      risk_color: 'slate',
      plain_language_summary: 'Partial respiratory tests recorded. Recommend completing auscultation, spirometry, and vitals.',
      plain_summary: 'Partial respiratory tests recorded. Recommend completing auscultation, spirometry, and vitals.',
      findings: []
    };
    const ausc = state.respResults.auscultation;
    const spiro = state.respResults.spirometry;
    const rppg = state.respResults.vitals;

    const riskColorClass = comp.risk_color === 'red' ? 'text-red-700 bg-red-50 border-red-300' :
      (comp.risk_color === 'amber' ? 'text-amber-700 bg-amber-50 border-amber-300' : 'text-emerald-700 bg-emerald-50 border-emerald-300');

    html = `
      <div class="border-b-2 border-slate-900 pb-4 flex flex-col sm:flex-row justify-between items-start gap-2">
        <div>
          <h1 class="text-xl font-black tracking-tight text-slate-900">NEUROBREATH-AI HEALTH SCREENING SUMMARY</h1>
          <p class="text-xs font-semibold text-slate-600 uppercase tracking-wider">Multi-Modal Respiratory & Cardiopulmonary Health Evaluation</p>
          <p class="text-[11px] text-slate-500 mt-0.5">Preliminary screening output for discussion with a qualified healthcare professional</p>
        </div>
        <div class="text-left sm:text-right text-xs text-slate-600 font-mono">
          <p class="font-bold text-slate-900">REPORT ID: ${reportId}</p>
          <p>Generated: ${dateStr}</p>
          <p>${timeStr}</p>
        </div>
      </div>

      <!-- Editable Patient & Consultation Details -->
      <div class="grid grid-cols-2 sm:grid-cols-4 gap-3 bg-slate-50 p-3.5 rounded border border-slate-200 text-xs">
        <div>
          <label class="text-slate-500 block text-[10px] uppercase font-semibold">Patient Name</label>
          <input type="text" id="report-patient-name" value="" placeholder="Not provided" class="w-full bg-white border border-slate-300 rounded px-2 py-0.5 text-xs text-slate-900 font-semibold focus:outline-none focus:border-teal-500">
        </div>
        <div>
          <label class="text-slate-500 block text-[10px] uppercase font-semibold">Patient ID / MRN</label>
          <input type="text" id="report-patient-mrn" value="" placeholder="Not provided" class="w-full bg-white border border-slate-300 rounded px-2 py-0.5 text-xs text-slate-900 font-mono font-semibold focus:outline-none focus:border-teal-500">
        </div>
        <div>
          <label class="text-slate-500 block text-[10px] uppercase font-semibold">Age / Biological Sex</label>
          <input type="text" id="report-patient-age-sex" value="" placeholder="Not provided" class="w-full bg-white border border-slate-300 rounded px-2 py-0.5 text-xs text-slate-900 font-semibold focus:outline-none focus:border-teal-500">
        </div>
        <div>
          <label class="text-slate-500 block text-[10px] uppercase font-semibold">Referring Clinic / Unit</label>
          <input type="text" id="report-patient-clinic" value="" placeholder="Not provided" class="w-full bg-white border border-slate-300 rounded px-2 py-0.5 text-xs text-slate-900 font-semibold focus:outline-none focus:border-teal-500">
        </div>
      </div>

      <!-- Primary Diagnostic Impression -->
      <div class="p-4 rounded-lg border ${riskColorClass} space-y-2">
        <div class="flex items-center justify-between">
          <span class="text-xs font-bold uppercase tracking-wide">Respiratory screening summary:</span>
          <span class="px-2.5 py-0.5 rounded text-xs font-bold uppercase border">${comp.risk_badge || comp.overall_badge || comp.composite_risk_level}</span>
        </div>
        <h2 class="text-base font-bold text-slate-900">${comp.overall_status || comp.composite_risk_level}</h2>
        <div class="text-xs text-slate-800 space-y-1">
          <p class="font-medium leading-relaxed">${comp.plain_language_summary || comp.plain_summary}</p>
        </div>
        <div class="text-[11px] text-slate-600 pt-1 border-t border-slate-300">
          <strong>Assessment overview:</strong> This summary combines available screening outputs. It is not a diagnosis; individual model results are not changed by the experimental composite.
        </div>
      </div>

      <!-- Diagnostic Station Biomarkers Table -->
      <div class="space-y-2">
        <h3 class="text-xs font-bold text-slate-900 uppercase tracking-wider border-b border-slate-200 pb-1">Station Telemetry & Objective Clinical Metrics</h3>
        <table class="w-full text-xs text-left border-collapse border border-slate-200">
          <thead>
            <tr class="bg-slate-100 text-slate-700 font-semibold border-b border-slate-200">
              <th class="p-2 border-r border-slate-200">Diagnostic Station</th>
              <th class="p-2 border-r border-slate-200">Key Parameters Measured</th>
              <th class="p-2 border-r border-slate-200">Observed Telemetry</th>
              <th class="p-2 border-r border-slate-200">Reference Norm</th>
              <th class="p-2 text-right">Clinical Stratum</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-slate-200 text-slate-800">
            <tr>
              <td class="p-2 font-medium border-r border-slate-200">Station 1: Lung Sounds</td>
              <td class="p-2 border-r border-slate-200">Acoustic Wheeze / Crackle Classification</td>
              <td class="p-2 font-mono border-r border-slate-200">${ausc ? (ausc.prediction + ' (' + Math.round(ausc.confidence * 100) + '% confidence)') : 'Not tested'}</td>
              <td class="p-2 border-r border-slate-200">Vesicular Normal</td>
              <td class="p-2 text-right font-semibold ${ausc && ausc.prediction === 'COPD' ? 'text-red-600' : 'text-emerald-600'}">${ausc ? (ausc.risk_badge || ausc.prediction) : '--'}</td>
            </tr>
            <tr>
              <td class="p-2 font-medium border-r border-slate-200">Station 2: Spirometry</td>
              <td class="p-2 border-r border-slate-200">FEV1 / FVC Ratio & Peak Flow (PEF)</td>
              <td class="p-2 font-mono border-r border-slate-200">${spiro ? ('Ratio: ' + spiro.fev1_fvc_percent + '% | FEV1: ' + spiro.fev1_liters + 'L | PEF: ' + spiro.pef_lps + ' L/s') : 'Not tested'}</td>
              <td class="p-2 border-r border-slate-200">Ratio &ge; 70.0%</td>
              <td class="p-2 text-right font-semibold ${spiro && spiro.fev1_fvc_percent < 70 ? 'text-red-600' : 'text-emerald-600'}">${spiro ? (spiro.simple_status || spiro.obstruction_grade) : '--'}</td>
            </tr>
            <tr>
              <td class="p-2 font-medium border-r border-slate-200">Station 3: Webcam Vitals</td>
              <td class="p-2 border-r border-slate-200">RSA Expiratory:Inspiratory Coupling & BPM</td>
              <td class="p-2 font-mono border-r border-slate-200">${rppg ? ('HR: ' + rppg.heart_rate_bpm + ' BPM | RR: ' + rppg.respiratory_rate_bpm + ' BPM | RSA: ' + rppg.ei_ratio) : 'Not tested'}</td>
              <td class="p-2 border-r border-slate-200">RSA E:I &ge; 1.20 | RR: 12-20</td>
              <td class="p-2 text-right font-semibold ${rppg && rppg.ei_ratio < 1.20 ? 'text-amber-600' : 'text-emerald-600'}">${rppg ? rppg.autonomic_status : '--'}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <!-- Experimental multi-modal weighting -->
      <div class="space-y-2 p-3.5 rounded bg-slate-50 border border-slate-200 text-xs">
        <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-300 pb-1.5">
          <div>
            <h3 class="font-bold text-slate-900 uppercase tracking-wide">Experimental multi-modal weighting</h3>
            <p class="text-[10px] text-slate-500">Prototype summary only; the weights have not been clinically validated.</p>
          </div>
          <span class="px-2.5 py-0.5 rounded text-xs font-bold ${riskColorClass} border self-start sm:self-auto">
            Experimental weighted summary: ${comp.composite_score !== undefined ? comp.composite_score + '%' : '--'}
          </span>
        </div>

        <table class="w-full text-xs text-left border-collapse border border-slate-200 mt-2">
          <thead>
            <tr class="bg-slate-100 text-slate-700 font-semibold border-b border-slate-200">
              <th class="p-2 border-r border-slate-200">Diagnostic Modality</th>
              <th class="p-2 border-r border-slate-200">Prototype weight & priority</th>
              <th class="p-2 border-r border-slate-200">Objective Observed Finding</th>
              <th class="p-2 border-r border-slate-200">Station Risk Score</th>
              <th class="p-2 text-right">Weighted Contribution</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-slate-200 text-slate-800">
            ${(comp.weight_breakdown && comp.weight_breakdown.length > 0) ? comp.weight_breakdown.map(wb => `
              <tr>
                <td class="p-2 font-medium border-r border-slate-200">${wb.test_name}</td>
                <td class="p-2 border-r border-slate-200">
                  <span class="font-bold ${wb.rank === 1 ? 'text-teal-700' : 'text-slate-700'}">${wb.assigned_weight_pct}%</span>
                  <span class="text-[10px] text-slate-500 block">${wb.priority}</span>
                </td>
                <td class="p-2 font-mono border-r border-slate-200">${wb.status}</td>
                <td class="p-2 font-mono border-r border-slate-200">${wb.individual_score}%</td>
                <td class="p-2 text-right font-mono font-bold ${wb.risk_color === 'red' ? 'text-red-600' : (wb.risk_color === 'amber' ? 'text-amber-600' : 'text-emerald-600')}">+${wb.weighted_contribution}%</td>
              </tr>
            `).join('') : `
              <tr>
                <td class="p-2 font-medium border-r border-slate-200">Lung Audio & Breath Sound</td>
                <td class="p-2 border-r border-slate-200 font-bold text-teal-700">Not available</td>
                <td class="p-2 font-mono border-r border-slate-200">${ausc ? ausc.prediction : 'Pending'}</td>
                <td class="p-2 font-mono border-r border-slate-200">${ausc ? (ausc.confidence ? Math.round(ausc.confidence * 100) + '%' : 'Tested') : '--'}</td>
                <td class="p-2 text-right font-mono font-bold text-teal-700">${ausc ? 'Primary Driver' : '--'}</td>
              </tr>
              <tr>
                <td class="p-2 font-medium border-r border-slate-200">Virtual Dynamic Spirometry</td>
                <td class="p-2 border-r border-slate-200 font-semibold text-slate-700">Not available</td>
                <td class="p-2 font-mono border-r border-slate-200">${spiro ? 'Ratio: ' + spiro.fev1_fvc_percent + '%' : 'Pending'}</td>
                <td class="p-2 font-mono border-r border-slate-200">${spiro ? spiro.fev1_fvc_percent + '%' : '--'}</td>
                <td class="p-2 text-right font-mono font-bold text-cyan-700">${spiro ? 'Secondary Driver' : '--'}</td>
              </tr>
              <tr>
                <td class="p-2 font-medium border-r border-slate-200">Cardiopulmonary Vitals</td>
                <td class="p-2 border-r border-slate-200 font-semibold text-slate-700">Not available</td>
                <td class="p-2 font-mono border-r border-slate-200">${rppg ? 'RR: ' + rppg.respiratory_rate_bpm + ' BPM' : 'Pending'}</td>
                <td class="p-2 font-mono border-r border-slate-200">${rppg ? rppg.respiratory_rate_bpm + ' BPM' : '--'}</td>
                <td class="p-2 text-right font-mono font-bold text-blue-700">${rppg ? 'Supplemental' : '--'}</td>
              </tr>
            `}
          </tbody>
        </table>

        <div class="bg-teal-50/70 p-2.5 rounded border border-teal-200 text-[11px] text-teal-900 leading-relaxed mt-2">
          <strong>Important:</strong> This composite uses experimental prototype weights and is not clinically validated. Review the individual screening outputs and discuss concerns with a qualified healthcare professional.
        </div>
      </div>

      <!-- Screening disclaimer -->
      <div class="space-y-2 bg-slate-50 p-3 rounded border border-slate-200 text-xs text-slate-800">
        <strong>Screening only:</strong> This report does not provide a diagnosis or treatment plan. Please discuss health concerns with a qualified healthcare professional.
      </div>

      <!-- Clinician Notes (Editable) -->
      <div class="space-y-1 bg-slate-50 p-3 rounded border border-slate-200 text-xs text-slate-800">
        <label class="font-bold text-slate-900 uppercase block">Physician / Clinician Assessment Notes & Orders:</label>
        <textarea id="report-physician-notes" rows="3" class="w-full bg-white border border-slate-300 rounded p-2 text-xs text-slate-800 placeholder-slate-400 focus:outline-none focus:border-teal-600" placeholder="Type doctor clinical remarks, prescribed bronchodilators, pulmonary rehab referrals, or follow-up schedule here..."></textarea>
      </div>

      <!-- Physician Attestation & Signature Line -->
      <div class="pt-4 border-t border-slate-300 grid grid-cols-2 gap-6 text-xs text-slate-600">
        <div>
          <p class="font-semibold text-slate-900">Reviewing Pulmonologist / Physician Attestation:</p>
          <p class="text-[11px] text-slate-500 mt-0.5">I certify that I have reviewed this automated multi-modal screening record.</p>
          <div class="mt-7 border-b border-slate-400 w-4/5"></div>
          <p class="text-[10px] text-slate-400 mt-1">Physician Signature & License Number / NPI</p>
        </div>
        <div class="text-right">
          <p class="font-semibold text-slate-900">Attestation Date & Time:</p>
          <p class="text-[11px] text-slate-500 mt-0.5">${dateStr} - ${timeStr}</p>
          <div class="mt-7 border-b border-slate-400 ml-auto w-3/5"></div>
          <p class="text-[10px] text-slate-400 mt-1">Authorized Medical Stamp / Signature</p>
        </div>
      </div>

      <div class="text-[10px] text-slate-500 border-t border-slate-200 pt-2 text-center">
        * Clinical Decision Support Notice: NeuroBreathe AI is an adjunctive clinical decision support screening tool. Final clinical diagnosis must be confirmed via formal laboratory spirometry (PFT) or stethoscope examination by a licensed medical physician.
      </div>
    `;
  } else {
    // Parkinson Report
    const comp = state.parkComposite || {
      overall_status: 'Awaiting Completed Station',
      composite_risk_level: 'Screening Incomplete',
      risk_badge: 'Awaiting Completed Station',
      risk_color: 'slate',
      plain_language_summary: 'Partial Parkinson neuromotor tests recorded. Recommend completing sustained phonation (MPT) and spiral drawing.',
      plain_summary: 'Partial Parkinson neuromotor tests recorded. Recommend completing sustained phonation (MPT) and spiral drawing.',
      findings: []
    };
    const voc = state.parkResults.vocal;
    const spir = state.parkResults.spiral;

    const riskColorClass = comp.risk_color === 'red' ? 'text-red-700 bg-red-50 border-red-300' :
      (comp.risk_color === 'amber' ? 'text-amber-700 bg-amber-50 border-amber-300' : 'text-emerald-700 bg-emerald-50 border-emerald-300');

    html = `
      <div class="border-b-2 border-slate-900 pb-4 flex flex-col sm:flex-row justify-between items-start gap-2">
        <div>
          <h1 class="text-xl font-black tracking-tight text-slate-900">NEUROBREATH-AI HEALTH SCREENING SUMMARY</h1>
          <p class="text-xs font-semibold text-slate-600 uppercase tracking-wider">Multi-Modal Parkinson Neurological & Motor Screening Report</p>
          <p class="text-[11px] text-slate-500 mt-0.5">Preliminary screening output for discussion with a qualified healthcare professional</p>
        </div>
        <div class="text-left sm:text-right text-xs text-slate-600 font-mono">
          <p class="font-bold text-slate-900">REPORT ID: ${reportId}</p>
          <p>Generated: ${dateStr}</p>
          <p>${timeStr}</p>
        </div>
      </div>

      <!-- Editable Patient & Consultation Details -->
      <div class="grid grid-cols-2 sm:grid-cols-4 gap-3 bg-slate-50 p-3.5 rounded border border-slate-200 text-xs">
        <div>
          <label class="text-slate-500 block text-[10px] uppercase font-semibold">Patient Name</label>
          <input type="text" id="report-patient-name" value="" placeholder="Not provided" class="w-full bg-white border border-slate-300 rounded px-2 py-0.5 text-xs text-slate-900 font-semibold focus:outline-none focus:border-amber-500">
        </div>
        <div>
          <label class="text-slate-500 block text-[10px] uppercase font-semibold">Patient ID / MRN</label>
          <input type="text" id="report-patient-mrn" value="" placeholder="Not provided" class="w-full bg-white border border-slate-300 rounded px-2 py-0.5 text-xs text-slate-900 font-mono font-semibold focus:outline-none focus:border-amber-500">
        </div>
        <div>
          <label class="text-slate-500 block text-[10px] uppercase font-semibold">Age / Biological Sex</label>
          <input type="text" id="report-patient-age-sex" value="" placeholder="Not provided" class="w-full bg-white border border-slate-300 rounded px-2 py-0.5 text-xs text-slate-900 font-semibold focus:outline-none focus:border-amber-500">
        </div>
        <div>
          <label class="text-slate-500 block text-[10px] uppercase font-semibold">Referring Clinic / Unit</label>
          <input type="text" id="report-patient-clinic" value="" placeholder="Not provided" class="w-full bg-white border border-slate-300 rounded px-2 py-0.5 text-xs text-slate-900 font-semibold focus:outline-none focus:border-amber-500">
        </div>
      </div>

      <!-- Primary Diagnostic Impression -->
      <div class="p-4 rounded-lg border ${riskColorClass} space-y-2">
        <div class="flex items-center justify-between">
          <span class="text-xs font-bold uppercase tracking-wide">Overall Neurological Diagnosis:</span>
          <span class="px-2.5 py-0.5 rounded text-xs font-bold uppercase border">${comp.risk_badge || comp.overall_badge || comp.composite_risk_level}</span>
        </div>
        <h2 class="text-base font-bold text-slate-900">${comp.overall_status || comp.composite_risk_level}</h2>
        <div class="text-xs text-slate-800 space-y-1">
          <p class="font-medium leading-relaxed">${comp.plain_language_summary || comp.plain_summary}</p>
        </div>
        <div class="text-[11px] text-slate-600 pt-1 border-t border-slate-300">
          <strong>Physician Synopsis:</strong> Dual-stream predictive modeling evaluating vocal acoustic perturbation (MDVP jitter, shimmer, HNR, MPT stamina) paired with continuous digital Archimedes spiral drawing kinematics (jerk smoothness, micrographia decay, 4-7 Hz action tremor).
        </div>
      </div>

      <!-- Diagnostic Station Biomarkers Table -->
      <div class="space-y-2">
        <h3 class="text-xs font-bold text-slate-900 uppercase tracking-wider border-b border-slate-200 pb-1">Objective Neuromotor & Vocal Telemetry</h3>
        <table class="w-full text-xs text-left border-collapse border border-slate-200">
          <thead>
            <tr class="bg-slate-100 text-slate-700 font-semibold border-b border-slate-200">
              <th class="p-2 border-r border-slate-200">Diagnostic Station</th>
              <th class="p-2 border-r border-slate-200">Biomarker / Kinematic Parameter</th>
              <th class="p-2 border-r border-slate-200">Observed Telemetry</th>
              <th class="p-2 border-r border-slate-200">Normal Cutoff</th>
              <th class="p-2 text-right">Clinical Stratum</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-slate-200 text-slate-800">
            <tr>
              <td class="p-2 font-medium border-r border-slate-200">Station 1: Voice Phonation</td>
              <td class="p-2 border-r border-slate-200">Dysphonia Probability (XGBoost 22-Feat)</td>
              <td class="p-2 font-mono border-r border-slate-200">${voc ? ((voc.probability_parkinson * 100).toFixed(1) + '% PD Probability (' + (voc.diagnosis || 'Evaluated') + ')') : 'Not tested'}</td>
              <td class="p-2 border-r border-slate-200">&lt; 50.0% Healthy</td>
              <td class="p-2 text-right font-semibold ${voc && (voc.status === 1 || voc.risk_color === 'red') ? 'text-red-600' : 'text-emerald-600'}">${voc ? (voc.risk_badge || voc.risk_level) : '--'}</td>
            </tr>
            <tr>
              <td class="p-2 font-medium border-r border-slate-200">Station 1: MPT Stamina</td>
              <td class="p-2 border-r border-slate-200">Maximum Phonation Hold Duration</td>
              <td class="p-2 font-mono border-r border-slate-200">${voc && voc.mpt ? (voc.mpt.duration_seconds + ' seconds') : (voc ? 'Biomarker Preset (Fo: ' + (voc.features ? voc.features['MDVP:Fo(Hz)'] : '197') + ' Hz)' : 'Not tested')}</td>
              <td class="p-2 border-r border-slate-200">&ge; 10.0 seconds</td>
              <td class="p-2 text-right font-semibold ${voc && voc.mpt && voc.mpt.is_reduced ? 'text-amber-600' : 'text-emerald-600'}">${voc && voc.mpt ? voc.mpt.status : 'Normal'}</td>
            </tr>
            <tr>
              <td class="p-2 font-medium border-r border-slate-200">Station 2: Spiral Drawing</td>
              <td class="p-2 border-r border-slate-200">Kinematic Jerk Smoothness</td>
              <td class="p-2 font-mono border-r border-slate-200">${spir && spir.metrics ? (spir.metrics.drawing_jerk + ' | Duration: ' + spir.metrics.duration_seconds + 's') : 'Not tested'}</td>
              <td class="p-2 border-r border-slate-200">&lt; 25.0 Smooth</td>
              <td class="p-2 text-right font-semibold ${spir && spir.risk_color === 'red' ? 'text-red-600' : 'text-emerald-600'}">${spir && spir.metrics ? (spir.metrics.jerk_status || spir.risk_level) : '--'}</td>
            </tr>
            <tr>
              <td class="p-2 font-medium border-r border-slate-200">Station 2: Tremor Peak</td>
              <td class="p-2 border-r border-slate-200">4-7 Hz Kinematic Tremor Power & Decay</td>
              <td class="p-2 font-mono border-r border-slate-200">${spir && spir.metrics ? ('Peak: ' + spir.metrics.tremor_peak_power + ' | Decay: ' + spir.metrics.micrographia_decay_pct + '%') : 'Not tested'}</td>
              <td class="p-2 border-r border-slate-200">Peak &lt; 0.15 | Decay &lt; 15%</td>
              <td class="p-2 text-right font-semibold ${spir && spir.metrics && spir.metrics.micrographia_decay_pct > 20 ? 'text-amber-600' : 'text-emerald-600'}">${spir && spir.metrics ? spir.metrics.micrographia_status : '--'}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <!-- Experimental multi-modal weighting -->
      <div class="space-y-2 p-3.5 rounded bg-slate-50 border border-slate-200 text-xs">
        <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-300 pb-1.5">
          <div>
            <h3 class="font-bold text-slate-900 uppercase tracking-wide">Experimental multi-modal weighting</h3>
            <p class="text-[10px] text-slate-500">Prototype summary only; the weights have not been clinically validated.</p>
          </div>
          <span class="px-2.5 py-0.5 rounded text-xs font-bold ${riskColorClass} border self-start sm:self-auto">
            Experimental weighted summary: ${comp.composite_score !== undefined ? comp.composite_score + '%' : '--'}
          </span>
        </div>

        <table class="w-full text-xs text-left border-collapse border border-slate-200 mt-2">
          <thead>
            <tr class="bg-slate-100 text-slate-700 font-semibold border-b border-slate-200">
              <th class="p-2 border-r border-slate-200">Diagnostic Modality</th>
              <th class="p-2 border-r border-slate-200">Prototype weight & priority</th>
              <th class="p-2 border-r border-slate-200">Objective Observed Finding</th>
              <th class="p-2 border-r border-slate-200">Station Risk Score</th>
              <th class="p-2 text-right">Weighted Contribution</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-slate-200 text-slate-800">
            ${(comp.weight_breakdown && comp.weight_breakdown.length > 0) ? comp.weight_breakdown.map(wb => `
              <tr>
                <td class="p-2 font-medium border-r border-slate-200">${wb.test_name}</td>
                <td class="p-2 border-r border-slate-200">
                  <span class="font-bold ${wb.rank === 1 ? 'text-amber-700' : 'text-slate-700'}">${wb.assigned_weight_pct}%</span>
                  <span class="text-[10px] text-slate-500 block">${wb.priority}</span>
                </td>
                <td class="p-2 font-mono border-r border-slate-200">${wb.status}</td>
                <td class="p-2 font-mono border-r border-slate-200">${wb.individual_score}%</td>
                <td class="p-2 text-right font-mono font-bold ${wb.risk_color === 'red' ? 'text-red-600' : (wb.risk_color === 'amber' ? 'text-amber-600' : 'text-emerald-600')}">+${wb.weighted_contribution}%</td>
              </tr>
            `).join('') : `
              <tr>
                <td class="p-2 font-medium border-r border-slate-200">Sustained 'Ahhh' Phonation Hold Test</td>
                <td class="p-2 border-r border-slate-200 font-bold text-amber-700">Not available</td>
                <td class="p-2 font-mono border-r border-slate-200">${voc ? (voc.diagnosis || 'Evaluated') : 'Pending'}</td>
                <td class="p-2 font-mono border-r border-slate-200">${voc ? ((voc.probability_parkinson * 100).toFixed(1) + '%') : '--'}</td>
                <td class="p-2 text-right font-mono font-bold text-amber-700">${voc ? 'Primary Driver' : '--'}</td>
              </tr>
              <tr>
                <td class="p-2 font-medium border-r border-slate-200">Digital Archimedes Spiral Kinematics</td>
                <td class="p-2 border-r border-slate-200 font-semibold text-slate-700">Not available</td>
                <td class="p-2 font-mono border-r border-slate-200">${spir && spir.metrics ? ('Jerk: ' + spir.metrics.drawing_jerk) : 'Pending'}</td>
                <td class="p-2 font-mono border-r border-slate-200">${spir ? (spir.risk_level || 'Tested') : '--'}</td>
                <td class="p-2 text-right font-mono font-bold text-orange-700">${spir ? 'Secondary Driver' : '--'}</td>
              </tr>
              <tr>
                <td class="p-2 font-medium border-r border-slate-200">Secondary Biomarkers & Clinical Parameters</td>
                <td class="p-2 border-r border-slate-200 font-semibold text-slate-700">Not available</td>
                <td class="p-2 font-mono border-r border-slate-200">Biomarker Baseline Profile</td>
                <td class="p-2 font-mono border-r border-slate-200">Reference Norm</td>
                <td class="p-2 text-right font-mono font-bold text-yellow-700">Supplemental</td>
              </tr>
            `}
          </tbody>
        </table>

        <div class="bg-amber-50/70 p-2.5 rounded border border-amber-200 text-[11px] text-amber-900 leading-relaxed mt-2">
          <strong>Important:</strong> This composite uses experimental prototype weights and is not clinically validated. Review the individual screening outputs and discuss concerns with a qualified healthcare professional.
        </div>
      </div>

      <!-- Screening disclaimer -->
      <div class="space-y-2 bg-slate-50 p-3 rounded border border-slate-200 text-xs text-slate-800">
        <strong>Screening only:</strong> This report does not provide a diagnosis or treatment plan. Please discuss health concerns with a qualified healthcare professional.
      </div>

      <!-- Clinician Notes (Editable) -->
      <div class="space-y-1 bg-slate-50 p-3 rounded border border-slate-200 text-xs text-slate-800">
        <label class="font-bold text-slate-900 uppercase block">Neurologist / Clinician Assessment Notes & Orders:</label>
        <textarea id="report-physician-notes" rows="3" class="w-full bg-white border border-slate-300 rounded p-2 text-xs text-slate-800 placeholder-slate-400 focus:outline-none focus:border-amber-600" placeholder="Type doctor neurological observations, MDS-UPDRS Part III staging notes, or medication adjustment recommendations here..."></textarea>
      </div>

      <!-- Physician Attestation & Signature Line -->
      <div class="pt-4 border-t border-slate-300 grid grid-cols-2 gap-6 text-xs text-slate-600">
        <div>
          <p class="font-semibold text-slate-900">Reviewing Neurologist Attestation:</p>
          <p class="text-[11px] text-slate-500 mt-0.5">I certify that I have reviewed this automated multi-modal screening record.</p>
          <div class="mt-7 border-b border-slate-400 w-4/5"></div>
          <p class="text-[10px] text-slate-400 mt-1">Physician Signature & License Number / NPI</p>
        </div>
        <div class="text-right">
          <p class="font-semibold text-slate-900">Attestation Date & Time:</p>
          <p class="text-[11px] text-slate-500 mt-0.5">${dateStr} - ${timeStr}</p>
          <div class="mt-7 border-b border-slate-400 ml-auto w-3/5"></div>
          <p class="text-[10px] text-slate-400 mt-1">Authorized Medical Stamp / Signature</p>
        </div>
      </div>

      <div class="text-[10px] text-slate-500 border-t border-slate-200 pt-2 text-center">
        * Clinical Decision Support Notice: NeuroBreathe AI is an adjunctive screening tool. It does not replace a comprehensive neurological examination by a board-certified neurologist.
      </div>
    `;
  }

  container.innerHTML = html;
  modal.classList.remove('hidden');
}

function closeDoctorReport() {
  const modal = document.getElementById('report-modal');
  if (modal) modal.classList.add('hidden');
}

function printDoctorReport() {
  window.print();
}

// Function aliases for compatibility
const analyzeSpiralPoints = analyzeSpiralDrawing;
const simulateSpiralPreset = loadPresetSpiral;

// =====================================================================
// MODULE 7: TOAST NOTIFICATIONS (CLINICAL FEEDBACK)
// =====================================================================

function showToast(message, type = 'info', duration = 3500) {
  const container = document.getElementById('toast-container');
  if (!container) return;

  const toast = document.createElement('div');
  toast.className = 'toast-pill px-4 py-2.5 rounded-xl text-xs font-medium shadow-2xl flex items-center gap-2.5 border backdrop-blur-md transition-all';

  let iconName = 'info';
  if (type === 'success') {
    toast.className += ' bg-slate-900/95 border-teal-500/50 text-teal-200 shadow-teal-950/40';
    iconName = 'check-circle-2';
  } else if (type === 'error') {
    toast.className += ' bg-slate-900/95 border-rose-500/50 text-rose-200 shadow-rose-950/40';
    iconName = 'alert-triangle';
  } else if (type === 'warning') {
    toast.className += ' bg-slate-900/95 border-amber-500/50 text-amber-200 shadow-amber-950/40';
    iconName = 'alert-circle';
  } else {
    toast.className += ' bg-slate-900/95 border-sky-500/50 text-sky-200 shadow-sky-950/40';
    iconName = 'info';
  }

  toast.innerHTML = `
    <i data-lucide="${iconName}" class="h-4 w-4 shrink-0"></i>
    <span class="flex-1 leading-snug">${message}</span>
    <button onclick="this.parentElement.remove()" class="text-slate-400 hover:text-slate-200 p-0.5 cursor-pointer">
      <i data-lucide="x" class="h-3 w-3"></i>
    </button>
  `;

  container.appendChild(toast);
  if (window.lucide) lucide.createIcons();

  setTimeout(() => {
    toast.classList.add('toast-exit');
    setTimeout(() => {
      if (toast.parentElement) toast.remove();
    }, 220);
  }, duration);
}

// =====================================================================
// MODULE 8: CLINICAL AUTHENTICATION & SESSION MANAGEMENT
// =====================================================================

async function checkAuthOnLoad() {
  const token = state.token;
  if (!token) {
    state.user = null;
    renderAuthHeaderUI();
    return;
  }

  try {
    const res = await fetch('/api/auth/me', {
      headers: { 'Authorization': `Bearer ${token}` }
    });
    if (res.ok) {
      const data = await res.json();
      state.user = data.user;
      renderAuthHeaderUI();
    } else {
      state.token = null;
      state.user = null;
      localStorage.removeItem('nb_auth_token');
      renderAuthHeaderUI();
    }
  } catch (err) {
    console.warn("Auth check failed:", err);
    renderAuthHeaderUI();
  }
}

function renderAuthHeaderUI() {
  const loginBtn = document.getElementById('auth-login-btn');
  const userPill = document.getElementById('auth-user-pill');
  const userAvatar = document.getElementById('user-avatar-initials');
  const userDisplay = document.getElementById('user-display-name');
  const dropName = document.getElementById('dropdown-user-name');
  const dropEmail = document.getElementById('dropdown-user-email');
  const dropRole = document.getElementById('dropdown-user-role');
  const dropClinic = document.getElementById('dropdown-user-clinic');

  if (state.user) {
    if (loginBtn) loginBtn.classList.add('hidden');
    if (userPill) userPill.classList.remove('hidden');

    const name = state.user.full_name || 'Clinician';
    const parts = name.replace(/^(Dr\.|Mr\.|Mrs\.|Ms\.)\s*/i, '').trim().split(' ');
    const initials = parts.length > 1 ? (parts[0][0] + parts[parts.length - 1][0]).toUpperCase() : name.slice(0, 2).toUpperCase();

    if (userAvatar) userAvatar.textContent = initials;
    if (userDisplay) userDisplay.textContent = name;
    if (dropName) dropName.textContent = name;
    if (dropEmail) dropEmail.textContent = state.user.email || 'patient@neurobreathe.ai';
    if (dropRole) dropRole.textContent = state.user.role || 'Clinician';
    if (dropClinic) dropClinic.textContent = state.user.clinic || 'NeuroBreathe Clinic';
  } else {
    if (loginBtn) loginBtn.classList.remove('hidden');
    if (userPill) userPill.classList.add('hidden');
    closeUserDropdown();
  }

  if (window.lucide) lucide.createIcons();
}

function openAuthModal(mode = 'login') {
  setAuthMode(mode);
  const modal = document.getElementById('auth-modal');
  if (modal) modal.classList.remove('hidden');
  hideAuthAlert();
  if (window.lucide) lucide.createIcons();
}

function closeAuthModal() {
  const modal = document.getElementById('auth-modal');
  if (modal) modal.classList.add('hidden');
  hideAuthAlert();
}

function setAuthMode(mode) {
  const tabLogin = document.getElementById('auth-tab-login');
  const tabRegister = document.getElementById('auth-tab-register');
  const formLogin = document.getElementById('auth-login-form');
  const formRegister = document.getElementById('auth-register-form');
  const title = document.getElementById('auth-modal-title');

  hideAuthAlert();

  if (mode === 'register') {
    if (tabLogin) {
      tabLogin.className = 'flex-1 py-3 text-xs font-semibold text-slate-400 hover:text-slate-200 border-b-2 border-transparent text-center transition-colors cursor-pointer';
    }
    if (tabRegister) {
      tabRegister.className = 'flex-1 py-3 text-xs font-semibold text-teal-400 border-b-2 border-teal-500 text-center transition-colors cursor-pointer';
    }
    if (formLogin) formLogin.classList.add('hidden');
    if (formRegister) formRegister.classList.remove('hidden');
    if (title) title.textContent = 'Register Clinician & Patient Account';
  } else {
    if (tabLogin) {
      tabLogin.className = 'flex-1 py-3 text-xs font-semibold text-teal-400 border-b-2 border-teal-500 text-center transition-colors cursor-pointer';
    }
    if (tabRegister) {
      tabRegister.className = 'flex-1 py-3 text-xs font-semibold text-slate-400 hover:text-slate-200 border-b-2 border-transparent text-center transition-colors cursor-pointer';
    }
    if (formLogin) formLogin.classList.remove('hidden');
    if (formRegister) formRegister.classList.add('hidden');
    if (title) title.textContent = 'Clinician & Patient Workspace Sign In';
  }

  if (window.lucide) lucide.createIcons();
}

function showAuthAlert(message, type = 'error') {
  const alertEl = document.getElementById('auth-alert');
  if (!alertEl) return;

  alertEl.classList.remove('hidden');
  if (type === 'error') {
    alertEl.className = 'mx-5 mt-4 p-3 rounded-xl text-xs flex items-center gap-2 bg-rose-950/70 border border-rose-800 text-rose-300';
    alertEl.innerHTML = `<i data-lucide="alert-circle" class="h-4 w-4 shrink-0"></i><span>${message}</span>`;
  } else if (type === 'success') {
    alertEl.className = 'mx-5 mt-4 p-3 rounded-xl text-xs flex items-center gap-2 bg-teal-950/70 border border-teal-800 text-teal-300';
    alertEl.innerHTML = `<i data-lucide="check-circle" class="h-4 w-4 shrink-0"></i><span>${message}</span>`;
  } else {
    alertEl.className = 'mx-5 mt-4 p-3 rounded-xl text-xs flex items-center gap-2 bg-sky-950/70 border border-sky-800 text-sky-300';
    alertEl.innerHTML = `<i data-lucide="info" class="h-4 w-4 shrink-0"></i><span>${message}</span>`;
  }
  if (window.lucide) lucide.createIcons();
}

function hideAuthAlert() {
  const alertEl = document.getElementById('auth-alert');
  if (alertEl) {
    alertEl.classList.add('hidden');
    alertEl.innerHTML = '';
  }
}

async function loginDemoAccount() {
  await executeLogin('demo@neurobreathe.ai', 'demo1234', 'Dr. Alex Taylor (Clinical Demo)');
}

async function handleLoginSubmit(event) {
  event.preventDefault();
  const emailInput = document.getElementById('login-email');
  const pwdInput = document.getElementById('login-password');
  const email = emailInput ? emailInput.value.trim() : '';
  const password = pwdInput ? pwdInput.value : '';

  if (!email || !password) {
    showAuthAlert('Please enter your email and password.');
    return;
  }

  await executeLogin(email, password);
}

async function executeLogin(email, password, demoLabel = null) {
  const btn = document.getElementById('login-submit-btn');
  const originalHtml = btn ? btn.innerHTML : '';
  if (btn) {
    btn.disabled = true;
    btn.innerHTML = `<i data-lucide="loader-2" class="h-3.5 w-3.5 animate-spin"></i><span>Authenticating...</span>`;
    if (window.lucide) lucide.createIcons();
  }

  try {
    const res = await fetch('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password })
    });
    const json = await res.json();
    if (!res.ok || json.status !== 'success') {
      throw new Error(json.detail || json.message || 'Invalid email or password.');
    }

    state.token = json.token;
    state.user = json.user;
    localStorage.setItem('nb_auth_token', json.token);

    renderAuthHeaderUI();
    closeAuthModal();

    showToast(`Welcome back, ${demoLabel || json.user.full_name}!`, 'success');

    // Sync any guest records if present
    await syncGuestHistoryToAccount();

    // If currently on history tab, refresh history
    const historyTab = document.getElementById('tab-history');
    if (historyTab && !historyTab.classList.contains('hidden')) {
      await fetchAndRenderHistory();
    }
  } catch (err) {
    showAuthAlert(err.message, 'error');
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = originalHtml;
      if (window.lucide) lucide.createIcons();
    }
  }
}

async function handleRegisterSubmit(event) {
  event.preventDefault();
  const nameInput = document.getElementById('reg-name');
  const emailInput = document.getElementById('reg-email');
  const roleInput = document.getElementById('reg-role');
  const clinicInput = document.getElementById('reg-clinic');
  const pwdInput = document.getElementById('reg-password');

  const fullName = nameInput ? nameInput.value.trim() : '';
  const email = emailInput ? emailInput.value.trim() : '';
  const role = roleInput ? roleInput.value : 'Clinician';
  const clinic = clinicInput ? clinicInput.value.trim() : 'NeuroBreathe Clinic';
  const password = pwdInput ? pwdInput.value : '';

  if (!fullName || !email || !password) {
    showAuthAlert('Please fill in all required fields.');
    return;
  }
  if (password.length < 5) {
    showAuthAlert('Password must be at least 5 characters long.');
    return;
  }

  const btn = document.getElementById('reg-submit-btn');
  const originalHtml = btn ? btn.innerHTML : '';
  if (btn) {
    btn.disabled = true;
    btn.innerHTML = `<i data-lucide="loader-2" class="h-3.5 w-3.5 animate-spin"></i><span>Creating Account...</span>`;
    if (window.lucide) lucide.createIcons();
  }

  try {
    const res = await fetch('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        email,
        password,
        full_name: fullName,
        role,
        clinic,
        age: 55,
        gender: 'Unspecified'
      })
    });
    const json = await res.json();
    if (!res.ok || json.status !== 'success') {
      throw new Error(json.detail || json.message || 'Registration failed.');
    }

    state.token = json.token;
    state.user = json.user;
    localStorage.setItem('nb_auth_token', json.token);

    renderAuthHeaderUI();
    closeAuthModal();

    showToast(`Account registered successfully! Welcome, ${json.user.full_name}.`, 'success');

    // Sync any guest records
    await syncGuestHistoryToAccount();

    const historyTab = document.getElementById('tab-history');
    if (historyTab && !historyTab.classList.contains('hidden')) {
      await fetchAndRenderHistory();
    }
  } catch (err) {
    showAuthAlert(err.message, 'error');
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = originalHtml;
      if (window.lucide) lucide.createIcons();
    }
  }
}

function toggleUserDropdown() {
  const dropdown = document.getElementById('auth-user-dropdown');
  if (dropdown) {
    dropdown.classList.toggle('hidden');
    if (window.lucide) lucide.createIcons();
  }
}

function closeUserDropdown() {
  const dropdown = document.getElementById('auth-user-dropdown');
  if (dropdown) dropdown.classList.add('hidden');
}

async function logoutUser() {
  if (state.token) {
    try {
      await fetch('/api/auth/logout', {
        method: 'POST',
        headers: { 'Authorization': `Bearer ${state.token}` }
      });
    } catch (e) {}
  }

  state.token = null;
  state.user = null;
  localStorage.removeItem('nb_auth_token');

  renderAuthHeaderUI();
  closeUserDropdown();
  showToast('Logged out of clinical workspace.', 'info');

  const historyTab = document.getElementById('tab-history');
  if (historyTab && !historyTab.classList.contains('hidden')) {
    await fetchAndRenderHistory();
  }
}

// =====================================================================
// MODULE 9: PATIENT DIAGNOSTIC TEST HISTORY
// =====================================================================

async function saveTestToHistory(testData) {
  if (!testData) return;

  const disease = (testData.disease || testData.disease_category || 'parkinson').toLowerCase();
  const testType = testData.test_type || 'clinical';
  const testTitle = testData.test_title || testData.title || testType;
  const diagnosis = testData.diagnosis || testData.primary_verdict || testData.verdict || 'Evaluation Complete';
  const riskLevel = testData.risk_level || (testData.risk_color === 'red' ? 'High Risk' : (testData.risk_color === 'amber' ? 'Moderate Risk' : 'Normal / Low Risk'));
  const riskColor = testData.risk_color || (riskLevel.toLowerCase().includes('high') ? 'red' : (riskLevel.toLowerCase().includes('mod') ? 'amber' : 'emerald'));

  let score = 0.0;
  if (typeof testData.score === 'number') score = testData.score;
  else if (typeof testData.risk_score === 'number') score = testData.risk_score;
  else if (typeof testData.confidence_score === 'number') score = Math.round(testData.confidence_score * 100);

  const summary = testData.summary || testData.plain_language_summary || testData.plain_summary || '';
  const metrics = testData.metrics || testData.test_data || {};

  const payload = {
    disease,
    test_type: testType,
    test_title: testTitle,
    diagnosis,
    risk_level: riskLevel,
    risk_color: riskColor,
    score,
    summary,
    metrics
  };

  if (state.token) {
    try {
      const res = await fetch('/api/history', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${state.token}`
        },
        body: JSON.stringify(payload)
      });
      if (res.ok) {
        showToast(`Saved to Patient History: ${testTitle}`, 'success');
        const historyTab = document.getElementById('tab-history');
        if (historyTab && !historyTab.classList.contains('hidden')) {
          await fetchAndRenderHistory();
        }
        return;
      }
    } catch (err) {
      console.warn("Failed to persist history to API, saving to local storage:", err);
    }
  }

  // Guest / Offline fallback storage
  try {
    const raw = localStorage.getItem('nb_guest_history') || '[]';
    const guestList = JSON.parse(raw);
    const localRecord = {
      ...payload,
      id: Date.now(),
      created_at: new Date().toISOString()
    };
    guestList.unshift(localRecord);
    if (guestList.length > 50) guestList.pop();
    localStorage.setItem('nb_guest_history', JSON.stringify(guestList));

    showToast(`Test logged to local history: ${testTitle}`, 'info');
    const historyTab = document.getElementById('tab-history');
    if (historyTab && !historyTab.classList.contains('hidden')) {
      await fetchAndRenderHistory();
    }
  } catch (err) {
    console.error("Local storage error:", err);
  }
}

async function syncGuestHistoryToAccount() {
  if (!state.token) return;
  const raw = localStorage.getItem('nb_guest_history');
  if (!raw) return;

  try {
    const guestList = JSON.parse(raw);
    if (!Array.isArray(guestList) || guestList.length === 0) return;

    for (const item of guestList.reverse()) {
      await fetch('/api/history', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${state.token}`
        },
        body: JSON.stringify({
          disease: item.disease,
          test_type: item.test_type,
          test_title: item.test_title,
          diagnosis: item.diagnosis,
          risk_level: item.risk_level,
          risk_color: item.risk_color,
          score: item.score,
          summary: item.summary,
          metrics: item.metrics
        })
      });
    }

    localStorage.removeItem('nb_guest_history');
    showToast(`Synced ${guestList.length} local screenings to your account.`, 'success');
  } catch (err) {
    console.warn("Syncing guest history error:", err);
  }
}

async function fetchAndRenderHistory() {
  const container = document.getElementById('history-items-container');
  if (!container) return;

  if (state.token) {
    try {
      const res = await fetch('/api/history', {
        headers: { 'Authorization': `Bearer ${state.token}` }
      });
      if (res.ok) {
        const json = await res.json();
        state.history = json.history || [];
      } else {
        state.history = [];
      }
    } catch (err) {
      console.warn("Error fetching history from server:", err);
      state.history = JSON.parse(localStorage.getItem('nb_guest_history') || '[]');
    }
  } else {
    try {
      state.history = JSON.parse(localStorage.getItem('nb_guest_history') || '[]');
    } catch (e) {
      state.history = [];
    }
  }

  renderHistoryUI();
}

function renderHistoryUI() {
  const container = document.getElementById('history-items-container');
  if (!container) return;

  const total = state.history.length;
  const parkCount = state.history.filter(h => (h.disease || '').toLowerCase() === 'parkinson').length;
  const respCount = state.history.filter(h => (h.disease || '').toLowerCase() === 'respiratory').length;
  const highRiskCount = state.history.filter(h => {
    const col = (h.risk_color || '').toLowerCase();
    const lvl = (h.risk_level || '').toLowerCase();
    return col === 'red' || lvl.includes('high') || lvl.includes('elevated') || lvl.includes('actionable');
  }).length;

  const statTotal = document.getElementById('hist-stat-total');
  const statPark = document.getElementById('hist-stat-parkinson');
  const statResp = document.getElementById('hist-stat-respiratory');
  const statHigh = document.getElementById('hist-stat-highrisk');

  if (statTotal) statTotal.textContent = total;
  if (statPark) statPark.textContent = parkCount;
  if (statResp) statResp.textContent = respCount;
  if (statHigh) statHigh.textContent = highRiskCount;

  const cntAll = document.getElementById('hist-filter-count-all');
  const cntPark = document.getElementById('hist-filter-count-parkinson');
  const cntResp = document.getElementById('hist-filter-count-respiratory');
  if (cntAll) cntAll.textContent = total;
  if (cntPark) cntPark.textContent = parkCount;
  if (cntResp) cntResp.textContent = respCount;

  let filtered = [...state.history];
  if (state.historyFilter && state.historyFilter !== 'all') {
    filtered = filtered.filter(h => (h.disease || '').toLowerCase() === state.historyFilter);
  }

  if (state.historySearchQuery) {
    const q = state.historySearchQuery.toLowerCase();
    filtered = filtered.filter(h => {
      const title = (h.test_title || '').toLowerCase();
      const diag = (h.diagnosis || '').toLowerCase();
      const sum = (h.summary || '').toLowerCase();
      const risk = (h.risk_level || '').toLowerCase();
      return title.includes(q) || diag.includes(q) || sum.includes(q) || risk.includes(q);
    });
  }

  let html = '';

  if (!state.user) {
    html += `
      <div class="mb-4 p-4 rounded-xl bg-gradient-to-r from-sky-950/60 via-slate-900/80 to-teal-950/60 border border-sky-800/60 shadow-lg flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div class="flex items-center gap-3">
          <div class="w-9 h-9 rounded-xl bg-sky-900/60 border border-sky-700/60 flex items-center justify-center text-sky-300 shrink-0">
            <i data-lucide="shield-alert" class="h-4.5 w-4.5"></i>
          </div>
          <div>
            <h4 class="text-xs font-bold text-slate-100 flex items-center gap-1.5">
              <span>Local Guest Diagnostic Mode</span>
              <span class="px-2 py-0.5 rounded-full bg-sky-950 border border-sky-700/60 text-[10px] text-sky-400 font-mono">Unauthenticated</span>
            </h4>
            <p class="text-[11px] text-slate-300 mt-0.5 leading-relaxed">
              Screenings are temporarily saved in your browser. Sign in or register to encrypt records to permanent clinical storage and issue printable Doctor Decision Reports.
            </p>
          </div>
        </div>
        <div class="flex items-center gap-2 shrink-0">
          <button onclick="loginDemoAccount()" class="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-750 text-slate-200 border border-slate-700 text-xs font-semibold transition-colors cursor-pointer">
            Demo Account
          </button>
          <button onclick="openAuthModal('login')" class="px-3 py-1.5 rounded-lg bg-teal-600 hover:bg-teal-500 text-white text-xs font-semibold shadow-sm transition-colors cursor-pointer">
            Sign In / Register
          </button>
        </div>
      </div>
    `;
  }

  if (filtered.length === 0) {
    html += `
      <div class="clinical-card border border-slate-800/80 bg-slate-900/60 rounded-2xl p-10 text-center space-y-4 shadow-sm">
        <div class="w-14 h-14 rounded-2xl bg-slate-800/70 border border-slate-700/70 flex items-center justify-center text-slate-400 mx-auto">
          <i data-lucide="folder-search" class="h-7 w-7 text-sky-400"></i>
        </div>
        <div class="max-w-md mx-auto">
          <h3 class="text-base font-bold text-slate-200">No Clinical Screening Records Found</h3>
          <p class="text-xs text-slate-400 mt-1.5 leading-relaxed">
            ${state.historySearchQuery ? `No archived tests match "${state.historySearchQuery}". Try clearing search filters.` : 'Run a sustained phonation hold, digital Archimedes spiral drawing, or electronic stethoscope lung sound test to automatically generate audit history.'}
          </p>
        </div>
        <div class="pt-2 flex flex-wrap items-center justify-center gap-2.5">
          <button onclick="switchTab('parkinson')" class="px-4 py-2 rounded-xl bg-amber-950/60 hover:bg-amber-900/70 text-amber-300 border border-amber-800/80 text-xs font-semibold transition-colors flex items-center gap-2 cursor-pointer shadow-sm">
            <i data-lucide="brain" class="h-4 w-4"></i>
            <span>Test Parkinson Voice & Spiral</span>
          </button>
          <button onclick="switchTab('respiratory')" class="px-4 py-2 rounded-xl bg-teal-950/60 hover:bg-teal-900/70 text-teal-300 border border-teal-800/80 text-xs font-semibold transition-colors flex items-center gap-2 cursor-pointer shadow-sm">
            <i data-lucide="wind" class="h-4 w-4"></i>
            <span>Test Respiratory Lung Sound</span>
          </button>
          ${!state.user ? `
            <button onclick="loginDemoAccount()" class="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-750 text-slate-200 border border-slate-700 text-xs font-semibold transition-colors flex items-center gap-2 cursor-pointer">
              <i data-lucide="database" class="h-4 w-4 text-teal-400"></i>
              <span>Load Clinical Demo Records</span>
            </button>
          ` : ''}
        </div>
      </div>
    `;
  } else {
    filtered.forEach(record => {
      const isPD = (record.disease || '').toLowerCase() === 'parkinson';
      const isRed = record.risk_color === 'red' || (record.risk_level && (record.risk_level.toLowerCase().includes('high') || record.risk_level.toLowerCase().includes('elevated')));
      const isAmber = record.risk_color === 'amber' || (record.risk_level && record.risk_level.toLowerCase().includes('mod'));

      let riskBadgeClass = 'bg-emerald-950/80 text-emerald-300 border-emerald-800';
      let scoreBarClass = 'bg-emerald-500';
      if (isRed) {
        riskBadgeClass = 'bg-rose-950/80 text-rose-300 border-rose-800';
        scoreBarClass = 'bg-rose-500';
      } else if (isAmber) {
        riskBadgeClass = 'bg-amber-950/80 text-amber-300 border-amber-800';
        scoreBarClass = 'bg-amber-500';
      }

      let dateFormatted = record.created_at || 'Just now';
      try {
        const d = new Date(record.created_at);
        if (!isNaN(d.getTime())) {
          dateFormatted = d.toLocaleDateString('en-US', {
            month: 'short',
            day: 'numeric',
            year: 'numeric'
          }) + ' at ' + d.toLocaleTimeString('en-US', {
            hour: '2-digit',
            minute: '2-digit'
          });
        }
      } catch (e) {}

      const m = record.metrics || {};
      let telemetryHtml = '';

      if (isPD) {
        if (m.vocal_score !== undefined) {
          telemetryHtml += `<span class="history-metric-chip">Vocal: ${m.vocal_score}%</span>`;
        }
        if (m.spiral_score !== undefined) {
          telemetryHtml += `<span class="history-metric-chip">Spiral: ${m.spiral_score}%</span>`;
        }
        if (m.mpt_duration !== undefined || m.mpt_seconds !== undefined) {
          telemetryHtml += `<span class="history-metric-chip">MPT: ${m.mpt_duration || m.mpt_seconds}s</span>`;
        }
        if (m.drawing_jerk !== undefined) {
          telemetryHtml += `<span class="history-metric-chip">Jerk: ${m.drawing_jerk}</span>`;
        }
        if (m.highest_weight_test) {
          telemetryHtml += `<span class="history-metric-chip text-amber-300 font-semibold">Driver: ${m.highest_weight_test} (${m.top_weight_pct || 65}%)</span>`;
        }
      } else {
        if (m.lung_audio_score !== undefined) {
          telemetryHtml += `<span class="history-metric-chip">Audio: ${m.lung_audio_score}%</span>`;
        }
        if (m.fev1_fvc_percent !== undefined) {
          telemetryHtml += `<span class="history-metric-chip">FEV1/FVC: ${m.fev1_fvc_percent}%</span>`;
        }
        if (m.spirometry_score !== undefined) {
          telemetryHtml += `<span class="history-metric-chip">Spiro: ${m.spirometry_score}%</span>`;
        }
        if (m.prediction) {
          telemetryHtml += `<span class="history-metric-chip">Class: ${m.prediction}</span>`;
        }
        if (m.highest_weight_test) {
          telemetryHtml += `<span class="history-metric-chip text-teal-300 font-semibold">Driver: ${m.highest_weight_test} (${m.top_weight_pct || 55}%)</span>`;
        }
      }

      const scoreVal = Math.round(record.score || 0);

      html += `
        <div class="history-card clinical-card border border-slate-800/90 bg-slate-900/80 rounded-2xl p-5 space-y-3.5 shadow-md">
          <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 border-b border-slate-800/80 pb-3">
            <div class="flex items-center gap-3">
              <div class="w-9 h-9 rounded-xl ${isPD ? 'bg-amber-950/80 border border-amber-800/80 text-amber-400' : 'bg-teal-950/80 border border-teal-800/80 text-teal-400'} flex items-center justify-center shrink-0">
                <i data-lucide="${isPD ? 'brain' : 'wind'}" class="h-5 w-5"></i>
              </div>
              <div>
                <div class="flex items-center gap-2 flex-wrap">
                  <h3 class="font-bold text-slate-100 text-sm sm:text-base">${record.test_title || 'Clinical Diagnostic Assessment'}</h3>
                  <span class="px-2 py-0.5 rounded text-[10px] uppercase font-mono font-bold border ${riskBadgeClass}">
                    ${record.risk_level || 'Evaluated'}
                  </span>
                </div>
                <div class="text-[11px] text-slate-400 flex items-center gap-2 mt-0.5">
                  <span class="capitalize font-semibold ${isPD ? 'text-amber-400' : 'text-teal-400'}">${record.disease} Diagnostic Panel</span>
                  <span>•</span>
                  <span><i data-lucide="clock" class="h-3 w-3 inline mr-1 text-slate-500"></i>${dateFormatted}</span>
                </div>
              </div>
            </div>

            <div class="flex items-center gap-3 sm:self-center">
              <div class="text-right">
                <div class="text-[10px] text-slate-400 uppercase font-medium">Risk Index</div>
                <div class="text-lg font-bold font-mono ${isRed ? 'text-rose-400' : (isAmber ? 'text-amber-400' : 'text-emerald-400')}">
                  ${scoreVal}%
                </div>
              </div>
              <div class="w-16 h-2 bg-slate-950 rounded-full overflow-hidden border border-slate-800 hidden sm:block">
                <div class="h-full ${scoreBarClass}" style="width: ${Math.min(100, scoreVal)}%"></div>
              </div>
            </div>
          </div>

          <div class="p-3 rounded-xl bg-slate-950/60 border border-slate-800/80 flex items-start gap-2.5">
            <div class="mt-0.5">
              <i data-lucide="${isRed ? 'alert-triangle' : (isAmber ? 'alert-circle' : 'check-circle-2')}" class="h-4 w-4 ${isRed ? 'text-rose-400' : (isAmber ? 'text-amber-400' : 'text-emerald-400')}"></i>
            </div>
            <div class="flex-1 text-xs">
              <span class="font-bold text-slate-200">Clinical Verdict:</span>
              <span class="font-semibold ml-1 ${isRed ? 'text-rose-300' : (isAmber ? 'text-amber-300' : 'text-emerald-300')}">${record.diagnosis}</span>
              ${record.summary ? `<p class="text-slate-400 mt-1 leading-relaxed">${record.summary}</p>` : ''}
            </div>
          </div>

          ${telemetryHtml ? `
            <div class="flex items-center gap-2 flex-wrap pt-0.5">
              <span class="text-[10px] text-slate-400 uppercase font-semibold mr-1">Telemetry:</span>
              ${telemetryHtml}
            </div>
          ` : ''}

          <div class="flex items-center justify-between pt-2 border-t border-slate-800/80 text-xs">
            <span class="text-[11px] text-slate-400 font-mono">
              REC-#${record.id}
            </span>
            <div class="flex items-center gap-2">
              <button onclick="reopenHistoryReport(${record.id})" class="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-750 text-sky-300 hover:text-sky-200 border border-slate-700 font-medium transition-colors flex items-center gap-1.5 cursor-pointer shadow-sm">
                <i data-lucide="file-text" class="h-3.5 w-3.5 text-sky-400"></i>
                <span>Doctor Report</span>
              </button>
              <button onclick="deleteHistoryItem(${record.id})" class="p-1.5 rounded-lg text-slate-400 hover:text-rose-400 hover:bg-rose-950/40 border border-transparent hover:border-rose-900/50 transition-colors cursor-pointer" title="Delete record">
                <i data-lucide="trash-2" class="h-3.5 w-3.5"></i>
              </button>
            </div>
          </div>
        </div>
      `;
    });
  }

  container.innerHTML = html;
  if (window.lucide) lucide.createIcons();
}

function setHistoryFilter(filter) {
  state.historyFilter = filter;

  const btnAll = document.getElementById('hist-filter-all');
  const btnPark = document.getElementById('hist-filter-parkinson');
  const btnResp = document.getElementById('hist-filter-respiratory');

  const activeClass = 'px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-teal-600 text-white transition-colors cursor-pointer';
  const inactiveClass = 'px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-slate-800 text-slate-300 hover:text-white transition-colors cursor-pointer';

  if (btnAll) btnAll.className = filter === 'all' ? activeClass : inactiveClass;
  if (btnPark) btnPark.className = filter === 'parkinson' ? activeClass : inactiveClass;
  if (btnResp) btnResp.className = filter === 'respiratory' ? activeClass : inactiveClass;

  renderHistoryUI();
}

function handleHistorySearch(val) {
  state.historySearchQuery = (val || '').trim().toLowerCase();
  renderHistoryUI();
}

async function deleteHistoryItem(recordId) {
  if (!confirm('Are you sure you want to delete this screening record?')) return;

  if (state.token) {
    try {
      const res = await fetch(`/api/history/${recordId}`, {
        method: 'DELETE',
        headers: { 'Authorization': `Bearer ${state.token}` }
      });
      if (res.ok) {
        state.history = state.history.filter(h => h.id !== recordId);
        renderHistoryUI();
        showToast('Screening record removed.', 'info');
        return;
      }
    } catch (err) {
      console.warn("Delete error on server:", err);
    }
  }

  try {
    const raw = localStorage.getItem('nb_guest_history') || '[]';
    let list = JSON.parse(raw);
    list = list.filter(h => h.id !== recordId);
    localStorage.setItem('nb_guest_history', JSON.stringify(list));
  } catch (e) {}

  state.history = state.history.filter(h => h.id !== recordId);
  renderHistoryUI();
  showToast('Screening record removed.', 'info');
}

async function confirmClearHistory() {
  if (state.history.length === 0) {
    showToast('Diagnostic history is already empty.', 'info');
    return;
  }
  if (!confirm('Are you sure you want to permanently clear your diagnostic screening history?')) return;
  await clearAllHistory();
}

async function clearAllHistory() {
  if (state.token) {
    try {
      await fetch('/api/history', {
        method: 'DELETE',
        headers: { 'Authorization': `Bearer ${state.token}` }
      });
    } catch (err) {
      console.warn("Clear history server error:", err);
    }
  }

  localStorage.removeItem('nb_guest_history');
  state.history = [];
  renderHistoryUI();
  showToast('Diagnostic screening history cleared.', 'info');
}

function exportHistoryJSON() {
  if (state.history.length === 0) {
    showToast('No history records to export.', 'warning');
    return;
  }

  const exportData = {
    exported_at: new Date().toISOString(),
    clinician: state.user ? state.user.full_name : 'Guest Consultation',
    clinic: state.user ? state.user.clinic : 'NeuroBreathe Clinic',
    total_screenings: state.history.length,
    records: state.history
  };

  const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `neurobreathe_diagnostic_audit_${new Date().toISOString().slice(0, 10)}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);

  showToast('Diagnostic audit history exported.', 'success');
}

function reopenHistoryReport(recordId) {
  const record = state.history.find(h => h.id === recordId);
  if (!record) {
    showToast('Record not found.', 'error');
    return;
  }

  const isPD = (record.disease || '').toLowerCase() === 'parkinson';
  const m = record.metrics || {};

  if (isPD) {
    state.parkComposite = {
      overall_status: record.diagnosis,
      composite_risk_level: record.risk_level,
      composite_score: record.score,
      risk_color: record.risk_color,
      plain_language_summary: record.summary,
      highest_weight_test: m.highest_weight_test || "Sustained 'Ahhh' Phonation Hold Test",
      top_weight_pct: m.top_weight_pct || 65.0,
      weight_breakdown: [
        { test_name: "Sustained 'Ahhh' Phonation Hold Test", assigned_weight_pct: 65, clinical_significance: "Laryngeal hypokinetic dysarthria" },
        { test_name: "Digital Archimedes Spiral Kinematics", assigned_weight_pct: 35, clinical_significance: "Kinematic action tremor" }
      ]
    };
    openDoctorReport('parkinson');
  } else {
    state.respComposite = {
      overall_status: record.diagnosis,
      composite_risk_level: record.risk_level,
      composite_score: record.score,
      risk_color: record.risk_color,
      plain_language_summary: record.summary,
      highest_weight_test: m.highest_weight_test || "Lung Audio & Stethoscope Breath Sound",
      top_weight_pct: m.top_weight_pct || 55.0,
      weight_breakdown: [
        { test_name: "Lung Audio & Stethoscope Breath Sound", assigned_weight_pct: 55, clinical_significance: "Acoustic wheeze and crackles" },
        { test_name: "Virtual Dynamic Acoustic Spirometry", assigned_weight_pct: 30, clinical_significance: "Airflow limitation" },
        { test_name: "Contactless rPPG Cardiopulmonary Vitals", assigned_weight_pct: 15, clinical_significance: "Respiratory sinus arrhythmia" }
      ]
    };
    openDoctorReport('respiratory');
  }
}
