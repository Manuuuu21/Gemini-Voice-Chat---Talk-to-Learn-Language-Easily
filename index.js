import { GoogleGenAI, Modality, Type } from '@google/genai';
import { SessionStatus } from './types.js';
import { decode, decodeAudioData, createBlob, concatenateAudioBuffers } from './lib/audioUtils.js';

// Constants
const INPUT_SAMPLE_RATE = 16000;
const OUTPUT_SAMPLE_RATE = 24000;
const SCRIPT_PROCESSOR_BUFFER_SIZE = 4096;
const LIVE_MODEL = 'gemini-3.1-flash-live-preview';
const TEXT_PROCESS_MODEL = 'gemini-3.1-flash-lite-preview';

// State
let sessionStatus = SessionStatus.IDLE;
let transcript = [];
let isKeySelected = false;

// DOM Elements
const statusChip = document.getElementById('status-chip');
const statusChipDot = document.getElementById('status-chip-dot');
const statusChipText = document.getElementById('status-chip-text');
const transcriptContainer = document.getElementById('transcript-container');
const transcriptPlaceholder = document.getElementById('transcript-placeholder');
const errorMessageEl = document.getElementById('error-message');
const controlsContainer = document.getElementById('controls-container');
const mainContent = document.querySelector('.main-content');

// API objects
let sessionPromise = null;
let inputAudioContext = null;
let outputAudioContext = null;
let mediaStream = null;
let scriptProcessor = null;
const audioSources = new Set();
let nextStartTime = 0;
let keepAliveInterval = null;
let sessionKeepAliveInterval = null;
let currentModelAudioChunks = [];

// --- UI Update Functions ---

function updateStatus(newStatus) {
  sessionStatus = newStatus;
  const statusInfo = {
    [SessionStatus.IDLE]: { text: 'Idle', color: 'var(--status-color-idle)', pulse: false },
    [SessionStatus.CONNECTING]: { text: 'Connecting...', color: 'var(--status-color-connecting)', pulse: true },
    [SessionStatus.LISTENING]: { text: 'Listening', color: 'var(--status-color-listening)', pulse: true },
    [SessionStatus.PROCESSING]: { text: 'Thinking...', color: 'var(--status-color-speaking)', pulse: true },
    [SessionStatus.SPEAKING]: { text: 'Speaking', color: 'var(--status-color-speaking)', pulse: false },
    [SessionStatus.ERROR]: { text: 'Error', color: 'var(--status-color-error)', pulse: false },
  }[newStatus] || { text: 'Unknown', color: 'var(--status-color-idle)', pulse: false };

  statusChipText.textContent = statusInfo.text;
  statusChipDot.style.backgroundColor = statusInfo.color;
  
  if (statusInfo.pulse) {
    statusChip.classList.add('animate-pulse');
  } else {
    statusChip.classList.remove('animate-pulse');
  }

  updateFooter();
  updateTranscriptPlaceholder();
}

async function playAudio(audioBuffer) {
    if (!audioBuffer) return;

    let context = outputAudioContext;
    let isTempContext = false;

    if (!context || context.state === 'closed') {
        try {
            const AudioContext = window.AudioContext || window.webkitAudioContext;
            context = new AudioContext({ sampleRate: OUTPUT_SAMPLE_RATE });
            isTempContext = true;
        } catch (e) {
            console.error("Failed to create temporary AudioContext:", e);
            return;
        }
    } else if (context.state === 'suspended') {
        try {
            await context.resume();
        } catch (e) {
            console.error("Error resuming AudioContext:", e);
            return;
        }
    }
    
    if (context.state !== 'running') return;

    try {
        const source = context.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(context.destination);
        
        if (isTempContext) {
            source.onended = () => context.close();
        }
        source.start(0);
    } catch (e) {
        console.error("Error playing audio source:", e);
    }
}

function renderTranscript() {
    const shouldScroll = mainContent.scrollHeight - mainContent.clientHeight <= mainContent.scrollTop + 100;

    transcriptContainer.innerHTML = '';
    if (transcript.length === 0) {
        transcriptContainer.appendChild(transcriptPlaceholder);
        updateTranscriptPlaceholder();
        return;
    }
    
    transcript.forEach(entry => {
        const entryWrapper = document.createElement('div');
        entryWrapper.className = `chat-entry ${entry.speaker}`;
        
        const avatar = document.createElement('div');
        avatar.className = "avatar";
        if (entry.speaker === 'model') {
            avatar.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor"><path d="M12 12c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm0 2c-2.67 0-8 1.34-8 4v2h16v-2c0-2.66-5.33-4-8-4z"/></svg>`;
        } else {
            avatar.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor"><path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3zm-1-9c0-1.1.9-2 2-2s2 .9 2 2v6c0 1.1-.9 2-2 2s-2-.9-2-2V5zm6 6c0 2.76-2.24 5-5 5s-5-2.24-5-5H5c0 3.53 2.61 6.43 6 6.92V21h2v-2.08c3.39-.49 6-3.39 6-6.92h-2z"/></svg>`;
        }
        entryWrapper.appendChild(avatar);

        const bubbleContainer = document.createElement('div');
        bubbleContainer.className = 'chat-bubble-container';

        const bubble = document.createElement('div');
        bubble.className = 'chat-bubble';

        const textContent = document.createElement('div');
        textContent.className = 'text-content';
        if (!entry.isFinal) textContent.classList.add('interim');
        textContent.innerHTML = `<p>${entry.text}</p>`;

        if (entry.romaji || entry.translation) {
            const metadata = document.createElement('div');
            metadata.className = 'metadata';
            if (entry.romaji) metadata.innerHTML += `<p class="romaji"><strong>Transliteration/Romaji:</strong> ${entry.romaji}</p>`;
            if (entry.translation) metadata.innerHTML += `<p class="translation"><strong>Translation:</strong> ${entry.translation}</p>`;
            textContent.appendChild(metadata);
        }
        
        bubble.appendChild(textContent);
        bubbleContainer.appendChild(bubble);

        if (entry.speaker === 'model' && entry.isFinal && entry.audioBuffer) {
            const playButton = document.createElement('button');
            playButton.className = 'replay-button';
            playButton.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>`;
            playButton.onclick = () => playAudio(entry.audioBuffer);
            bubbleContainer.appendChild(playButton);
        }
        
        entryWrapper.appendChild(bubbleContainer);
        transcriptContainer.appendChild(entryWrapper);
    });
    
    if (shouldScroll) {
        mainContent.scrollTop = mainContent.scrollHeight;
    }
}

function updateTranscriptPlaceholder() {
    if (transcript.length > 0) {
       transcriptPlaceholder.classList.add('hidden');
       return;
    }
    transcriptPlaceholder.classList.remove('hidden');
    const placeholderText = transcriptPlaceholder.querySelector('p');
    if (sessionStatus === SessionStatus.IDLE || sessionStatus === SessionStatus.ERROR) {
        placeholderText.textContent = 'Click the microphone button to start a conversation.';
    } else if (sessionStatus === SessionStatus.CONNECTING) {
        placeholderText.textContent = 'Connecting to Gemini...';
    } else {
        placeholderText.textContent = 'I\'m listening... speak naturally!';
    }
}

function setErrorMessage(message) {
  if (message) {
    errorMessageEl.textContent = message;
    errorMessageEl.classList.remove('hidden');
  } else {
    errorMessageEl.classList.add('hidden');
  }
}

function updateFooter() {
    controlsContainer.innerHTML = '';
    const isConversationActive = sessionStatus !== SessionStatus.IDLE && sessionStatus !== SessionStatus.ERROR;

    if (!isKeySelected) {
        const selectKeyContainer = document.createElement('div');
        selectKeyContainer.style.textAlign = 'center';
        
        const selectKeyButton = document.createElement('button');
        selectKeyButton.className = 'md-button tonal-button';
        selectKeyButton.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor"><path d="M12.65 10A2.5 2.5 0 0 0 10.5 12.15c.66 1.18 2.1 1.63 3.3 1.16.4-.16.72-.49.88-.88A2.5 2.5 0 0 0 12.65 10zM21 10h-3V8h-2v2h-2v2h2v2h2v-2h3v-2zM10 4c-4.42 0-8 3.58-8 8s3.58 8 8 8 8-3.58 8-8c0-1.45-.39-2.8-1.06-4.01l-1.42 1.42C15.83 10.36 16 11.15 16 12c0 3.31-2.69 6-6 6s-6-2.69-6-6 2.69-6 6-6c.85 0 1.64.17 2.37.49l1.42-1.42C12.8 4.39 11.45 4 10 4z"/></svg><span>Select API Key</span>`;
        selectKeyButton.onclick = handleSelectKey;
        
        const billingInfo = document.createElement('p');
        billingInfo.className = 'billing-info';
        billingInfo.innerHTML = `Paid project API key required. <a href="https://ai.google.dev/gemini-api/docs/billing" target="_blank">Docs</a>`;

        selectKeyContainer.appendChild(selectKeyButton);
        selectKeyContainer.appendChild(billingInfo);
        controlsContainer.appendChild(selectKeyContainer);
    } else {
        const fab = document.createElement('button');
        fab.className = 'fab';
        if (!isConversationActive) {
            fab.innerHTML = `<svg width="28" height="28" viewBox="0 0 24 24" fill="currentColor"><path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3zm-1-9c0-1.1.9-2 2-2s2 .9 2 2v6c0 1.1-.9 2-2 2s-2-.9-2-2V5zm6 6c0 2.76-2.24 5-5 5s-5-2.24-5-5H5c0 3.53 2.61 6.43 6 6.92V21h2v-2.08c3.39-.49 6-3.39 6-6.92h-2z"/></svg>`;
            fab.onclick = startConversation;
        } else {
            fab.classList.add('stop');
            fab.innerHTML = `<svg width="28" height="28" viewBox="0 0 24 24" fill="currentColor"><path d="M6 6h12v12H6z"/></svg>`;
            fab.onclick = stopConversation;
        }
        controlsContainer.appendChild(fab);
    }
}

// --- Core Application Logic ---

async function stopConversation() {
    if (keepAliveInterval) clearInterval(keepAliveInterval);
    if (sessionKeepAliveInterval) clearInterval(sessionKeepAliveInterval);

    if (sessionPromise) {
        try {
            const session = await sessionPromise;
            session.close();
        } catch (error) {
            console.error("Error closing session:", error);
        }
        sessionPromise = null;
    }

    if (scriptProcessor) {
        scriptProcessor.disconnect();
        scriptProcessor = null;
    }
    
    if (mediaStream) {
        mediaStream.getTracks().forEach(track => track.stop());
        mediaStream = null;
    }

    if (inputAudioContext) {
        inputAudioContext.close().catch(() => {});
        inputAudioContext = null;
    }
    
    if (outputAudioContext) {
        outputAudioContext.close().catch(() => {});
        outputAudioContext = null;
    }

    audioSources.forEach(source => { try { source.stop(); } catch(e){} });
    audioSources.clear();
    nextStartTime = 0;
    currentModelAudioChunks = [];
    
    if (sessionStatus !== SessionStatus.ERROR) {
      updateStatus(SessionStatus.IDLE);
    }
}

async function postProcessModelTurn(entryIndex, textToProcess) {
    if (textToProcess.trim().length < 2) return;

    const isTransliteratable = /[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\uAC00-\uD7A3\u0400-\u04FF\u0600-\u06FF\u0590-\u05FF]/.test(textToProcess);
    const isNonEnglish = /[^\x00-\x7F]/.test(textToProcess);

    try {
        const apiKey = process.env.API_KEY;
        if (!apiKey) return;
        
        const ai = new GoogleGenAI({ apiKey });

        if (isTransliteratable) {
            const response = await ai.models.generateContent({
                model: TEXT_PROCESS_MODEL,
                contents: `For the following text, provide its transliteration and English translation. JSON format with 'transliteration' and 'translation' keys. Text: "${textToProcess}"`,
                config: {
                    responseMimeType: "application/json",
                    responseSchema: {
                        type: Type.OBJECT,
                        properties: {
                            transliteration: { type: Type.STRING },
                            translation: { type: Type.STRING }
                        },
                        required: ["transliteration", "translation"]
                    },
                },
            });
            const result = JSON.parse(response.text);
            if (transcript[entryIndex]) {
                transcript[entryIndex].romaji = result.transliteration;
                transcript[entryIndex].translation = result.translation;
            }
        } else if (isNonEnglish) {
            const response = await ai.models.generateContent({
                model: TEXT_PROCESS_MODEL,
                contents: `Translate to English: "${textToProcess}"`,
            });
            if (transcript[entryIndex]) {
                transcript[entryIndex].translation = response.text.trim();
            }
        }
        renderTranscript();
    } catch (e) { console.error("Post-process error:", e); }
}

async function handleOnMessage(message) {
    if (message.serverContent?.outputTranscription) {
        const text = message.serverContent.outputTranscription.text;
        const last = transcript[transcript.length - 1];
        if (last && last.speaker === 'model' && !last.isFinal) {
            // Check if the new text is cumulative or incremental
            // Use trim() to be resilient to whitespace variations
            if (text.trim().startsWith(last.text.trim())) {
                last.text = text;
            } else {
                last.text += text;
            }
        } else {
            currentModelAudioChunks = [];
            transcript.push({ speaker: 'model', text, isFinal: false });
        }
        updateStatus(SessionStatus.SPEAKING);
    } else if (message.serverContent?.inputTranscription) {
        const text = message.serverContent.inputTranscription.text;
        const last = transcript[transcript.length - 1];
        if (last && last.speaker === 'user' && !last.isFinal) {
            // Check if the new text is cumulative or incremental
            // Use trim() to be resilient to whitespace variations
            if (text.trim().startsWith(last.text.trim())) {
                last.text = text;
            } else {
                last.text += text;
            }
        } else {
            transcript.push({ speaker: 'user', text, isFinal: false });
        }
    }
    
    if (message.serverContent?.turnComplete) {
        updateStatus(SessionStatus.LISTENING);
        const lastEntry = transcript[transcript.length - 1];
        if (lastEntry && !lastEntry.isFinal) {
            lastEntry.isFinal = true;
            if (lastEntry.speaker === 'model') {
                postProcessModelTurn(transcript.length - 1, lastEntry.text);
                if (currentModelAudioChunks.length > 0 && outputAudioContext) {
                    lastEntry.audioBuffer = concatenateAudioBuffers(currentModelAudioChunks, outputAudioContext);
                }
                currentModelAudioChunks = [];
            }
        }
    }

    renderTranscript();

    const base64Audio = message.serverContent?.modelTurn?.parts[0]?.inlineData?.data;
    if (base64Audio && outputAudioContext?.state === 'running') {
        try {
            nextStartTime = Math.max(nextStartTime, outputAudioContext.currentTime);
            const audioBuffer = await decodeAudioData(decode(base64Audio), outputAudioContext, OUTPUT_SAMPLE_RATE, 1);
            currentModelAudioChunks.push(audioBuffer);
            
            const source = outputAudioContext.createBufferSource();
            source.buffer = audioBuffer;
            source.connect(outputAudioContext.destination);
            source.onended = () => audioSources.delete(source);
            source.start(nextStartTime);
            nextStartTime += audioBuffer.duration;
            audioSources.add(source);
        } catch (e) { console.error("Audio decode error:", e); }
    }
    
    if (message.serverContent?.interrupted) {
        audioSources.forEach(s => { try { s.stop(); } catch(e){} });
        audioSources.clear();
        nextStartTime = 0;
        currentModelAudioChunks = [];
    }
}

async function startConversation() {
    if (!isKeySelected) return;

    await stopConversation();
    setErrorMessage(null);
    transcript = [];
    renderTranscript();
    updateStatus(SessionStatus.CONNECTING);

    const apiKey = process.env.API_KEY;
    if (!apiKey) {
        setErrorMessage("API key missing. Please select one.");
        isKeySelected = false;
        updateStatus(SessionStatus.ERROR);
        return;
    }

    try {
        const ai = new GoogleGenAI({ apiKey });
        mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });

        const AudioContext = window.AudioContext || window.webkitAudioContext;
        inputAudioContext = new AudioContext({ sampleRate: INPUT_SAMPLE_RATE });
        outputAudioContext = new AudioContext({ sampleRate: OUTPUT_SAMPLE_RATE });

        keepAliveInterval = setInterval(() => {
            [inputAudioContext, outputAudioContext].forEach(ctx => {
                if (ctx?.state === 'suspended') ctx.resume();
            });
        }, 2000);

        sessionPromise = ai.live.connect({
            model: LIVE_MODEL,
            callbacks: {
                onopen: () => {
                    updateStatus(SessionStatus.LISTENING);
                    const inputSource = inputAudioContext.createMediaStreamSource(mediaStream);
                    scriptProcessor = inputAudioContext.createScriptProcessor(SCRIPT_PROCESSOR_BUFFER_SIZE, 1, 1);
                    scriptProcessor.onaudioprocess = (e) => {
                        const inputData = e.inputBuffer.getChannelData(0);
                        const pcmBlob = createBlob(inputData);
                        sessionPromise?.then(s => s.sendRealtimeInput({ audio: pcmBlob }));
                    };
                    inputSource.connect(scriptProcessor);
                    scriptProcessor.connect(inputAudioContext.destination);

                    sessionKeepAliveInterval = setInterval(() => {
                        const ping = createBlob(new Float32Array(128).fill(0));
                        sessionPromise?.then(s => s.sendRealtimeInput({ audio: ping }));
                    }, 45000);
                },
                onmessage: handleOnMessage,
                onerror: (e) => {
                    console.error("Session Error:", e);
                    let msg = "Connection error. Check your API key and network.";
                    if (e.message?.toLowerCase().includes("requested entity was not found")) {
                        msg = "Model not found or API disabled. Please check your API key project.";
                        isKeySelected = false;
                    }
                    setErrorMessage(msg);
                    updateStatus(SessionStatus.ERROR);
                    stopConversation();
                },
                onclose: () => {
                    if (sessionStatus !== SessionStatus.ERROR) stopConversation();
                },
            },
            config: {
                responseModalities: [Modality.AUDIO],
                inputAudioTranscription: {},
                outputAudioTranscription: {},
                speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: 'Zephyr' } } },
                systemInstruction: 'You are Gemini Voice, a helpful multilingual AI. Speak naturally and concisely. Match the user\'s language.',
            },
        });

        await sessionPromise;
    } catch (error) {
        console.error("Startup Error:", error);
        setErrorMessage(error.message || "Failed to start. Check permissions.");
        updateStatus(SessionStatus.ERROR);
        stopConversation();
    }
}

async function handleSelectKey() {
    await window.aistudio?.openSelectKey();
    isKeySelected = true;
    setErrorMessage(null);
    updateFooter();
}

// --- Initialization ---

async function initializeApp() {
    const vh = () => document.documentElement.style.setProperty('--vh', `${window.innerHeight * 0.01}px`);
    window.addEventListener('resize', vh);
    vh();

    if (window.aistudio && await window.aistudio.hasSelectedApiKey()) {
        isKeySelected = true;
    }
    updateStatus(SessionStatus.IDLE);
}

document.addEventListener('DOMContentLoaded', initializeApp);