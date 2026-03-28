
import React, { useState, useRef, useCallback, useEffect } from 'react';
import { GoogleGenAI, LiveServerMessage, Modality, Blob, Type } from '@google/genai';
import { Play, Bot, User, Mic, Square, Key } from 'lucide-react';
import { SessionStatus, TranscriptEntry } from './types';
import { decode, decodeAudioData, createBlob, concatenateAudioBuffers } from './lib/audioUtils';

// Constants
const INPUT_SAMPLE_RATE = 16000;
const OUTPUT_SAMPLE_RATE = 24000;
const SCRIPT_PROCESSOR_BUFFER_SIZE = 4096;

// A local interface for the session object, as it is not exported from the library.
interface LiveSession {
  close(): void;
  sendRealtimeInput(request: { audio: Blob }): void;
}

// FIX: Resolve TypeScript error by moving the `AIStudio` interface definition into the `declare global` block. This ensures that the interface is declared in the global scope, preventing type conflicts when augmenting the global `Window` object.
// A local interface for aistudio window object
declare global {
    interface AIStudio {
        hasSelectedApiKey: () => Promise<boolean>;
        // FIX: Changed return type from `Promise<boolean>` to `Promise<void>` to match the expected type from a different declaration and resolve the TypeScript error.
        openSelectKey: () => Promise<void>;
    }
    interface Window {
        aistudio?: AIStudio;
    }
}


const StatusIndicator: React.FC<{ status: SessionStatus }> = ({ status }) => {
    const getStatusInfo = () => {
        switch (status) {
            case SessionStatus.IDLE:
                return { text: 'Idle', color: 'bg-gray-500' };
            case SessionStatus.CONNECTING:
                return { text: 'Connecting...', color: 'bg-yellow-500 animate-pulse' };
            case SessionStatus.LISTENING:
                return { text: 'Listening...', color: 'bg-green-500 animate-pulse' };
            case SessionStatus.PROCESSING:
                return { text: 'Processing...', color: 'bg-blue-500 animate-pulse' };
            case SessionStatus.SPEAKING:
                return { text: 'Speaking...', color: 'bg-purple-500' };
            case SessionStatus.ERROR:
                return { text: 'Error', color: 'bg-red-500' };
            default:
                return { text: 'Unknown', color: 'bg-gray-700' };
        }
    };
    const { text, color } = getStatusInfo();
    return (
        <div className="flex items-center space-x-2">
            <div className={`w-3 h-3 rounded-full ${color}`}></div>
            <span className="text-sm text-gray-300">{text}</span>
        </div>
    );
};


const App: React.FC = () => {
    const [sessionStatus, setSessionStatus] = useState<SessionStatus>(SessionStatus.IDLE);
    const [transcript, setTranscript] = useState<TranscriptEntry[]>([]);
    const [errorMessage, setErrorMessage] = useState<string | null>(null);
    const [isKeySelected, setIsKeySelected] = useState<boolean>(false);

    const sessionPromiseRef = useRef<Promise<LiveSession> | null>(null);
    const inputAudioContextRef = useRef<AudioContext | null>(null);
    const outputAudioContextRef = useRef<AudioContext | null>(null);
    const mediaStreamRef = useRef<MediaStream | null>(null);
    const scriptProcessorRef = useRef<ScriptProcessorNode | null>(null);
    const audioSourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
    const nextStartTimeRef = useRef<number>(0);
    const keepAliveIntervalRef = useRef<number | null>(null);
    const sessionKeepAliveIntervalRef = useRef<number | null>(null);
    const currentModelAudioChunksRef = useRef<AudioBuffer[]>([]);
    
    const transcriptEndRef = useRef<HTMLDivElement | null>(null);

    useEffect(() => {
        transcriptEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }, [transcript]);

    // Check for API key on initial load
    useEffect(() => {
        const checkApiKey = async () => {
            if (await window.aistudio?.hasSelectedApiKey()) {
                setIsKeySelected(true);
            }
        };
        checkApiKey();
    }, []);

    const stopConversation = useCallback(async () => {
        setSessionStatus(SessionStatus.IDLE);

        if (keepAliveIntervalRef.current) {
            clearInterval(keepAliveIntervalRef.current);
            keepAliveIntervalRef.current = null;
        }

        if (sessionKeepAliveIntervalRef.current) {
            clearInterval(sessionKeepAliveIntervalRef.current);
            sessionKeepAliveIntervalRef.current = null;
        }
        
        if (sessionPromiseRef.current) {
            try {
                const session = await sessionPromiseRef.current;
                session.close();
            } catch (error) {
                console.error("Error closing session:", error);
            }
            sessionPromiseRef.current = null;
        }

        if (scriptProcessorRef.current) {
            scriptProcessorRef.current.disconnect();
            scriptProcessorRef.current = null;
        }
        
        mediaStreamRef.current?.getTracks().forEach(track => track.stop());
        mediaStreamRef.current = null;

        inputAudioContextRef.current?.close().catch(console.error);
        inputAudioContextRef.current = null;
        
        outputAudioContextRef.current?.close().catch(console.error);
        outputAudioContextRef.current = null;

        audioSourcesRef.current.forEach(source => source.stop());
        audioSourcesRef.current.clear();
        nextStartTimeRef.current = 0;
        currentModelAudioChunksRef.current = [];

    }, []);

    const postProcessModelTurn = useCallback(async (entryIndex: number, textToProcess: string) => {
        if (textToProcess.trim().length < 2) {
            return;
        }

        const isTransliteratable = /[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\uAC00-\uD7A3\u0400-\u04FF\u0600-\u06FF\u0590-\u05FF]/.test(textToProcess);
        const isPotentiallyNonEnglish = /[^\x00-\x7F]/.test(textToProcess);

        try {
            const apiKey = process.env.API_KEY;
            if (!apiKey) return;
            const ai = new GoogleGenAI({ apiKey });

            if (isTransliteratable) {
                const response = await ai.models.generateContent({
                    model: 'gemini-3.1-flash-lite-preview',
                    contents: `For the following text, provide its transliteration and English translation. JSON format with 'transliteration' and 'translation' keys. Text: "${textToProcess}"`,
                    config: {
                        responseMimeType: "application/json",
                        responseSchema: {
                            type: Type.OBJECT,
                            properties: {
                                transliteration: {
                                    type: Type.STRING,
                                    description: "The transliteration (romanized) version of the text."
                                },
                                translation: {
                                    type: Type.STRING,
                                    description: "The English translation of the text."
                                }
                            },
                            required: ["transliteration", "translation"]
                        },
                    },
                });
                
                    try {
                        const result = JSON.parse(response.text);
                        const { transliteration, translation } = result;

                        setTranscript(prev => {
                            if (!prev[entryIndex]) return prev;
                            const newTranscript = [...prev];
                            newTranscript[entryIndex] = {
                                ...newTranscript[entryIndex],
                                romaji: transliteration,
                                translation
                            };
                            return newTranscript;
                        });
                    } catch (e) {
                        console.error("Failed to parse JSON from model response:", e, response.text);
                    }
            } else if (isPotentiallyNonEnglish) {
                const response = await ai.models.generateContent({
                    model: 'gemini-3.1-flash-lite-preview',
                    contents: `Translate the following text to English. Provide only the translation, without any additional comments or explanations: "${textToProcess}"`,
                });
                const translation = response.text.trim();

                setTranscript(prev => {
                    if (!prev[entryIndex]) return prev;
                    const newTranscript = [...prev];
                    newTranscript[entryIndex] = {
                        ...newTranscript[entryIndex],
                        translation
                    };
                    return newTranscript;
                });
            }
        } catch (error) {
            console.error("Failed to post-process model text:", error);
        }
    }, []);

    const handleOnMessage = useCallback(async (message: LiveServerMessage) => {
        if (message.serverContent?.outputTranscription) {
            const text = message.serverContent.outputTranscription.text;
            setTranscript(prev => {
                if (prev.length === 0) {
                    return [{ speaker: 'model', text, isFinal: false }];
                }
                const last = prev[prev.length - 1];
                if (last.speaker === 'model' && !last.isFinal) {
                    // Check if the new text is cumulative or incremental
                    // Use trim() to be resilient to whitespace variations
                    const newText = text.trim().startsWith(last.text.trim()) ? text : last.text + text;
                    // Create a NEW object to avoid mutation issues (Strict Mode fix)
                    return [...prev.slice(0, -1), { ...last, text: newText }];
                }
                
                // Starting NEW model turn: Do NOT clear chunks here, 
                // as audio might have arrived before the first transcription.
                return [...prev, { speaker: 'model', text, isFinal: false }];
            });
            setSessionStatus(SessionStatus.SPEAKING);
        } else if (message.serverContent?.inputTranscription) {
            const text = message.serverContent.inputTranscription.text;
            setTranscript(prev => {
                if (prev.length === 0) {
                    return [{ speaker: 'user', text, isFinal: false }];
                }
                const last = prev[prev.length - 1];
                if (last.speaker === 'user' && !last.isFinal) {
                    // Check if the new text is cumulative or incremental
                    // Use trim() to be resilient to whitespace variations
                    const newText = text.trim().startsWith(last.text.trim()) ? text : last.text + text;
                    // Create a NEW object to avoid mutation issues (Strict Mode fix)
                    return [...prev.slice(0, -1), { ...last, text: newText }];
                }
                
                // Starting NEW user turn: Clear model audio chunks from previous turn
                currentModelAudioChunksRef.current = [];
                return [...prev, { speaker: 'user', text, isFinal: false }];
            });
        }
        
        if (message.serverContent?.turnComplete) {
            setSessionStatus(SessionStatus.LISTENING);
            setTranscript(prev => {
                const lastModelIndex = [...prev].reverse().findIndex(e => e.speaker === 'model' && !e.isFinal);
                if (lastModelIndex !== -1) {
                    const actualIndex = prev.length - 1 - lastModelIndex;
                    const entry = prev[actualIndex];
                    const finalEntry = { ...entry, isFinal: true };
                    
                    if (outputAudioContextRef.current && currentModelAudioChunksRef.current.length > 0) {
                        try {
                            const fullAudio = concatenateAudioBuffers(currentModelAudioChunksRef.current, outputAudioContextRef.current);
                            finalEntry.audioBuffer = fullAudio || undefined;
                            console.log(`Attached audio buffer to transcript entry ${actualIndex}. Chunks: ${currentModelAudioChunksRef.current.length}`);
                        } catch (err) {
                            console.error("Error concatenating audio buffers:", err);
                        }
                    } else {
                        console.log(`No audio chunks to attach for entry ${actualIndex}. Chunks length: ${currentModelAudioChunksRef.current.length}`);
                    }

                    const newTranscript = [...prev];
                    newTranscript[actualIndex] = finalEntry;
                    postProcessModelTurn(actualIndex, finalEntry.text);
                    return newTranscript;
                }
                return prev;
            });
        }

        const base64Audio = message.serverContent?.modelTurn?.parts[0]?.inlineData?.data;
        if (base64Audio && outputAudioContextRef.current) {
            const audioContext = outputAudioContextRef.current;
            nextStartTimeRef.current = Math.max(nextStartTimeRef.current, audioContext.currentTime);
            
            const audioBuffer = await decodeAudioData(decode(base64Audio), audioContext, OUTPUT_SAMPLE_RATE, 1);
            currentModelAudioChunksRef.current.push(audioBuffer);
            
            // If the turn is already marked as final, update the audio buffer
            setTranscript(prev => {
                const lastModelIndex = [...prev].reverse().findIndex(e => e.speaker === 'model');
                if (lastModelIndex !== -1) {
                    const actualIndex = prev.length - 1 - lastModelIndex;
                    const entry = prev[actualIndex];
                    if (entry.isFinal && !entry.audioBuffer) {
                        const fullAudio = concatenateAudioBuffers(currentModelAudioChunksRef.current, audioContext);
                        if (fullAudio) {
                            const newTranscript = [...prev];
                            newTranscript[actualIndex] = { ...entry, audioBuffer: fullAudio };
                            return newTranscript;
                        }
                    }
                }
                return prev;
            });

            const source = audioContext.createBufferSource();
            source.buffer = audioBuffer;
            source.connect(audioContext.destination);
            
            source.addEventListener('ended', () => {
                audioSourcesRef.current.delete(source);
            });
            
            source.start(nextStartTimeRef.current);
            nextStartTimeRef.current += audioBuffer.duration;
            audioSourcesRef.current.add(source);
        }
        
        const interrupted = message.serverContent?.interrupted;
        if (interrupted) {
            audioSourcesRef.current.forEach(source => source.stop());
            audioSourcesRef.current.clear();
            nextStartTimeRef.current = 0;
            currentModelAudioChunksRef.current = []; // Clear chunks on interruption
            console.log("Model output was interrupted.");
        }

    }, [postProcessModelTurn]);

    const startConversation = useCallback(async () => {
        if (!isKeySelected) {
            setErrorMessage("Please select an API key before starting.");
            setSessionStatus(SessionStatus.ERROR);
            return;
        }

        setErrorMessage(null);
        setTranscript([]);
        setSessionStatus(SessionStatus.CONNECTING);

        const apiKey = process.env.API_KEY;
        if (!apiKey) {
            setErrorMessage("API key not found. Please select a valid API key.");
            setSessionStatus(SessionStatus.ERROR);
            setIsKeySelected(false);
            return;
        }

        try {
            const ai = new GoogleGenAI({ apiKey });
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            mediaStreamRef.current = stream;

            inputAudioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: INPUT_SAMPLE_RATE });
            outputAudioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: OUTPUT_SAMPLE_RATE });

            if (keepAliveIntervalRef.current) {
                clearInterval(keepAliveIntervalRef.current);
            }
            keepAliveIntervalRef.current = window.setInterval(() => {
                if (inputAudioContextRef.current?.state === 'suspended') {
                    console.log('Input audio context suspended, resuming...');
                    inputAudioContextRef.current.resume();
                }
                if (outputAudioContextRef.current?.state === 'suspended') {
                    console.log('Output audio context suspended, resuming...');
                    outputAudioContextRef.current.resume();
                }
            }, 3000);

            sessionPromiseRef.current = ai.live.connect({
                model: 'gemini-3.1-flash-live-preview',
                callbacks: {
                    onopen: () => {
                        setSessionStatus(SessionStatus.LISTENING);
                        const inputSource = inputAudioContextRef.current!.createMediaStreamSource(stream);
                        scriptProcessorRef.current = inputAudioContextRef.current!.createScriptProcessor(SCRIPT_PROCESSOR_BUFFER_SIZE, 1, 1);
                        
                        scriptProcessorRef.current.onaudioprocess = (audioProcessingEvent) => {
                            const inputData = audioProcessingEvent.inputBuffer.getChannelData(0);
                            const pcmBlob = createBlob(inputData);
                            sessionPromiseRef.current?.then((session) => {
                                session.sendRealtimeInput({ audio: pcmBlob });
                            });
                        };
                        
                        inputSource.connect(scriptProcessorRef.current);
                        scriptProcessorRef.current.connect(inputAudioContextRef.current!.destination);

                        // Start session keep-alive to prevent disconnection
                        if (sessionKeepAliveIntervalRef.current) {
                            clearInterval(sessionKeepAliveIntervalRef.current);
                        }
                        sessionKeepAliveIntervalRef.current = window.setInterval(() => {
                            // Create a small silent audio blob to send as a ping
                            const silentAudio = new Float32Array(128).fill(0);
                            const silentBlob = createBlob(silentAudio);
                            sessionPromiseRef.current?.then((session) => {
                                console.log('Sending session keep-alive ping.');
                                session.sendRealtimeInput({ audio: silentBlob });
                            });
                        }, 50000); // Send a ping every 50 seconds
                    },
                    onmessage: handleOnMessage,
                    onerror: (e: ErrorEvent) => {
                        console.error("Session error:", e);
                        let message = 'An unknown error occurred during the session.';
                        if (e.message) {
                            const lowerCaseMessage = e.message.toLowerCase();
                            if (lowerCaseMessage.includes('network error') || lowerCaseMessage.includes('requested entity was not found')) {
                                message = 'Connection lost. This might be due to an invalid API key or network issue. Please select your key again.';
                                setIsKeySelected(false); // Reset to allow re-selection of key
                            } else if (lowerCaseMessage.includes('internal error')) {
                                message = 'An internal server error occurred. This may be a temporary issue. Please try again.';
                            } else {
                                message = e.message;
                            }
                        }
                        setErrorMessage(message);
                        setSessionStatus(SessionStatus.ERROR);
                        stopConversation();
                    },
                    onclose: () => {
                        console.log("Session closed.");
                        stopConversation();
                    },
                },
                config: {
                    responseModalities: [Modality.AUDIO],
                    inputAudioTranscription: {},
                    outputAudioTranscription: {},
                    speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: 'Zephyr' } } },
                    systemInstruction: 'You are Gemini, a friendly and helpful multilingual AI assistant. Your goal is to have a natural, long-running conversation. Always respond in the same language the user is speaking. Keep your responses concise. If the user pauses for a few moments, feel free to ask a question to keep the conversation going.',
                },
            });

            await sessionPromiseRef.current;
        } catch (error) {
            console.error("Failed to start conversation:", error);
            let message = "An unknown error occurred while starting.";
            if (error instanceof Error && error.message) {
                const lowerCaseMessage = error.message.toLowerCase();
                if (lowerCaseMessage.includes('network error') || lowerCaseMessage.includes('requested entity was not found')) {
                    message = 'Connection failed. This is often due to an invalid API key. Please select your key again.';
                    setIsKeySelected(false); // Reset to allow re-selection of key
                } else {
                    message = error.message;
                }
            }
            setErrorMessage(message);
            setSessionStatus(SessionStatus.ERROR);
            await stopConversation();
        }
    }, [isKeySelected, handleOnMessage, stopConversation]);

    const handleSelectKey = async () => {
        // Assume success to avoid race conditions
        await window.aistudio?.openSelectKey();
        setIsKeySelected(true);
        setErrorMessage(null); // Clear previous errors
    };
    
    // Cleanup on unmount
    useEffect(() => {
        return () => {
            stopConversation();
        };
    // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    const playAudio = useCallback(async (audioBuffer: AudioBuffer) => {
        if (!audioBuffer) return;

        let audioContext = outputAudioContextRef.current;
    
        if (!audioContext || audioContext.state === 'closed') {
            audioContext = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: OUTPUT_SAMPLE_RATE });
            outputAudioContextRef.current = audioContext;
        }
    
        if (audioContext.state === 'suspended') {
            try {
                await audioContext.resume();
            } catch (e) {
                console.error("Error resuming AudioContext:", e);
                setErrorMessage("Could not activate audio. Please click again.");
                return;
            }
        }
        
        // After attempting to resume, check state again.
        if (audioContext.state !== 'running') {
            console.error(`Playback failed: AudioContext state is '${audioContext.state}', not 'running'.`);
            setErrorMessage("Audio system could not be started. You may need to interact with the page first.");
            return;
        }
    
        try {
            const source = audioContext.createBufferSource();
            source.buffer = audioBuffer;
            source.connect(audioContext.destination);
            source.start(0);
        } catch (e) {
            console.error("Error playing audio source:", e);
            setErrorMessage("An error occurred during audio playback.");
        }
    }, []);

    const isConversationActive = sessionStatus !== SessionStatus.IDLE && sessionStatus !== SessionStatus.ERROR;

    const renderTranscriptEntry = (entry: TranscriptEntry) => {
        const textClasses = `text-white whitespace-pre-wrap ${!entry.isFinal ? 'opacity-70' : ''}`;
        const hasExtraInfo = entry.romaji || entry.translation;
    
        return (
            <div className="flex flex-col">
                <p className={textClasses}>{entry.text}</p>
                {hasExtraInfo && <div className="mt-2 pt-2 border-t border-gray-600/50">
                    {entry.romaji && (
                         <p className="text-indigo-300 italic text-sm">
                            <strong>Transliteration/Romaji:</strong> {entry.romaji}
                        </p>
                    )}
                    {entry.translation && (
                        <p className={`text-gray-400 italic text-sm ${entry.romaji ? 'mt-1' : ''}`}>
                            <strong>Translation:</strong> {entry.translation}
                        </p>
                    )}
                </div>}
            </div>
        );
    }


    return (
        <div className="bg-gray-900 text-white h-screen flex flex-col font-sans overflow-hidden">
            <header className="bg-gray-800 shadow-md p-4 flex justify-between items-center flex-shrink-0">
                <h1 className="text-xl font-bold text-gray-100">Gemini Real-Time Voice Chat</h1>
                <StatusIndicator status={sessionStatus} />
            </header>

            <main className="flex-grow flex flex-col p-4 md:p-6 overflow-hidden min-h-0">
                <div className="bg-gray-800 rounded-lg shadow-inner flex-grow overflow-y-auto p-4 space-y-4 scroll-smooth">
                    {transcript.length === 0 && (
                        <div className="flex items-center justify-center h-full">
                            <p className="text-gray-400">
                                {sessionStatus === SessionStatus.IDLE || sessionStatus === SessionStatus.ERROR
                                ? 'Click the button below to begin.'
                                : 'Start speaking...'}
                            </p>
                        </div>
                    )}
                    {transcript.map((entry, index) => (
                        <div key={index} className={`flex items-start gap-3 ${entry.speaker === 'user' ? 'justify-end' : ''}`}>
                            {entry.speaker === 'model' && (
                                <div className="w-8 h-8 rounded-full bg-indigo-500 flex items-center justify-center flex-shrink-0 shadow-sm">
                                    <Bot size={18} className="text-white" />
                                </div>
                            )}
                            <div className={`max-w-xs md:max-w-md lg:max-w-2xl px-4 py-2 rounded-lg shadow-sm ${entry.speaker === 'user' ? 'bg-blue-600' : 'bg-gray-700'}`}>
                                {renderTranscriptEntry(entry)}
                            </div>
                            {entry.speaker === 'model' && entry.isFinal && (
                                <button
                                    onClick={() => entry.audioBuffer && playAudio(entry.audioBuffer)}
                                    disabled={!entry.audioBuffer}
                                    className={`p-2 rounded-full flex-shrink-0 self-center shadow-md transition-all active:scale-95 ${
                                        entry.audioBuffer 
                                        ? "bg-indigo-600 text-white hover:bg-indigo-700 cursor-pointer" 
                                        : "bg-gray-700 text-gray-500 cursor-not-allowed opacity-50"
                                    }`}
                                    aria-label="Play audio"
                                    title={entry.audioBuffer ? "Listen again" : "Audio loading..."}
                                >
                                    <Play size={20} fill={entry.audioBuffer ? "currentColor" : "none"} />
                                </button>
                            )}
                            {entry.speaker === 'user' && (
                                <div className="w-8 h-8 rounded-full bg-gray-600 flex items-center justify-center flex-shrink-0 shadow-sm">
                                    <User size={18} className="text-white" />
                                </div>
                            )}
                        </div>
                    ))}
                    <div ref={transcriptEndRef} />
                </div>
            </main>

            <footer className="bg-gray-800 p-4 border-t border-gray-700 flex flex-col items-center justify-center">
                 {errorMessage && <p className="text-red-400 mb-4 text-center">{errorMessage}</p>}
                
                {!isKeySelected ? (
                    <div className="text-center">
                        <button
                            onClick={handleSelectKey}
                            className="bg-blue-600 hover:bg-blue-700 text-white font-bold py-3 px-6 rounded-full transition-all duration-200 flex items-center space-x-2 shadow-lg active:scale-95"
                        >
                            <Key size={20} />
                            <span>Select API Key</span>
                        </button>
                        <p className="text-xs text-gray-400 mt-2">
                            An API key is required. Please read the <a href="https://ai.google.dev/gemini-api/docs/billing" target="_blank" rel="noopener noreferrer" className="underline hover:text-gray-300">billing documentation</a> for more information.
                        </p>
                    </div>
                ) : !isConversationActive ? (
                    <button
                        onClick={startConversation}
                        className="bg-green-600 hover:bg-green-700 text-white font-bold py-3 px-6 rounded-full transition-all duration-200 flex items-center space-x-2 shadow-lg active:scale-95"
                    >
                        <Mic size={24} />
                        <span>Start Conversation</span>
                    </button>
                ) : (
                    <button
                        onClick={stopConversation}
                        className="bg-red-600 hover:bg-red-700 text-white font-bold py-3 px-6 rounded-full transition-all duration-200 flex items-center space-x-2 shadow-lg active:scale-95"
                    >
                       <Square size={24} fill="currentColor" />
                        <span>Stop Conversation</span>
                    </button>
                )}
            </footer>
        </div>
    );
};

export default App;
