import time
import queue
import sys
import json
import numpy as np
import sounddevice as sd
import webrtcvad
import io
import argparse
from scipy.io import wavfile
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import threading

import modal
from audio_compression import compress_wav_to_mp3, decompress_mp3_to_wav, get_compression_ratio
import requests

# Thread pool for parallel decompression (avoids blocking main loop)
_decompression_executor = ThreadPoolExecutor(max_workers=2)

# Audio configuration
SAMPLE_RATE = 16000
FRAME_DURATION_MS = 30
FRAME_SIZE = int(SAMPLE_RATE * FRAME_DURATION_MS / 1000)
VAD_LEVEL = 3
SILENCE_THRESHOLD_MS = 350  # Aggressive: was 800ms — saves ~450ms TTFA
TRAILING_SILENCE_FRAMES = 3  # Was 7 — less dead air captured
MAX_RECORD_SECS = 8

# Streaming audio player for low-latency playback
class StreamingAudioPlayer:
    """
    NON-BLOCKING audio player for true streaming.
    
    CRITICAL: Chunks are queued and played in background thread.
    This allows receiving next chunk WHILE previous is playing.
    
    LATENCY OPTIMIZATION:
    - add_chunk() returns IMMEDIATELY (non-blocking)
    - Audio plays in background via sounddevice callback
    - No gaps between chunks (continuous playback)
    """
    
    def __init__(self, sample_rate: int = 24000):
        self.sample_rate = sample_rate
        self.audio_queue = queue.Queue()
        self.playing = False
        self.stream = None
        self._playback_thread = None
        self._stop_event = None
        import threading
        self._lock = threading.Lock()
    
    def _playback_worker(self):
        """Background thread that plays queued audio chunks sequentially."""
        while not self._stop_event.is_set():
            try:
                # Wait for next chunk with timeout (allows checking stop event)
                data = self.audio_queue.get(timeout=0.1)
                if data is None:  # Poison pill
                    break
                if isinstance(data, tuple) and data[0] == "sentinel":
                    data[1].set()
                    continue
                # Play this chunk (blocking within thread is fine)
                sd.play(data, self.sample_rate)
                sd.wait()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"⚠️ Playback error: {e}")
    
    def start(self):
        """Start the background playback thread."""
        import threading
        if self._playback_thread is None or not self._playback_thread.is_alive():
            self._stop_event = threading.Event()
            self._playback_thread = threading.Thread(target=self._playback_worker, daemon=True)
            self._playback_thread.start()
    
    def add_chunk(self, audio_bytes: bytes):
        """
        Add WAV audio chunk to playback queue. Returns IMMEDIATELY.
        This is the key to low-latency streaming - we don't block on playback.
        """
        # Ensure playback thread is running
        self.start()
        
        # Decode audio bytes
        try:
            with io.BytesIO(audio_bytes) as f:
                sr, data = wavfile.read(f)
            
            # Resample if needed (rare - most TTS outputs 24kHz)
            if sr != self.sample_rate:
                from scipy import signal
                num_samples = int(len(data) * self.sample_rate / sr)
                data = signal.resample(data, num_samples).astype(np.int16)
            
            # Queue for playback - returns immediately
            self.audio_queue.put(data)
            
        except Exception as e:
            print(f"⚠️ Audio chunk error: {e}")

    def add_chunk_pcm(self, pcm_bytes: bytes, sample_rate: int = 24000):
        """
        Add RAW PCM int16 chunk — zero parsing overhead.
        This is the fast path for streaming mode.
        """
        self.start()
        try:
            data = np.frombuffer(pcm_bytes, dtype=np.int16)
            if sample_rate != self.sample_rate:
                from scipy import signal
                num_samples = int(len(data) * self.sample_rate / sample_rate)
                data = signal.resample(data, num_samples).astype(np.int16)
            self.audio_queue.put(data)
        except Exception as e:
            print(f"⚠️ PCM chunk error: {e}")
    
    def play_blocking(self, audio_bytes: bytes):
        """Play audio synchronously (for non-streaming mode only)."""
        try:
            with io.BytesIO(audio_bytes) as f:
                sr, data = wavfile.read(f)
            sd.play(data, sr)
            sd.wait()
        except Exception as e:
            print(f"⚠️ Playback error: {e}")
    
    def wait_for_completion(self):
        """Wait for all queued audio to finish playing."""
        done_event = threading.Event()
        self.audio_queue.put(("sentinel", done_event))
        done_event.wait(timeout=30.0)
    
    def stop(self):
        """Stop playback and cleanup."""
        if self._stop_event:
            self._stop_event.set()
        if self._playback_thread and self._playback_thread.is_alive():
            self.audio_queue.put(None)  # Poison pill
            self._playback_thread.join(timeout=1.0)

# Session metrics tracking
class SessionMetrics:
    def __init__(self):
        self.calls = []
        self.start_time = datetime.now()
    
    def add_call(self, metrics: dict, network_time: float, record_time: float):
        self.calls.append({
            **metrics,
            "network_overhead": network_time - metrics.get("total_pipeline", 0),
            "record_time": record_time,
            "e2e_time": record_time + network_time,
        })
    
    def print_summary(self):
        if not self.calls:
            return
        
        n = len(self.calls)
        avg = lambda key: sum(c.get(key, 0) for c in self.calls) / n
        
        print("\n" + "="*70)
        print(f"{'SESSION SUMMARY':^70}")
        print("="*70)
        print(f"Total calls: {n}")
        print(f"Session duration: {(datetime.now() - self.start_time).seconds}s")
        print("-"*70)
        print(f"{'Metric':<25} | {'Average':<12} | {'Min':<12} | {'Max':<12}")
        print("-"*70)
        
        for key, label in [
            ("asr_time", "ASR Time"),
            ("llm_time", "LLM Time"),
            ("tts_time", "TTS Time"),
            ("total_pipeline", "Pipeline Total"),
            ("network_overhead", "Network Overhead"),
            ("e2e_time", "End-to-End"),
        ]:
            vals = [c.get(key, 0) for c in self.calls]
            print(f"{label:<25} | {avg(key):<12.3f} | {min(vals):<12.3f} | {max(vals):<12.3f}")
        
        print("="*70)

class AudioRecorder:
    def __init__(self):
        self.vad = webrtcvad.Vad(VAD_LEVEL)
        self.q = queue.Queue()
        self.recording = False
        self.silence_start = None
        self.speech_detected = False
        self.trailing_silence_frames = 0

    def callback(self, indata, frames, time_info, status):
        if status:
            print(status, file=sys.stderr)
        self.q.put(indata.copy())

    def record_until_silence(self):
        print("\n🎤 Listening... (speak now)")
        self.q.queue.clear()
        audio_buffer = []
        self.speech_detected = False
        self.silence_start = None
        self.trailing_silence_frames = 0
        recording_start_time = time.time()
        max_record_seconds = MAX_RECORD_SECS
        
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='int16', callback=self.callback, blocksize=FRAME_SIZE):
            while True:
                try:
                    if time.time() - recording_start_time > max_record_seconds:
                        print("⏱️ Max duration reached, stopping.")
                        break
                    data = self.q.get()
                    is_speech = self.vad.is_speech(data.tobytes(), SAMPLE_RATE)
                    
                    if is_speech:
                        if not self.speech_detected:
                            print("🗣️ Speech detected...")
                            self.speech_detected = True
                        self.silence_start = None
                        self.trailing_silence_frames = 0
                        audio_buffer.append(data)
                    else:
                        if self.speech_detected:
                            if self.silence_start is None:
                                self.silence_start = time.time()
                            elif time.time() - self.silence_start > SILENCE_THRESHOLD_MS / 1000.0:
                                print("🛑 Silence detected, stopping recording.")
                                break
                            if self.trailing_silence_frames < TRAILING_SILENCE_FRAMES:
                                audio_buffer.append(data)
                                self.trailing_silence_frames += 1
                        else:
                            audio_buffer.append(data)
                            if len(audio_buffer) > 10:
                                audio_buffer.pop(0)
                    if len(audio_buffer) * FRAME_DURATION_MS / 1000 > MAX_RECORD_SECS:
                        print(f"⏱️ Max recording time reached ({MAX_RECORD_SECS}s), stopping.")
                        break
                                
                except KeyboardInterrupt:
                    return None

        # Flatten audio buffer
        return np.concatenate(audio_buffer)

def play_audio(audio_bytes):
    """Play audio bytes (handles both WAV and MP3). Returns immediately, plays in background."""
    # Check file format from header bytes
    header = audio_bytes[:4]
    is_wav = header[:4] == b'RIFF' or header[:4] == b'RIFX'
    is_mp3 = header[:3] == b'ID3' or header[:2] == b'\xff\xfb' or header[:2] == b'\xff\xfa'
    
    if is_mp3 or not is_wav:
        # MP3 or unknown format - try to convert using pydub
        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_mp3(io.BytesIO(audio_bytes))
            # Convert to numpy array for sounddevice
            samples = np.array(audio.get_array_of_samples())
            if audio.channels == 2:
                samples = samples.reshape((-1, 2))
            samplerate = audio.frame_rate
            data = samples
        except Exception as e:
            print(f"⚠️ pydub failed: {e}. Trying ffmpeg fallback...")
            # Fallback: save to temp file and use ffmpeg via pydub
            import tempfile
            import os
            with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name
            try:
                from pydub import AudioSegment
                audio = AudioSegment.from_file(tmp_path)
                samples = np.array(audio.get_array_of_samples())
                if audio.channels == 2:
                    samples = samples.reshape((-1, 2))
                samplerate = audio.frame_rate
                data = samples
            finally:
                os.unlink(tmp_path)
    else:
        # WAV - read directly
        with io.BytesIO(audio_bytes) as f:
            samplerate, data = wavfile.read(f)
    
    print(f"🔊 Playing response ({len(data)/samplerate:.1f}s)...")
    sd.play(data, samplerate)
    sd.wait()

def has_speech_pcm(pcm_data: np.ndarray, sample_rate: int = 16000, min_rms: float = 200.0, min_secs: float = 0.4) -> bool:
    """Check for speech directly on raw PCM numpy array — no WAV parse needed."""
    if len(pcm_data) / sample_rate < min_secs:
        return False
    rms = np.sqrt(np.mean(pcm_data.astype(np.float32) ** 2))
    return rms >= min_rms

def has_speech(wav_bytes: bytes, min_rms: float = 200.0, min_secs: float = 0.4) -> bool:
    """Legacy: check for speech from WAV bytes."""
    try:
        sr, data = wavfile.read(io.BytesIO(wav_bytes))
    except Exception:
        return True
    if len(data) / sr < min_secs:
        return False
    rms = np.sqrt(np.mean(data.astype(np.float32) ** 2))
    return rms >= min_rms

def parse_frames(buffer):
    """
    Parse the typed binary frame protocol used by /process_web_stream_binary.

    Frame format: [4-byte big-endian length][1-byte type][payload]
        type 0x01 = WAV audio chunk
        type 0x02 = JSON metadata (transcription, text, done, error)
    Sentinel: 4 zero bytes (end of stream).

    Falls back to the legacy untyped protocol ([4B length][WAV payload]).
    Returns (frames, remaining_buffer, done) where frames is a list of
    ("audio"|"meta", payload_bytes).
    """
    frames = []
    offset = 0
    done = False
    while len(buffer) - offset >= 4:
        length = int.from_bytes(buffer[offset:offset + 4], "big")
        if length == 0:  # sentinel
            done = True
            offset += 4
            break
        if length > 10 * 1024 * 1024:  # corrupt stream guard
            done = True
            break
        if len(buffer) - offset - 4 < length:
            break  # partial frame — wait for more bytes
        first = buffer[offset + 4]
        if first in (0x01, 0x02):
            ftype = "audio" if first == 0x01 else "meta"
            frames.append((ftype, buffer[offset + 5:offset + 4 + length]))
        else:
            # Legacy untyped payload: WAV audio
            frames.append(("audio", buffer[offset + 4:offset + 4 + length]))
        offset += 4 + length
    return frames, buffer[offset:], done

def print_metrics(metrics: dict, network_time: float, record_time: float, models: dict = None):
    """Print detailed latency breakdown."""
    asr = metrics.get("asr_time", 0)
    llm = metrics.get("llm_time", 0)
    tts = metrics.get("tts_time", 0)
    # Handle both old key (total_pipeline) and new key (total_time)
    pipeline = metrics.get("total_pipeline", 0) or metrics.get("total_time", 0)
    input_dur = metrics.get("input_duration", 0)
    output_dur = metrics.get("output_duration", 0)
    input_chars = metrics.get("input_chars", 0)
    output_chars = metrics.get("output_chars", 0)
    input_tokens = metrics.get("input_tokens", len(str(input_chars).split()))
    output_tokens = metrics.get("output_tokens", len(str(output_chars).split()))
    
    # Get model names from response or use defaults
    asr_name = models.get("asr", "ASR") if models else "ASR"
    llm_name = models.get("llm", "LLM") if models else "LLM"
    tts_name = models.get("tts", "TTS") if models else "TTS"
    
    # Avoid division by zero
    pipeline = max(pipeline, 0.001)
    
    network_overhead = network_time - pipeline
    e2e = record_time + network_time
    rtf = network_time / max(input_dur, 0.1)
    
    print("\n" + "="*70)
    print(f"{'LATENCY BREAKDOWN':^70}")
    print("="*70)
    print(f"{'Component':<25} | {'Time (s)':<10} | {'%':<8} | {'Details':<20}")
    print("-"*70)
    print(f"{'Recording':<25} | {record_time:<10.3f} | {'-':<8} | {input_dur:.1f}s audio captured")
    print("-"*70)
    print(f"{'ASR: ' + asr_name[:20]:<25} | {asr:<10.3f} | {asr/pipeline*100:>6.1f}% | {input_dur:.1f}s → {input_chars} chars")
    print(f"{'LLM: ' + llm_name[:20]:<25} | {llm:<10.3f} | {llm/pipeline*100:>6.1f}% | {input_tokens}→{output_tokens} tokens")
    print(f"{'TTS: ' + tts_name[:20]:<25} | {tts:<10.3f} | {tts/pipeline*100:>6.1f}% | {output_chars} chars → {output_dur:.1f}s")
    print("-"*70)
    print(f"{'Pipeline Total':<25} | {pipeline:<10.3f} | {'100%':<8} | Single container")
    print(f"{'Network Overhead':<25} | {max(network_overhead, 0):<10.3f} | {'-':<8} | Serialization + transfer")
    print("-"*70)
    print(f"{'End-to-End':<25} | {e2e:<10.3f} | {'-':<8} | Record → Response ready")
    print("="*70)
    print(f"  RTF (Real-Time Factor): {rtf:.2f}x | "
          f"Throughput: {output_dur/max(network_time, 0.1):.2f}x realtime")
    print("="*70 + "\n")


def main():
    """
    Real-time speech-to-speech client.

    Modes:
        (default):   STREAMING - audio plays while LLM is still generating
        --batch:     BATCH - waits for full response before playing (legacy)
    """
    parser = argparse.ArgumentParser(description="Speech-to-Speech Client")
    parser.add_argument("--batch", action="store_true",
                        help="Use legacy BATCH mode (slower, waits for full response)")
    parser.add_argument("--http-url", type=str, default=None)
    parser.add_argument("--http-stream-url", type=str, default=None)
    parser.add_argument("--legacy-compression", action="store_true")
    args = parser.parse_args()
    # Streaming is now the default — invert the flag
    args.streaming = not args.batch
    
    print("🚀 Starting real-time speech-to-speech client...")
    print(f"   Mode: {'STREAMING (low latency)' if args.streaming else 'BATCH (legacy)'}")
    print(f"   Silence threshold: {SILENCE_THRESHOLD_MS}ms")
    use_http = bool(args.http_url or args.http_stream_url)
    print(f"   Transport: {'HTTP binary' if use_http else 'Modal RPC'}")
    
    try:
        if not use_http:
            # Call the GPU class directly — going through the wrapper
            # functions adds an extra Modal hop (and latency) per request.
            try:
                service = modal.Cls.from_name("speech-to-speech", "SpeechToSpeechService")()
            except modal.exception.NotFoundError:
                print("❌ Error: App not deployed. Run 'modal deploy main.py' first.")
                sys.exit(1)
    
    if not use_http:
        print("✅ Connected to Modal services.")
    print("   Press Ctrl+C to exit and see session summary.\n")
    
    recorder = AudioRecorder()
    session = SessionMetrics()
    player = StreamingAudioPlayer()
    
    while True:
        try:
            # 1. Record
            t_record_start = time.time()
            mic_audio = recorder.record_until_silence()
            record_time = time.time() - t_record_start
            
            if mic_audio is None:
                break
            
            if len(mic_audio) == 0:
                continue

            # Speech check directly on raw PCM — no WAV wrapping overhead
            if not has_speech_pcm(mic_audio, SAMPLE_RATE):
                print("🔇 No speech detected — skipping")
                continue

            # For streaming raw path: send raw PCM bytes directly (no WAV container)
            if args.streaming and not args.legacy_compression:
                payload_bytes = mic_audio.tobytes()
            else:
                # Legacy/batch path: wrap in WAV
                wav_buffer = io.BytesIO()
                wavfile.write(wav_buffer, SAMPLE_RATE, mic_audio)
                wav_bytes = wav_buffer.getvalue()
                payload_bytes = wav_bytes
                if not use_http and args.legacy_compression:
                    print(f"📦 Original WAV: {len(wav_bytes)} bytes")
                    compressed_bytes = compress_wav_to_mp3(wav_bytes)
                    print(f"📦 Compressed MP3: {len(compressed_bytes)} bytes")
                    compression_ratio = get_compression_ratio(len(wav_bytes), len(compressed_bytes))
                    print(f"📦 Compression ratio: {compression_ratio:.1f}x")
                    payload_bytes = compressed_bytes
            
            # 2. Process through pipeline (ASR -> LLM -> TTS)
            t0 = time.time()
            
            if args.streaming:
                # STREAMING MODE: Play audio chunks as they arrive
                print("🚀 Processing (streaming)...")
                
                transcription = ""
                response = ""
                metrics = {}
                first_audio_received = None
                audio_chunks_played = 0
                if use_http:
                    stream_url = args.http_stream_url or args.http_url
                    headers = {
                        "Content-Type": "application/octet-stream",
                        # Streaming raw mode sends unframed PCM; legacy mode sends WAV
                        "x-audio-format": "wav" if args.legacy_compression else "pcm",
                        "x-sample-rate": str(SAMPLE_RATE),
                        "x-channels": "1",
                        "x-sample-width": "2",
                    }
                    http_buffer = b""
                    stream_done = False
                    with requests.post(stream_url, data=payload_bytes, headers=headers, stream=True) as resp:
                        if resp.status_code != 200:
                            print(f"❌ HTTP error: {resp.status_code} {resp.text[:200]}")
                            continue
                        for raw in resp.iter_content(chunk_size=4096):
                            if raw:
                                http_buffer += raw
                            frames, http_buffer, frame_done = parse_frames(http_buffer)
                            if frame_done:
                                stream_done = True
                            for frame_type, data in frames:
                                if frame_type == "audio":
                                    if first_audio_received is None:
                                        first_audio_received = time.time() - t0
                                        print(f"   ⚡ First audio at {first_audio_received:.2f}s")
                                    player.add_chunk(data)
                                    audio_chunks_played += 1
                                else:
                                    try:
                                        meta = json.loads(data.decode("utf-8"))
                                    except Exception:
                                        continue
                                    meta_type = meta.get("type", "")
                                    if meta_type == "transcription":
                                        transcription = meta.get("transcription", "")
                                        print(f"\n📝 You said: \"{transcription}\"")
                                    elif meta_type == "text":
                                        response += meta.get("text", "")
                                    elif meta_type == "done":
                                        response = meta.get("response", "") or response
                                        metrics = meta.get("metrics", {})
                                        stream_done = True
                                    elif meta_type == "error":
                                        print(f"❌ Error: {meta.get('error', 'Unknown')}")
                                        stream_done = True
                            if stream_done:
                                break
                    player.wait_for_completion()
                else:
                    stream_kwargs = (
                        {"raw_input": True, "compress_output": False, "raw_pcm_output": True}
                        if not args.legacy_compression
                        else {}
                    )
                    for chunk in service.process_streaming.remote_gen(payload_bytes, **stream_kwargs):
                        chunk_type = chunk.get("type", "")
                        if chunk_type == "transcription":
                            transcription = chunk.get("transcription", "")
                            print(f"\n📝 You said: \"{transcription}\"")
                        elif chunk_type == "audio":
                            if first_audio_received is None:
                                first_audio_received = time.time() - t0
                                print(f"   ⚡ First audio at {first_audio_received:.2f}s")
                            chunk_audio = chunk.get("audio", b"")
                            text = chunk.get("text", "")
                            sr = chunk.get("sample_rate", 24000)
                            is_pcm = chunk.get("pcm", False)
                            if is_pcm:
                                # Fast path: raw PCM — no WAV parse overhead
                                print(f"   🔊 Queued PCM: \"{text[:40]}...\"")
                                player.add_chunk_pcm(chunk_audio, sample_rate=sr)
                            else:
                                # Legacy path: WAV-wrapped audio
                                if chunk.get("compressed", False):
                                    chunk_audio = decompress_mp3_to_wav(chunk_audio)
                                print(f"   🔊 Queued: \"{text[:40]}...\"")
                                player.add_chunk(chunk_audio)
                            audio_chunks_played += 1
                        elif chunk_type == "done":
                            response = chunk.get("response", "")
                            metrics = chunk.get("metrics", {})
                            player.wait_for_completion()
                            print(f"\n💬 Full response: \"{response}\"")
                        elif chunk_type == "error":
                            print(f"❌ Error: {chunk.get('error', 'Unknown')}")
                
                network_time = time.time() - t0
                
                if metrics:
                    # Add first_audio_time to metrics for display
                    metrics["first_audio_time"] = first_audio_received
                    print_metrics(metrics, network_time, record_time, None)
                    session.add_call(metrics, network_time, record_time)
                    
            else:
                print("🚀 Processing...")
                if use_http:
                    headers = {
                        "Content-Type": "application/octet-stream",
                        "x-audio-format": "wav",
                        "x-sample-rate": str(SAMPLE_RATE),
                        "x-channels": "1",
                        "x-sample-width": "2",
                    }
                    resp = requests.post(args.http_url, data=payload_bytes, headers=headers)
                    network_time = time.time() - t0
                    if resp.status_code != 200:
                        print(f"❌ HTTP error: {resp.status_code} {resp.text[:200]}")
                        continue
                    audio_response = resp.content
                    print(f"✅ Response received in {network_time:.2f}s")
                    play_audio(audio_response)
                else:
                    process_kwargs = (
                        {"raw_input": True, "compress_output": False}
                        if not args.legacy_compression
                        else {}
                    )
                    result = service.process.remote(payload_bytes, **process_kwargs)
                    network_time = time.time() - t0
                    if isinstance(result, dict):
                        audio_response = result.get("audio", b"")
                        metrics = result.get("metrics", {})
                        models = result.get("models", {})
                        transcription = result.get("transcription", "")
                        response = result.get("response", "")
                        print(f"\n📝 You said: \"{transcription}\"")
                        print(f"💬 Response: \"{response}\"")
                        print_metrics(metrics, network_time, record_time, models)
                        session.add_call(metrics, network_time, record_time)
                    else:
                        audio_response = result
                        print(f"✅ Response received in {network_time:.2f}s")
                    if isinstance(result, dict) and result.get("compressed", False):
                        audio_response = decompress_mp3_to_wav(audio_response)
                    play_audio(audio_response)
            
        except KeyboardInterrupt:
            print("\n👋 Exiting...")
            session.print_summary()
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
