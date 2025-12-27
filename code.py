import numpy as np
import scipy.io.wavfile as wav
import os
import threading
import time
import re
import string
from dataclasses import dataclass, field

try:
    from deepgram import DeepgramClient, LiveOptions
    try:
        from deepgram.clients.live.v1 import LiveTranscriptionEvents
    except ImportError:
        class LiveTranscriptionEvents:
            Transcript = "Results"
            Error = "Error"
            Close = "Close"
    DEEPGRAM_AVAILABLE = True
except ImportError:
    DEEPGRAM_AVAILABLE = False

@dataclass
class SttState:
    transcript_final: str = "" 
    transcript_live: str = ""  
    lock: threading.Lock = field(default_factory=threading.Lock)

    def get_stable_text(self):
        with self.lock:
            return self.transcript_final.strip()

    def get_full_text(self):
        with self.lock:
            return (self.transcript_final + " " + self.transcript_live).strip()

class VoicemailDropper:
    def __init__(self):
        self.CHUNK_MS = 50       
        self.BEEP_FREQ = (750, 1600) 
        self.SILENCE_THRESH = 0.02      
        self.BEEP_ON_FRAMES = 4      
        self.BEEP_OFF_FRAMES = 3     
        self.BEEP_ENERGY_RATIO = 0.5 

        self.WAIT_GREEN = 0.6    
        self.WAIT_YELLOW = 1.2   
        self.WAIT_RED = 1.8      
        self.MAX_SNIPER = 8.0    
        self.MIN_CALL_TIME = 1.0 

        self.KB_SNIPER_RAW = ["after the beep", "when you hear the beep", "at the sound of the beep", "start recording"]     
        self.RE_SNIPER = [re.compile(r'\b' + re.escape(p) + r'\b', re.IGNORECASE) for p in self.KB_SNIPER_RAW]

        self.GREEN_PHRASES = [
            "bye", "goodbye", "hang up", "hangup", "hung up", 
            "hang up now", "talk soon", "leave a message"
        ]

        self.KB_CONNECTORS = {"and", "but", "so", "however", "although", "because", "if", "or", "then"}

        self.stt_state = SttState()
        self.sniper_triggered = False 
        self.api_key = os.getenv("DEEPGRAM_API_KEY")
        self.use_deepgram = (DEEPGRAM_AVAILABLE and self.api_key is not None)

    def normalize(self, data):
        data = data.astype(np.float32)
        m = np.max(np.abs(data))
        if m > 0: data /= m
        return data

    def detect_beep_spectral(self, chunk, rate):
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        if rms < 0.01:   
            return False

        n = len(chunk)
        windowed = chunk * np.hanning(n)
        spec = np.fft.rfft(windowed)
        freqs = np.fft.rfftfreq(n, 1.0 / rate)
        power = (np.abs(spec) ** 2)

        f_lo, f_hi = self.BEEP_FREQ  
        band_mask = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(band_mask):
            return False

        band_power = power[band_mask]
        band_freqs = freqs[band_mask]

        k = int(np.argmax(band_power))
        
        lo = max(0, k - 1)
        hi = min(len(band_power), k + 2)
        peak_power = float(np.sum(band_power[lo:hi]))

        total_band = float(np.sum(band_power)) + 1e-12
        rest_band = total_band - peak_power + 1e-12

        dominance = peak_power / total_band         
        snr_like  = peak_power / rest_band          
        mean_band = total_band / len(band_power)
        crest     = peak_power / (mean_band + 1e-12)

        return (dominance > 0.35) and (snr_like > 6.0) and (crest > 12.0)

    def detect_silence(self, chunk):
        return np.sqrt(np.mean(chunk**2)) < self.SILENCE_THRESH
    
    def to_int16(self, raw):
        if np.issubdtype(raw.dtype, np.floating):
            x = np.clip(raw, -1.0, 1.0)
            return (x * 32767.0).astype(np.int16)

        if raw.dtype == np.int16:
            return raw

        if np.issubdtype(raw.dtype, np.signedinteger):
            maxv = np.iinfo(raw.dtype).max
            x = raw.astype(np.float32) / float(maxv)
            x = np.clip(x, -1.0, 1.0)
            return (x * 32767.0).astype(np.int16)

        if raw.dtype == np.uint8:
            x = (raw.astype(np.float32) - 128.0) / 128.0
            x = np.clip(x, -1.0, 1.0)
            return (x * 32767.0).astype(np.int16)

        x = raw.astype(np.float32)
        x /= (np.max(np.abs(x)) + 1e-9)
        return (x * 32767.0).astype(np.int16)

    def check_sniper_latch(self, full_text):
        if self.sniper_triggered: return True
        if not full_text: return False
        for pattern in self.RE_SNIPER:
            if pattern.search(full_text):
                self.sniper_triggered = True
                return True
        return False

    def get_traffic_light_limit(self, text_for_intent):
        if not text_for_intent:
            return self.WAIT_YELLOW

        words = [w.strip(string.punctuation).lower() for w in text_for_intent.split()]
        words = [w for w in words if w]
        if not words:
            return self.WAIT_YELLOW

        if words[-1] in self.KB_CONNECTORS:
            return self.WAIT_RED

        tail4 = words[-4:]
        tail_text = " ".join(tail4)

        if any(tail_text.endswith(p) for p in self.GREEN_PHRASES):
            return self.WAIT_GREEN

        return self.WAIT_YELLOW

    def process_file(self, filepath):
        if not os.path.exists(filepath): return

        rate, raw = wav.read(filepath)
        if len(raw.shape) > 1: raw = raw.mean(axis=1) 
        data_float = self.normalize(raw)
        data_int16 = self.to_int16(raw)
        
        self.stt_state.transcript_final = ""
        self.stt_state.transcript_live = ""
        self.sniper_triggered = False 
        
        if self.use_deepgram:
            self._process_deepgram(rate, data_float, data_int16)
        else:
            print("❌ Deepgram not available and Fallback removed.")

    def _process_deepgram(self, rate, data_float, data_int16):
        client = DeepgramClient(api_key=self.api_key)
        try:
            dg_connection = client.listen.websocket.v("1")
        except AttributeError:
            dg_connection = client.listen.live.v("1")

        def on_message(*args, **kwargs):
            result = kwargs.get("result") or (args[0] if args else None)
            if result is None:
                return

            try:
                if isinstance(result, dict):
                    ch = result.get("channel") or {}
                    alts = ch.get("alternatives") or []
                    if not alts: return
                    text = (alts[0].get("transcript") or "").strip()
                    is_final = bool(result.get("is_final", False))
                else:
                    ch = getattr(result, "channel", None)
                    alts = getattr(ch, "alternatives", None) if ch else None
                    if not alts: return
                    alt0 = alts[0]
                    text = (getattr(alt0, "transcript", "") or "").strip()
                    is_final = bool(getattr(result, "is_final", False))

                if not text:
                    return

                for pattern in self.RE_SNIPER:
                    if pattern.search(text):
                        self.sniper_triggered = True
                        break

                with self.stt_state.lock:
                    if is_final:
                        self.stt_state.transcript_final += (" " + text)
                        self.stt_state.transcript_live = ""
                    else:
                        self.stt_state.transcript_live = text

            except Exception as e:
                if not hasattr(self, "_dg_err_printed"):
                    self._dg_err_printed = True
                    print("DEBUG Deepgram callback error:", repr(e))

        try:
            dg_connection.on(LiveTranscriptionEvents.Transcript)(on_message)
        except TypeError:
            dg_connection.on(LiveTranscriptionEvents.Transcript, on_message)

        try:
            dg_connection.on(LiveTranscriptionEvents.Error)(lambda *a, **k: print("DG ERROR:", a, k))
            dg_connection.on(LiveTranscriptionEvents.Close)(lambda *a, **k: print("DG CLOSE:", a, k))
        except Exception:
            pass

        options = LiveOptions(
            model="nova-2",
            language="en-US",
            encoding="linear16",
            channels=1,
            sample_rate=rate,
            interim_results=True,
            vad_events=True,
            utterance_end_ms="1000",
        )

        try:
            ok = dg_connection.start(options=options)
        except TypeError:
            ok = dg_connection.start(options)

        if ok is False:
            print("❌ Deepgram connection failed.")
            return

        try:
            self._run_loop(rate, data_float, data_int16, dg_connection.send)
        finally:
            dg_connection.finish()

    def _run_loop(self, rate, data_float, data_int16, send_fn):
        chunk_size = int(rate * (self.CHUNK_MS / 1000))
        cursor = 0
        current_time = 0.0

        beep_on = 0
        beep_off = 0
        in_beep = False
        heard_speech = False

        silence_start = None
        current_wait_limit = self.WAIT_YELLOW  

        while cursor < len(data_float):
            chunk_f = data_float[cursor:cursor + chunk_size]
            chunk_i = data_int16[cursor:cursor + chunk_size]
            if len(chunk_f) < chunk_size:
                break

            try:
                send_fn(chunk_i.tobytes())
            except Exception:
                pass

            full_text = self.stt_state.get_full_text()    
            is_sniper = self.check_sniper_latch(full_text)
            suggested_limit = self.get_traffic_light_limit(full_text)

            if self.detect_beep_spectral(chunk_f, rate):
                beep_on += 1
                beep_off = 0
            else:
                beep_on = 0
                beep_off += (1 if in_beep else 0)

            if not in_beep and beep_on >= self.BEEP_ON_FRAMES:
                print(f"   🚨 Beep Started @ {current_time:.2f}s")
                in_beep = True
                silence_start = None
            elif in_beep and beep_off >= self.BEEP_OFF_FRAMES:
                print(f"   ✅ DROP (Beep End) @ {current_time:.2f}s")
                return

            if is_sniper and current_time > self.MAX_SNIPER:
                print("   ❌ DROP (Sniper Timeout)")
                return

            if not in_beep and not is_sniper:
                is_silent = self.detect_silence(chunk_f)

                if not is_silent:
                    heard_speech = True
                    silence_start = None
                    current_wait_limit = self.WAIT_YELLOW

                elif heard_speech and current_time > self.MIN_CALL_TIME:
                    if silence_start is None:
                        silence_start = current_time
                        current_wait_limit = suggested_limit  

                    if suggested_limit == self.WAIT_RED:
                        current_wait_limit = self.WAIT_RED
                    elif suggested_limit == self.WAIT_GREEN:
                        current_wait_limit = self.WAIT_GREEN

                    duration = current_time - silence_start
                    if duration >= current_wait_limit:
                        lbl = "RED" if current_wait_limit == self.WAIT_RED else (
                            "GREEN" if current_wait_limit == self.WAIT_GREEN else "YELLOW"
                        )
                        print(f"   ✅ DROP (Silence {current_wait_limit}s) @ {current_time:.2f}s | Intent: {lbl}")
                        return

            cursor += chunk_size
            current_time += (self.CHUNK_MS / 1000)
            time.sleep(self.CHUNK_MS / 1000)

        print(f"   ✅ DROP (EOF) @ {current_time:.2f}s | Intent: YELLOW")

if __name__ == "__main__":
    engine = VoicemailDropper()
    audio_dir = "audio_files"
    if os.path.exists(audio_dir):
        for f in os.listdir(audio_dir):
            if f.endswith('.wav'): engine.process_file(os.path.join(audio_dir, f))
    else:
        print("Please create 'audio_files' folder.")