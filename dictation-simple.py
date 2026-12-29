#!/usr/bin/env python3.14
"""
KI-Diktierung (Audio-Aufnahme ohne Transkription)
Wird per Hotkey-Daemon getriggert
"""

import os
import re
import sys
import json
import mmap
import hashlib
import time
import uuid
import socket
import subprocess
import threading
from datetime import datetime
from pathlib import Path


def _ensure_cuda_libs():
    """Macht die per pip installierten NVIDIA-Bibliotheken fuer CTranslate2 auffindbar.

    libcudnn/libcublas liegen in den pip-Paketen (nvidia-cudnn-cu12 usw.) und damit
    ausserhalb des ldconfig-Pfads. Der dynamische Linker liest LD_LIBRARY_PATH nur
    beim Prozessstart, deshalb wird der Pfad gesetzt und der Prozess einmalig ersetzt.
    Ohne das faellt CTranslate2 auf die CPU zurueck.
    """
    if os.environ.get("DICTATION_CUDA_PATH_SET"):
        return

    import site

    bases = list(site.getsitepackages())
    user_site = site.getusersitepackages()
    if user_site not in bases:
        bases.append(user_site)

    lib_dirs = []
    for base in bases:
        for package in ("cudnn", "cublas", "cuda_runtime"):
            lib_dir = os.path.join(base, "nvidia", package, "lib")
            if os.path.isdir(lib_dir) and lib_dir not in lib_dirs:
                lib_dirs.append(lib_dir)

    os.environ["DICTATION_CUDA_PATH_SET"] = "1"
    if not lib_dirs:
        return

    existing = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
        lib_dirs + ([existing] if existing else [])
    )
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.execv(sys.executable, [sys.executable] + sys.argv)


_ensure_cuda_libs()

import sounddevice as sd
import numpy as np

# ─── Transkription: Cohere Transcribe, KEIN Whisper ──────────────────────────
#
# Whisper ist hier ausdruecklich nicht gewuenscht;
# `faster_whisper` wird nicht mehr importiert und es gibt bewusst keine
# Whisper-Rueckfallebene. Wenn Cohere nicht laedt, soll das auffallen und nicht
# stillschweigend durch Whisper ersetzt werden.
#
# Modell: cohere-transcribe-03-2026, ein 2B-Modell mit conformer-basiertem
# Encoder-Decoder, Audio rein und Text raus, 14 Sprachen inklusive Deutsch.
# Es liegt vollstaendig lokal, der Ordner enthaelt `model.safetensors` (3,9 G)
# und den eigenen Modellcode (modeling_cohere_asr.py und drei weitere).
#
# WARUM trust_remote_code NOETIG IST: transformers 4.57.1 kennt die Klasse
# `CohereAsrForConditionalGeneration` noch nicht eingebaut (geprueft:
# hasattr(transformers, ...) == False). Das Modell bringt sie per `auto_map`
# selbst mit, und die wird beim Laden ausgefuehrt. Der Code wurde vor der
# Umstellung durchgesehen: nur librosa/numpy/soundfile/torch, keine Netz-,
# Prozess- oder Dateizugriffe ausser dem Vokabular-Speichern des Tokenizers.
# Wird der Ordner je ersetzt, gehoert diese Durchsicht wiederholt.
#
# `librosa` ist eine Abhaengigkeit des Modellcodes und wurde dafuer nachgezogen
# (--user, Version 1.0.0). Ohne sie schlaegt bereits der Import fehl.
#
# bfloat16 UND NICHT float16 - das ist der entscheidende Punkt. Der Modellcode
# maskiert Aufmerksamkeitswerte mit hart kodierten -1e9
# (modeling_cohere_asr.py, Zeilen 326, 839, 850). float16 reicht nur bis
# +-65504, eine Milliarde passt dort nicht hinein, und das Laden gelingt noch,
# die Transkription scheitert dann aber mit
#   "value cannot be converted to type c10::Half without overflow"
# Genau in diese Falle laeuft auch das offizielle Beispiel im Modell-Steckbrief.
# bfloat16 hat denselben Wertebereich wie float32 (bis ~3,4e38) bei halber
# Genauigkeit der Mantisse, damit passt -1e9 und der Speicherbedarf bleibt bei
# rund 4 G. GPUs ab Ampere (Compute Capability 8.0) rechnen bfloat16 in Hardware.
#
# float32 auf der GPU ist auf 8-G-Karten KEINE Option: 2B Parameter waeren
# rund 8 G. Die CPU-Ebene ist nur eine Notloesung, auf ihr ist das
# Modell sehr langsam - aber immer noch besser als keine Diktierfunktion.
#
# Ablage unter ~/.local/share statt ~/.cache: ~/.cache gilt als wegwerfbar und
# wurde am 11.12.2026 komplett geleert - das Modell war damit weg und die
# Diktierung tot. Neu laden ohne HF-Token: siehe README, Abschnitt Modell.
COHERE_MODEL_PATH = str(Path.home() / ".local" / "share" / "cohere-transcribe")
TRANSCRIBE_LANGUAGE = "de"

# Schlusspunkt bei Kurzem weglassen. Das Modell setzt hinter alles einen Punkt,
# auch hinter ein einzelnes Stichwort - das wird dann mitten in ein Suchfeld oder
# eine Liste eingefuegt. Der Modell-Schalter <|nopnc|> taugt dafuer nicht: er
# nimmt ALLE Satzzeichen weg, auch Kommas und Punkte in ganzen Saetzen.
KURZ_MAX_WOERTER = 5        # bis hierhin gilt eine einzelne Phrase als kurz
LISTE_MAX_WOERTER = 3       # Stichwortliste: jedes Komma-Glied hoechstens so lang
# Endet der Text auf eine Abkuerzung, gehoert der Punkt zu ihr und bleibt.
ABKUERZUNGEN = {"usw", "etc", "bzw", "ca", "evtl", "ggf", "inkl", "zzgl", "nr", "dr", "str", "vgl", "z.b", "u.a", "d.h"}
# Stuecke je GPU-Durchlauf. transcribe() zerlegt in <=35-s-Stuecke; 300 s sind
# also bis zu 9 Stuecke. Der Vorgabewert des Modells (128) wuerde alle auf
# einmal rechnen - neben den 3,7 G Gewichten bleibt auf einer 8-G-Karte dafuer zu wenig.
TRANSCRIBE_BATCH_SIZE = 4
MODEL_CANDIDATES = [
    ("cuda", "bfloat16"),
    ("cpu", "float32"),
]
# Die CPU-Ebene braucht rund 8 G Arbeitsspeicher und rechnet minutenlang. Ist
# die GPU nur voruebergehend belegt, kann sie ein System mit knappem RAM per
# vollem Swap zum Stehen bringen. Deshalb: bei GPU-Speichermangel NIE auf die CPU
# ausweichen (beim naechsten Diktat wird die GPU erneut versucht), und die
# CPU-Ebene nur nehmen, wenn so viel Speicher wirklich frei ist.
CPU_FALLBACK_MIN_AVAILABLE_GB = 12

# Konfiguration
SAMPLE_RATE = 16000
MAX_RECORDING_TIME = 300  # 5 Minuten Maximum
PAUSE_THRESHOLD = 5.0  # Automatischer Stopp nach 5 Sekunden Pause
SILENCE_THRESHOLD = 0.02  # Obergrenze fuer die Stille-Schwelle (laute Mikrofone)

# Pegel-Aufbereitung. Manche internen Laptop-Mikrofone (DMIC) liefern einen
# konstanten Gleichspannungsanteil (gemessen ca. -0.23) und einen sehr leisen Nutzpegel. Ohne
# DC-Abzug misst jede Pegelmessung nur den Offset, und ohne Normalisierung
# bekommt das Modell ein Signal um -50 dBFS.
NOISE_CALIBRATION_TIME = 0.5  # Sekunden zur Messung des Grundrauschens
SILENCE_FACTOR = 3.0  # Stille = unterhalb des X-fachen Grundrauschens
SILENCE_FLOOR = 0.002  # Untergrenze, damit leise Mikros nicht endlos laufen
TARGET_PEAK = 0.8  # Ziel-Aussteuerung vor der Transkription
MIN_SIGNAL_LEVEL = 1e-4  # Darunter gilt die Aufnahme als leer
SETTLE_TIME = 0.3  # Einschwing-Transiente des DMIC am Anfang verwerfen
LEVEL_PERCENTILE = 99.5  # Bezugsgroesse fuer die Aussteuerung (statt Peak)
MAX_GAIN = 150.0  # Deckel, damit Stille nicht zu erfundenem Text wird

STATE_FILE = f"/tmp/dictation-state-{os.getenv('USER')}"
OSD_FILE = f"/tmp/dictation-osd-{os.getenv('USER')}"

# ─── Live-Pegel fuer das Overlay ─────────────────────────────────────────────
#
# Das Overlay zeigt, was wirklich am Mikrofon ankommt, statt einer
# Sinus-Schleife. Der Audio-Callback schreibt dafuer Pegel, Spektrum und ein
# Stueck Wellenform in eine kleine Datei im tmpfs, die beide Seiten per mmap
# teilen. Eine Pipe kaeme nicht in Frage: liest das Overlay nicht schnell genug,
# laeuft sie voll und blockiert den Audio-Callback - und damit die Aufnahme.
# mmap blockiert nie; ein halb geschriebener Frame faellt bei 60 fps nicht auf.
#
# Aufbau (float32): [0] Zaehler, [1] Phase, [2] Pegel, [3] Stille-Schwelle,
# [4] Anteil der Stille bis zum Auto-Stopp (0..1), [5] Sekunden seit Start,
# [6] Anzahl Baender, [7] Anzahl Wellenpunkte, danach Baender, danach Welle.
# Das Overlay liest [6] und [7] und braucht die Groessen deshalb nicht zu kennen.
LIVE_FILE = os.path.join(
    os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}", "ai-dictation-live.f32"
)
LIVE_HEADER = 8
LIVE_FFT = 1024  # 64 ms bei 16 kHz, 15,6 Hz je Bin
LIVE_BANDS = 28  # logarithmisch 120 Hz..7,6 kHz, im Overlay gespiegelt
LIVE_BAND_MIN_HZ = 120.0
LIVE_BAND_MAX_HZ = 7600.0
LIVE_WAVE = 256  # die letzten LIVE_FFT Samples, je 4 zu einem Spitzenwert verdichtet
PHASE_KALIBRIEREN = 0
PHASE_AUFNAHME = 1
PHASE_VERARBEITEN = 2

# ─── Transkriptions-Dienst fuer andere lokale Programme ──────────────────────
#
# Das Modell belegt rund 4,7 G VRAM und bleibt nach dem ersten Diktat geladen.
# Eine zweite Kopie in einem anderen Programm passt nicht auf eine 8-G-Karte.
# Deshalb bietet der Daemon das bereits geladene Modell ueber einen Unix-Socket
# an: der Client legt Audio als float32-Rohdatei (16 kHz, mono) ab und schickt
# die Abschnitte, der Daemon transkribiert sie stapelweise.
#
# Diktieren hat Vorrang: zwischen zwei Stapeln wird geprueft, ob ein Diktat auf
# das Modell wartet - es wartet also hoechstens einen Stapel lang (~1-2 s GPU).
# Auf der CPU werden fremde Auftraege abgelehnt: dort waere ein Video minuten-
# bis stundenlang und mit ~8 G RAM beschaeftigt (siehe CPU_FALLBACK_...).
ASR_SOCKET = os.path.join(
    os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}", "ai-dictation-asr.sock"
)
ASR_SERVICE_BATCH = 4
# Ein Spielstarter legt diese Marke mit seiner PID an, solange das Spiel den
# Grafikspeicher braucht (GTA VI ueber larp, 07.12.2026: Modell 4,7 G + Spielwelt
# passen nicht auf die 8-G-Karte, das Spiel fror mit 14 s je Bild ein). Dann
# bleibt das Modell nur fuer die Dauer eines Auftrags geladen (~5 s Laden je Diktat).
GPU_SPIEL_MARKE = os.path.join(
    os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}", "gpu-fuer-spiel"
)
asr_lock = threading.Lock()          # schuetzt asr_model/asr_processor
diktat_wartet = threading.Event()    # gesetzt, solange ein Diktat aufs Modell wartet

# Globale Variablen
recording = False
stop_recording_flag = False
last_trigger_time = 0
overlay_process = None
asr_model = None
asr_processor = None


def play_sound(sound_type="start"):
    """Spielt Systemsound ab."""
    sounds = {
        "start": "/usr/share/sounds/freedesktop/stereo/service-login.oga",
        "stop": "/usr/share/sounds/freedesktop/stereo/service-logout.oga",
        "success": "/usr/share/sounds/freedesktop/stereo/audio-volume-change.oga",  # Sehr sanft
        "error": "/usr/share/sounds/freedesktop/stereo/dialog-error.oga"
    }
    sound_file = sounds.get(sound_type, sounds["start"])

    try:
        # Spiele Sound im Hintergrund ohne Shell
        # Start-Sound schneller abspielen (1.5x Geschwindigkeit)
        if sound_type == "start":
            subprocess.Popen(
                ["paplay", "--rate=24000", sound_file],  # 16000 * 1.5 = 24000
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
        elif sound_type == "success":
            # Success-Sound sehr leise abspielen (50% Volumen)
            subprocess.Popen(
                ["paplay", "--volume=32768", sound_file],  # 50% von 65536
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
        else:
            subprocess.Popen(
                ["paplay", sound_file],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
    except Exception as e:
        print(f"[DEBUG] Sound-Fehler ({sound_type}): {e}")


class LivePegel:
    """Schreibt Pegel, Spektrum und Wellenform fuer das Overlay (siehe LIVE_FILE).

    einspeisen() laeuft im Audio-Callback und darf dort nie werfen - eine
    Exception im Callback beendet den Stream und damit die Aufnahme.
    """

    def __init__(self):
        self._mm = None
        self.werte = None
        self._ring = np.zeros(LIVE_FFT, dtype=np.float32)
        self._fenster = np.hanning(LIVE_FFT).astype(np.float32)
        self._start = 0.0

        # Bandgrenzen als Bin-Indizes, streng steigend: unten waeren zwei
        # Baender sonst schmaler als ein Bin und zeigten denselben Wert.
        bin_hz = SAMPLE_RATE / LIVE_FFT
        grenzen = np.geomspace(LIVE_BAND_MIN_HZ, LIVE_BAND_MAX_HZ, LIVE_BANDS + 1) / bin_hz
        grenzen = np.round(grenzen).astype(int)
        for i in range(1, len(grenzen)):
            grenzen[i] = max(grenzen[i], grenzen[i - 1] + 1)
        self._grenzen = grenzen
        self._breiten = np.diff(grenzen).astype(np.float32)

    def oeffnen(self):
        """Legt den Puffer an. Ist er schon offen, beginnt nur die Zeit neu."""
        if self.werte is None:
            groesse = (LIVE_HEADER + LIVE_BANDS + LIVE_WAVE) * 4
            fd = os.open(LIVE_FILE, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.ftruncate(fd, groesse)
                self._mm = mmap.mmap(fd, groesse)
            finally:
                os.close(fd)
            self.werte = np.frombuffer(self._mm, dtype=np.float32)
            self.werte[6] = LIVE_BANDS
            self.werte[7] = LIVE_WAVE
        self._ring[:] = 0.0
        self._start = time.monotonic()
        self.phase(PHASE_KALIBRIEREN)

    def phase(self, phase):
        werte = self.werte
        if werte is not None:
            werte[1] = phase
            werte[0] += 1

    def einspeisen(self, block, pegel, stille_anteil, schwelle):
        werte = self.werte
        if werte is None:
            return
        try:
            n = len(block)
            if n >= LIVE_FFT:
                self._ring[:] = block[-LIVE_FFT:]
            else:
                self._ring[:-n] = self._ring[n:]
                self._ring[-n:] = block

            ring = self._ring - self._ring.mean()
            leistung = np.abs(np.fft.rfft(ring * self._fenster)) ** 2
            g = self._grenzen
            baender = np.sqrt(np.add.reduceat(leistung[:g[-1]], g[:-1]) / self._breiten)

            # Je 4 Samples der vorzeichenbehaftete Spitzenwert: dichter als jedes
            # vierte Sample und ohne dass Spitzen durchs Raster fallen.
            gruppen = ring.reshape(LIVE_WAVE, -1)
            welle = gruppen[np.arange(LIVE_WAVE), np.abs(gruppen).argmax(axis=1)]

            werte[2] = pegel
            werte[3] = schwelle
            werte[4] = stille_anteil
            werte[5] = time.monotonic() - self._start
            werte[LIVE_HEADER:LIVE_HEADER + LIVE_BANDS] = baender
            werte[LIVE_HEADER + LIVE_BANDS:] = welle
            werte[0] += 1
        except Exception:
            pass

    def schliessen(self):
        mm = self._mm
        self.werte = None
        self._mm = None
        try:
            os.remove(LIVE_FILE)
        except OSError:
            pass
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                # Ein Callback haelt gerade noch eine Sicht auf den Puffer -
                # dann gibt ihn die Speicherbereinigung frei.
                pass


live_pegel = LivePegel()


def start_overlay():
    """Startet das animierte Overlay."""
    global overlay_process

    # Auch bei laufendem Overlay: neue Aufnahme heisst Zeit und Phase neu.
    try:
        live_pegel.oeffnen()
    except Exception as e:
        print(f"[DEBUG] Live-Pegel nicht verfuegbar: {e}")

    if overlay_process is not None and overlay_process.poll() is None:
        return  # Overlay läuft bereits

    try:
        script_dir = Path(__file__).parent
        overlay_script = script_dir / "animated_overlay.py"

        # Erstelle State-File BEVOR Overlay gestartet wird
        Path(STATE_FILE).touch()

        # Starte Overlay als Subprocess
        overlay_process = subprocess.Popen(
            ["python3.14", str(overlay_script)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        print("[DEBUG] Overlay gestartet")
    except Exception as e:
        print(f"[DEBUG] Overlay-Fehler: {e}")


def stop_overlay():
    """Stoppt das animierte Overlay."""
    global overlay_process

    try:
        # Lösche State-File → Overlay beendet sich automatisch
        if os.path.exists(STATE_FILE):
            os.remove(STATE_FILE)

        # Warte kurz auf sauberes Beenden (das Overlay blendet ~0,25 s aus)
        if overlay_process is not None:
            try:
                overlay_process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                overlay_process.terminate()
            overlay_process = None

        live_pegel.schliessen()
        print("[DEBUG] Overlay gestoppt")
    except Exception as e:
        print(f"[DEBUG] Overlay-Stopp-Fehler: {e}")




def load_model():
    """Laedt Cohere Transcribe. Kein Whisper, auch nicht als Rueckfallebene."""
    global asr_model, asr_processor

    if asr_model is not None:
        return True

    if not os.path.isdir(COHERE_MODEL_PATH):
        print(f"[FEHLER] Modellordner fehlt: {COHERE_MODEL_PATH}")
        return False

    # Erst hier importieren, nicht beim Start des Daemons: transformers und torch
    # brauchen mehrere Sekunden und belegen Speicher. Der Daemon soll auf den
    # Hotkey reagieren koennen, bevor je transkribiert wurde.
    try:
        import torch
        from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
    except Exception as e:
        print(f"[FEHLER] transformers/torch nicht nutzbar: {e}")
        return False

    for device, dtype_name in MODEL_CANDIDATES:
        if device == "cuda" and not torch.cuda.is_available():
            print("[WARN] CUDA nicht verfuegbar, ueberspringe GPU")
            continue
        if device == "cpu":
            available_gb = mem_available_gb()
            if available_gb < CPU_FALLBACK_MIN_AVAILABLE_GB:
                print(
                    f"[FEHLER] CPU-Ebene uebersprungen: nur {available_gb:.1f} G frei, "
                    f"noetig {CPU_FALLBACK_MIN_AVAILABLE_GB} G"
                )
                continue
        try:
            print(f"[INFO] Lade Cohere Transcribe ({device}, {dtype_name})...")
            if asr_processor is None:
                asr_processor = AutoProcessor.from_pretrained(
                    COHERE_MODEL_PATH, trust_remote_code=True
                )
            modell = AutoModelForSpeechSeq2Seq.from_pretrained(
                COHERE_MODEL_PATH,
                trust_remote_code=True,
                dtype=getattr(torch, dtype_name),
            )
            asr_model = modell.to(device).eval()
            print(f"[INFO] Cohere Transcribe geladen ({device}, {dtype_name})")
            return True
        except Exception as e:
            print(f"[WARN] Cohere auf {device} nicht nutzbar: {e}")
            # Halb geladene Gewichte auf der GPU wieder freigeben, sonst steht
            # der VRAM dem naechsten Versuch nicht zur Verfuegung.
            asr_model = None
            if device == "cuda":
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                # Volle GPU ist ein voruebergehender Zustand (anderer Prozess
                # haelt VRAM) - kein Grund, den Rechner mit der CPU-Ebene zu
                # ersticken. Abbrechen, beim naechsten Diktat neu versuchen.
                if isinstance(e, torch.cuda.OutOfMemoryError):
                    print("[FEHLER] GPU-Speicher belegt - keine CPU-Ebene, naechstes Diktat versucht es erneut")
                    show_notification("Diktierung: Grafikspeicher belegt", urgency="critical")
                    return False

    print("[FEHLER] Konnte Cohere Transcribe nicht laden")
    # Sonst sieht der Nutzer nur das Overlay und nie einen Text (14.11.2026:
    # NVIDIA-Kernelmodul und -Bibliotheken nach Update verschieden, CUDA tot).
    show_notification("Diktierung: Modell nicht ladbar - GPU/Treiber pruefen (nvidia-smi)", timeout=5000, urgency="critical", icon="dialog-error")
    return False


def mem_available_gb():
    """Freier Speicher in G: MemAvailable, gedeckelt durch MemoryHigh der eigenen cgroup.

    Am 14.11.2026 meldete /proc/meminfo 15 G frei, der Dienst stand aber unter
    MemoryHigh=5G (50-memory.conf). Die CPU-Ebene (~8 G) wurde trotzdem gestartet
    und hing gedrosselt im Swap, statt abzulehnen - die Diktierfunktion war tot.
    """
    frei = 0.0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    frei = int(line.split()[1]) / (1024 * 1024)
                    break
    except OSError:
        pass
    try:
        with open("/proc/self/cgroup") as f:
            gruppe = Path("/sys/fs/cgroup") / f.read().strip().split("::", 1)[1].lstrip("/")
        grenze = (gruppe / "memory.high").read_text().strip()
        if grenze != "max":
            belegt = int((gruppe / "memory.current").read_text())
            frei = min(frei, (int(grenze) - belegt) / 1024 ** 3)
    except (OSError, IndexError, ValueError):
        pass
    return frei


def has_default_source():
    """Prueft, ob PipeWire eine Default-Aufnahmequelle kennt."""
    try:
        result = subprocess.run(
            ["pw-metadata", "-n", "default"],
            capture_output=True, text=True, timeout=5
        )
        return "default.audio.source" in result.stdout
    except Exception as e:
        print(f"[DEBUG] Konnte Default-Quelle nicht pruefen: {e}")
        return True  # Im Zweifel weitermachen und den Stream versuchen


def recover_audio_input():
    """Repariert eine fehlende Aufnahmequelle durch WirePlumber-Neustart.

    Auf manchen AMD-Laptops (ACP-Audio) registriert sich die DMIC-Karte teils erst
    Minuten nach WirePlumber. Die HDA-Karte wird dann ohne UCM angelegt und
    verliert das Profil mit den internen Mikrofonen - es bleibt nur die leere
    Klinkenbuchse, also gar keine Default-Quelle. Ein Neustart laesst
    WirePlumber neu proben, diesmal mit vorhandener DMIC-Karte.
    """
    print("[INFO] Keine Aufnahmequelle - starte WirePlumber neu")
    try:
        subprocess.run(
            ["systemctl", "--user", "restart", "wireplumber"],
            capture_output=True, timeout=15, check=True
        )
    except Exception as e:
        print(f"[FEHLER] WirePlumber-Neustart fehlgeschlagen: {e}")
        return False

    # WirePlumber braucht einen Moment, bis die Karten neu geprobt sind
    for _ in range(20):
        time.sleep(0.5)
        if has_default_source():
            print("[INFO] Aufnahmequelle wiederhergestellt")
            return True

    print("[FEHLER] Auch nach Neustart keine Aufnahmequelle")
    return False


def open_input_stream(callback):
    """Oeffnet den Aufnahme-Stream, mit einem Reparaturversuch bei Fehlern."""
    def _open():
        return sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype='float32',
            callback=callback
        )

    if not has_default_source():
        recover_audio_input()

    try:
        return _open()
    except Exception as e:
        # Typisch: PaErrorCode -9999 / ALSA -2, wenn das 'default'-PCM die
        # Default-Quelle nicht aufloesen kann.
        print(f"[FEHLER] Mikrofon nicht verfuegbar: {e}")
        if not recover_audio_input():
            raise
        return _open()


def record_audio():
    """Nimmt Audio auf bis manuell gestoppt oder 8s Pause erkannt.

    Oeffnet den Stream in einem eigenen Hintergrund-Thread. Mit manchen
    USB-Mikrofonen kann stream.close() beim Beenden 15-20s dauern oder
    ganz haengen bleiben - PortAudio/ALSA-Teardown, keine Python-Exception,
    reproduzierbar bei praktisch jedem Stopp. Lief das synchron im Aufrufer
    (process_dictation), blieb dessen globales recording-Flag bis zum
    naechsten Dienst-Neustart auf True stehen, und der Hotkey tat nichts
    mehr ausser "Stoppe Aufnahme manuell" zu loggen. Die Aufnahme ist mit
    dem letzten Callback vollstaendig; der Thread schliesst den Stream
    danach unabhaengig weiter und blockiert niemanden mehr.
    """
    global stop_recording_flag

    audio_data = []
    total_frames = 0
    max_frames = int(MAX_RECORDING_TIME * SAMPLE_RATE)
    stop_recording_flag = False

    # Pause-Erkennung
    silence_frames = 0
    max_silence_frames = int(PAUSE_THRESHOLD * SAMPLE_RATE)
    auto_stopped = False

    # Adaptive Stille-Schwelle: das Grundrauschen wird zu Beginn gemessen,
    # statt eine feste Schwelle zu raten. Das interne DMIC liegt bei ~0.003,
    # ein USB-Mikrofon deutlich hoeher - eine feste Schwelle passt nie zu beiden.
    calibration_frames = int(NOISE_CALIBRATION_TIME * SAMPLE_RATE)
    calibration_levels = []
    silence_threshold = None

    def audio_callback(indata, frames, time_info, status):
        nonlocal total_frames, silence_frames, auto_stopped, silence_threshold

        if stop_recording_flag:
            raise sd.CallbackStop()

        audio_data.append(indata.copy())
        total_frames += frames

        # Pegel ohne Gleichspannungsanteil messen. Das DMIC liefert einen
        # konstanten Offset von ca. -0.23; ohne Abzug misst man nur den.
        block = indata[:, 0] if indata.ndim > 1 else indata
        audio_level = float(np.abs(block - block.mean()).mean())

        if total_frames < calibration_frames:
            calibration_levels.append(audio_level)
            live_pegel.einspeisen(block, audio_level, 0.0, 0.0)
            return  # Waehrend der Kalibrierung nicht auf Stille pruefen

        if silence_threshold is None:
            # 25. Perzentil ist robust gegen den Einschwing-Transienten am
            # Anfang und gegen sofort einsetzendes Sprechen.
            noise_floor = float(np.percentile(calibration_levels, 25)) if calibration_levels else 0.0
            silence_threshold = min(
                max(noise_floor * SILENCE_FACTOR, SILENCE_FLOOR),
                SILENCE_THRESHOLD
            )
            print(f"[DEBUG] Grundrauschen {noise_floor:.5f} -> Stille-Schwelle {silence_threshold:.5f}")
            live_pegel.phase(PHASE_AUFNAHME)

        if audio_level < silence_threshold:
            silence_frames += frames
        else:
            silence_frames = 0  # Reset bei Sprache

        live_pegel.einspeisen(
            block, audio_level, min(silence_frames / max_silence_frames, 1.0), silence_threshold
        )

        if silence_frames >= max_silence_frames:
            auto_stopped = True
            print(f"[DEBUG] Auto-Stopp nach {PAUSE_THRESHOLD}s Pause")
            raise sd.CallbackStop()

        if total_frames >= max_frames:
            raise sd.CallbackStop()

    capture_done = threading.Event()

    def capture_worker():
        try:
            stream = open_input_stream(audio_callback)
            stream.start()
        except Exception as e:
            print(f"[FEHLER] Aufnahme-Stream konnte nicht geoeffnet werden: {e}")
            capture_done.set()
            return

        try:
            # stream.active statt total_frames pruefen: nach CallbackStop
            # kommen keine Callbacks mehr, total_frames waechst nicht weiter
            # und die Schleife wuerde sonst endlos drehen.
            while stream.active and not stop_recording_flag:
                sd.sleep(100)
        except sd.CallbackStop:
            pass
        finally:
            # Ab hier ist audio_data vollstaendig - der Aufrufer muss nicht
            # auf den (potenziell haengenden) Stream-Abbau unten warten.
            capture_done.set()

        try:
            stream.stop()
            stream.close()
        except Exception as e:
            print(f"[DEBUG] Stream-Abbau-Fehler (ignoriert): {e}")

    threading.Thread(target=capture_worker, daemon=True).start()

    # Der Hang sitzt nicht immer beim Schliessen - manchmal haengt schon
    # open_input_stream()/stream.start() nativ, bevor der Worker ueberhaupt
    # die Polling-Schleife erreicht und stop_recording_flag das erste Mal
    # sieht. Ohne Frist wuerde recording in process_dictation() dann trotz
    # Fix auf Dauer True bleiben. Die Frist laeuft erst NACHDEM ein Stop
    # angefordert wurde, damit legitime lange Aufnahmen (bis
    # MAX_RECORDING_TIME) nicht abgeschnitten werden.
    GRACE_AFTER_STOP = 2.0
    stop_requested_at = None
    while not capture_done.is_set():
        if stop_recording_flag and stop_requested_at is None:
            stop_requested_at = time.monotonic()
        if (
            stop_requested_at is not None
            and time.monotonic() - stop_requested_at > GRACE_AFTER_STOP
        ):
            print("[FEHLER] Aufnahme-Stream reagiert nicht auf Stop - gebe auf")
            break
        capture_done.wait(timeout=0.1)

    if audio_data:
        result = np.concatenate(audio_data, axis=0).flatten()
        return result, auto_stopped
    return None, False


def prepare_audio(audio_np):
    """Entfernt den Gleichspannungsanteil und steuert das Signal aus.

    Das Modell erwartet ein um Null zentriertes Signal. Das interne DMIC liefert
    einen Offset von ca. -0.23 bei einem Nutzpegel um 0.003 - ohne Aufbereitung
    besteht die Aufnahme fast nur aus Offset.
    """
    # Die ersten Millisekunden enthalten den Einschwing-Transienten des DMIC
    # (gemessen ~15x lauter als das Nutzsignal). Er wuerde jede Aussteuerung
    # verfaelschen, deshalb faellt er weg - aber nur, wenn genug uebrig bleibt.
    settle_samples = int(SETTLE_TIME * SAMPLE_RATE)
    if len(audio_np) > settle_samples * 2:
        audio_np = audio_np[settle_samples:]

    audio_np = audio_np - audio_np.mean()

    # Hohes Perzentil statt Maximum: einzelne Ausreisser (Tastenklick,
    # Restspitzen) bestimmen sonst den Gain und druecken die Sprache weg.
    level = float(np.percentile(np.abs(audio_np), LEVEL_PERCENTILE))
    if level < MIN_SIGNAL_LEVEL:
        print(f"[DEBUG] Signal zu schwach (Pegel {level:.6f}) - nicht normalisiert")
        return audio_np

    gain = min(TARGET_PEAK / level, MAX_GAIN)
    print(f"[DEBUG] Pegel {level:.5f} -> Verstaerkung {gain:.1f}x")

    # Clipping nach der Verstaerkung: die obersten 0.5% werden begrenzt,
    # das ist hoerbar unkritisch und verhindert Ueberlauf.
    return np.clip(audio_np * gain, -1.0, 1.0)


def transcribe_audio(audio_np):
    """Transkribiert Audio mit Cohere Transcribe."""
    global asr_model, asr_processor

    if audio_np is None or len(audio_np) == 0:
        return ""

    # Vorrang vor dem Transkriptions-Dienst: das Event haelt ihn vor dem
    # naechsten Stapel an, das Lock wartet hoechstens den laufenden ab.
    diktat_wartet.set()
    with asr_lock:
        diktat_wartet.clear()
        return _transcribe_audio_locked(audio_np)


def _transcribe_audio_locked(audio_np):
    """Wie transcribe_audio, Aufrufer haelt asr_lock."""
    # Lade Modell falls nicht geladen
    if asr_model is None:
        if not load_model():
            return ""

    try:
        duration = len(audio_np) / SAMPLE_RATE
        print(f"[INFO] Transkribiere {duration:.1f}s Audio...")

        audio_np = prepare_audio(audio_np)

        # transcribe() des Modells und NICHT processor() + generate() von Hand.
        # Der Handweg hatte zwei Fehler, die lange Diktate zerlegt haben:
        #
        # 1. Keine Zerlegung. Der Feature-Extractor rechnet die ganze Aufnahme
        #    am Stueck, das Modell ist aber auf hoechstens 35 s ausgelegt
        #    (config.json: max_audio_clip_s). Darueber hoert der Dekoder
        #    mittendrin auf oder wiederholt den letzten Satz in Schleife.
        #    transcribe() schneidet an der leisesten Stelle kurz vor 35 s
        #    (split_audio_chunks_energy) und fuegt die Texte wieder zusammen.
        # 2. Keine Sprache. processor(language="de") verschluckt das Argument
        #    still in **kwargs - die Sprachmarke <|de|> steckt nur im
        #    Text-Prompt aus build_prompt(). Ohne ihn hat das Modell geraten
        #    und ist mitten im Satz ins Englische gekippt.
        #
        # Nebenbei faellt die "'NoneType' object has no attribute 'new_ones'"-
        # Falle weg (transformers 4.57): transcribe() gibt einen Prompt mit und
        # baut decoder_attention_mask daraus selbst, statt None zu uebergeben.
        texts = asr_model.transcribe(
            processor=asr_processor,
            language=TRANSCRIBE_LANGUAGE,
            audio_arrays=[np.asarray(audio_np, dtype=np.float32)],
            sample_rates=[SAMPLE_RATE],
            batch_size=TRANSCRIBE_BATCH_SIZE,
        )
        text = (texts[0] if texts else "").strip()

        if text:
            print(f"[INFO] Transkribiert: {text[:100]}{'...' if len(text) > 100 else ''}")
        else:
            print("[INFO] Kein Text erkannt")

        return text

    except Exception as e:
        print(f"[FEHLER] Transkriptionsfehler: {e}")
        return ""


def _asr_geraet():
    try:
        return str(next(asr_model.parameters()).device.type)
    except Exception:
        return "unbekannt"


def spiel_braucht_gpu():
    """True, solange der Prozess aus GPU_SPIEL_MARKE noch lebt (Marke nach Absturz zaehlt nicht)."""
    try:
        os.kill(int(Path(GPU_SPIEL_MARKE).read_text().split()[0]), 0)
        return True
    except (OSError, ValueError, IndexError):
        return False


def modell_entladen():
    """Gibt das Modell samt Grafikspeicher frei; das naechste Diktat laedt es neu."""
    global asr_model
    with asr_lock:
        if asr_model is None:
            return
        asr_model = None
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    print("[INFO] Modell entladen: ein Spiel braucht den Grafikspeicher")


def _asr_auftrag(anfrage, senden):
    """Fuehrt einen Auftrag des Transkriptions-Dienstes aus (siehe ASR_SOCKET)."""
    aktion = anfrage.get("aktion")
    if aktion == "status":
        senden({"ok": True, "modell_geladen": asr_model is not None,
                "geraet": _asr_geraet() if asr_model is not None else None})
        return
    if aktion == "entladen":
        modell_entladen()
        senden({"ok": True})
        return
    if aktion != "transkribieren":
        senden({"ok": False, "fehler": f"unbekannte Aktion {aktion!r}"})
        return

    pfad = Path(str(anfrage.get("audio", "")))
    try:
        st = pfad.stat()
    except OSError as e:
        senden({"ok": False, "fehler": f"Audio nicht lesbar: {e}"})
        return
    if pfad.suffix != ".f32" or not pfad.is_file() or st.st_uid != os.getuid():
        senden({"ok": False, "fehler": "Audio muss eine eigene .f32-Datei sein"})
        return
    rate = int(anfrage.get("rate", SAMPLE_RATE))
    sprache = str(anfrage.get("sprache", TRANSCRIBE_LANGUAGE))
    abschnitte = [(int(a), int(n)) for a, n in anfrage.get("abschnitte", [])]
    audio = np.memmap(pfad, dtype=np.float32, mode="r")

    with asr_lock:
        if asr_model is None and not load_model():
            senden({"ok": False, "fehler": "Modell nicht ladbar (GPU-Speicher belegt?)"})
            return
        if _asr_geraet() != "cuda" and not anfrage.get("cpu_erlaubt"):
            senden({"ok": False, "fehler": "Modell laeuft auf der CPU - Auftrag abgelehnt"})
            return

    texte = []
    for i in range(0, len(abschnitte), ASR_SERVICE_BATCH):
        while diktat_wartet.is_set():
            time.sleep(0.05)
        stapel = [np.array(audio[a:a + n], dtype=np.float32) for a, n in abschnitte[i:i + ASR_SERVICE_BATCH]]
        with asr_lock:
            if asr_model is None:
                senden({"ok": False, "fehler": "Modell waehrend des Auftrags entladen"})
                return
            ergebnis = asr_model.transcribe(
                processor=asr_processor, language=sprache, audio_arrays=stapel,
                sample_rates=[rate] * len(stapel), batch_size=ASR_SERVICE_BATCH,
            )
        texte.extend((t or "").strip() for t in ergebnis)
        senden({"fortschritt": len(texte), "gesamt": len(abschnitte)})
    senden({"ok": True, "texte": texte})
    if spiel_braucht_gpu():
        modell_entladen()


def asr_dienst():
    """Unix-Socket-Server, ein Auftrag nach dem anderen. Laeuft als Daemon-Thread."""
    import json
    import socket

    try:
        os.unlink(ASR_SOCKET)
    except FileNotFoundError:
        pass
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    alte_maske = os.umask(0o177)          # Socket nur fuer den eigenen Benutzer
    try:
        server.bind(ASR_SOCKET)
    finally:
        os.umask(alte_maske)
    server.listen(2)
    print(f"[INFO] Transkriptions-Dienst bereit: {ASR_SOCKET}")

    while True:
        verbindung, _ = server.accept()
        with verbindung, verbindung.makefile("rwb") as datei:
            def senden(obj):
                datei.write((json.dumps(obj, ensure_ascii=False) + "\n").encode())
                datei.flush()
            try:
                zeile = datei.readline()
                if zeile:
                    _asr_auftrag(json.loads(zeile), senden)
            except (BrokenPipeError, ConnectionResetError):
                print("[WARN] Transkriptions-Dienst: Client hat die Verbindung getrennt")
            except Exception as e:
                print(f"[FEHLER] Transkriptions-Dienst: {e}")
                try:
                    senden({"ok": False, "fehler": str(e)[:300]})
                except OSError:
                    pass


def show_notification(message, timeout=1500, urgency="normal", icon="audio-input-microphone"):
    """Zeigt Notification mit konfigurierbarem Icon und Urgency."""
    # Benachrichtigungen deaktiviert - zu störend
    return


# Produktnamen, die das Modell falsch hoert ("Claude" klingt fuer es wie "Cloud").
# Nur feste Wendungen: "Cloud" allein bleibt, das ist auch ein echtes Wort
# (Nextcloud, Cloud-Server).
FACHBEGRIFFE = [
    (re.compile(r"\bCloud[- ](Code|Codes|CLI|Desktop|Chrome|Instanz|Instanzen|Sitzung|Sitzungen|Account|Accounts|Konto|Konten|Abo|Chat|Chats|Opus|Sonnet|Haiku|Fable)\b", re.IGNORECASE),
     lambda m: "Claude" + m.group(0)[5] + ("CLI" if m.group(1).lower() == "cli" else m.group(1).capitalize())),
    (re.compile(r"\bCloud[-. ]MD\b", re.IGNORECASE), "CLAUDE.md"),
    # "Claude AI" kam als "Cloud AI" (4x im Protokoll bis 16.11.), die Adresse als "Cloud.ai".
    (re.compile(r"\bCloud[- ](AI|KI)\b", re.IGNORECASE), lambda m: "Claude " + m.group(1).upper()),
    (re.compile(r"\bCloud(?:\.| Punkt )ai\b", re.IGNORECASE), "claude.ai"),
    # CoreNet = das Gedaechtnis (MCP); kam als "Cornet" (3x bis 16.11.).
    (re.compile(r"\b(?:Cornet|Kornet|Core[- ]Net)\b", re.IGNORECASE), "CoreNet"),
    # Freqtrade (Trading-Bot); "Free Trade" (Freihandel) bleibt - ohne Konsonant davor kein Treffer.
    # Das Modell schreibt das Wort gern ganz gross ("FREQTRADE", 5x bis 28.12.); nur klein bleibt klein (Befehl).
    (re.compile(r"\bFr(?:a|e|ea|ee|i)(?:c|ck|k|g|q|qu)[- ]?trade(?=s?\b)", re.IGNORECASE),
     lambda m: m.group(0) if m.group(0) == "freqtrade" else "Freqtrade"),
    # cnull (Firma, Domain cnull.net) kam als "CNULL" (2x bis 28.12.) und "C0-Account" (29.12.).
    # "C null eins" fuer C01 bleibt, ebenso das Projekt "C0-Penthouse" und "C0x".
    (re.compile(r"\bC[- ]?(?:Null|0)\b(?![- ]?(?:eins|zwei|drei|vier|fünf|\d|Penthouse))", re.IGNORECASE), "cnull"),
    # Mullvad (VPN) kam als "MULLVAD" und "Mulwatt" (bis 28.12.).
    (re.compile(r"\b(?:Mul+[- ]?[vw]+a(?:d+|t+)|Mol+[vw]a(?:d+|t+))\b", re.IGNORECASE), "Mullvad"),
    # Marwin (Name, "mit W") kam als "Marvin" (3x bis 28.12.).
    (re.compile(r"\bMar[vw]in(?=s?\b)", re.IGNORECASE), "Marwin"),
    # Consors (Bank, Consors Finanz) kam als "Konsors" (28.12.). "Konsortium", "Konsorten" bleiben.
    (re.compile(r"\b[KC]onsors(?:[- ]?(finanz))?\b", re.IGNORECASE),
     lambda m: "Consors Finanz" if m.group(1) else "Consors"),
    (re.compile(r"\bSuper[- ]?base\b", re.IGNORECASE), "Supabase"),
    # Eigene Namen. UltraNOS in einer Domain (ultranos.de) bleibt klein.
    (re.compile(r"\bUltra[- ]?N(?:os|oss|us|ous|ose)\b", re.IGNORECASE),
     lambda m: "ultranos" if re.match(r"\.[a-z]", m.string[m.end():]) else "UltraNOS"),
    # "Click Candidate" kam am 18.11. (Betreiber: "Click Candidate Server Reset").
    (re.compile(r"\b(?:Click|Klick)[- ]?(?:Candidate|Candid|Candit|Kandidat|Kandid|Kandit|Handed|Handid|Handit|Cannon|Bandit)(?=s?\b)", re.IGNORECASE),
     "ClickCandit"),
    # Candit = der KI-Assistent in ClickCandit; "Kandidat" faellt nicht darunter.
    (re.compile(r"\b(?:Candid|Kandid|Kandit)(?=s?\b)", re.IGNORECASE), "Candit"),
]


def fachbegriffe(text):
    for muster, ersatz in FACHBEGRIFFE:
        text = muster.sub(ersatz, text)
    return text


# Fuellwoerter ("äh", "ähm", "öhm", "ehm", "hm") samt der Kommas, die das Modell um sie setzt.
# "mhm", "aha" und "ha" bleiben: die tragen Bedeutung.
FUELLWOERTER = re.compile(r"(,[ \t]*)?(?<![\w-])(?:ä+h+m*|ö+h+m*|e+h+m+|h+m+)(?![\w-])"
                          r"([ \t]*(?:,|\.\.\.|…|\.(?!\.)))?", re.IGNORECASE)
_GROSS = "\x00"
# Vor diesen Woertern gehoert das Komma vor dem Fuellwort zum Satz ("gucken, ähm, ob" -> "gucken, ob").
_KOMMA_DAVOR = {"ob", "dass", "daß", "weil", "wenn", "falls", "als", "wie", "wo", "was", "wer", "wann", "warum",
                "wieso", "weshalb", "obwohl", "damit", "sodass", "bevor", "nachdem", "während", "seit", "bis",
                "aber", "sondern", "denn", "doch", "der", "die", "das", "dem", "den", "deren", "dessen", "welche",
                "welcher", "welches", "um", "ohne", "statt", "also"}


def ohne_fuellwoerter(text):
    """Nimmt Fuellwoerter aus dem Diktat; der Rest bleibt Wort fuer Wort, wie er gesprochen wurde."""
    def weg(m):
        davor = text[:m.start()].rstrip(" \t")
        hinten = (m.group(2) or "").strip()
        if not davor or davor[-1] in ".!?\n":
            return _GROSS                # das naechste Wort beginnt den Satz
        naechstes = re.match(r"\s*(\w+)", text[m.end():])
        if m.group(1) and not hinten.startswith(".") and naechstes and naechstes.group(1).lower() in _KOMMA_DAVOR:
            return ", "
        if hinten in ("...", "…"):
            return hinten + " "          # "und dann ähm... weiter" -> "und dann... weiter"
        if hinten == ".":
            return "."                   # "..., ähm." -> Satzende bleibt
        return " "

    neu = FUELLWOERTER.sub(weg, text)
    if neu == text:
        return text
    neu = re.sub(r"[ \t]+([,.!?;:])", r"\1", neu)
    neu = re.sub(r"[ \t]{2,}", " ", neu)
    neu = re.sub(_GROSS + r"[ \t]*(\w?)", lambda m: m.group(1).upper(), neu)
    neu = re.sub(r"\n[ \t]+", "\n", neu)
    if not re.search(r"\w", neu):
        return ""                        # nur Fuellwoerter diktiert
    return re.sub(r"^[\s,.;:]+", "", neu).strip(" \t,")


def kurz_ohne_punkt(text):
    """Nimmt den Schlusspunkt weg, wenn nur eine kurze Phrase oder Stichworte diktiert wurden.

    Ganze Saetze behalten ihren Punkt. Fragezeichen, Ausrufezeichen und
    Auslassungspunkte bleiben immer - die traegt der Sprecher bewusst.
    """
    if not text.endswith(".") or text.endswith(".."):
        return text
    rumpf = text[:-1].rstrip()

    # Mehr als ein Satz -> normaler Fliesstext, Punkt bleibt
    if re.search(r"[.!?]\s", rumpf):
        return text

    woerter = rumpf.split()
    if woerter and woerter[-1].lower().rstrip(".") in ABKUERZUNGEN:
        return text

    glieder = [g.split() for g in rumpf.split(",")]
    stichwortliste = len(glieder) >= 2 and all(0 < len(g) <= LISTE_MAX_WOERTER for g in glieder)

    if len(woerter) <= KURZ_MAX_WOERTER or stichwortliste:
        return rumpf
    return text


def type_text(text):
    """Kopiert Text in Zwischenablage."""
    if not text:
        return False

    letztes_diktat_sichern(text)
    # GNOME kennt kein data-control: wl-copy braucht kurz ein eigenes Fenster mit Fokus. Mutter
    # verweigert den manchmal (13.11., 17.11.; am 18.11. um 01:52 zweimal je drei Versuche in Folge).
    # xclip setzt die X11-Zwischenablage ohne Fokus, Mutter reicht sie an Wayland weiter.
    for versuch in (1, 2):
        if versuch == 2:
            try:
                subprocess.run(["xclip", "-selection", "clipboard"], input=text.encode('utf-8'),
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5, check=True)
                print("[DEBUG] Text in Zwischenablage kopiert (xclip)")
                return True
            except Exception as e:
                print(f"[DEBUG] xclip-Rueckfall gescheitert: {e}")
                return False
        try:
            # --paste-once: der Hintergrundprozess endet nach dem ersten Einfuegen.
            # stdout/stderr NICHT als Pipe: der Hintergrundprozess erbt sie, und
            # communicate() wartete dann bis zum Einfuegen - wer nicht binnen 5 s
            # einfuegte, bekam "Timeout beim Kopieren" (26.10.2026, 53-s-Diktat weg).
            process = subprocess.Popen(
                ["wl-copy", "--paste-once"],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            process.communicate(input=text.encode('utf-8'), timeout=5)

            if process.returncode != 0:
                print(f"[DEBUG] wl-copy Fehler (Code {process.returncode}), Versuch {versuch}")
                continue

            print(f"[DEBUG] Text in Zwischenablage kopiert" + (f" (Versuch {versuch})" if versuch > 1 else ""))
            return True
        except subprocess.TimeoutExpired:
            print(f"[DEBUG] Timeout beim Kopieren in Zwischenablage, Versuch {versuch}")
            process.kill()
        except Exception as e:
            print(f"[DEBUG] Fehler beim Kopieren: {e}")
            return False
    return False


LETZTE_DIKTATE = Path.home() / ".local" / "state" / "ai-dictation" / "letzte.txt"
LETZTE_DIKTATE_MAX = 20


def letztes_diktat_sichern(text):
    """Haelt die letzten Diktate lokal (nur fuer den Nutzer lesbar), damit ein
    Fehler beim Einfuegen den Text nicht mehr vernichtet."""
    try:
        LETZTE_DIKTATE.parent.mkdir(parents=True, exist_ok=True)
        alt = LETZTE_DIKTATE.read_text(encoding="utf-8").split("\n\x1e\n") if LETZTE_DIKTATE.exists() else []
        eintrag = time.strftime("%Y-%m-%d %H:%M:%S") + "\n" + text
        neu = (alt + [eintrag])[-LETZTE_DIKTATE_MAX:]
        LETZTE_DIKTATE.write_text("\n\x1e\n".join(neu), encoding="utf-8")
        LETZTE_DIKTATE.chmod(0o600)
    except Exception as e:
        print(f"[DEBUG] Diktat nicht gesichert: {e}")


# ─── Stimmproben fuer MainCore ───────────────────────────────────────────────
#
# Jedes Diktat geht zusaetzlich als Stimmprobe an MainCore (Endpunkt
# /api/biometrie/stimme/diktat): dort lernt ein Sprachmuster, wer gesprochen
# hat, und Tageszeit, Sprechtempo, Pausen und Tonhoehe landen neben Schlaf und
# Stimmung. Den Text bekommt MainCore nie, nur die Wortzahl fuers Sprechtempo.
#
# Das Diktieren wartet darauf nicht: erst nach dem Einfuegen legt ein eigener
# Thread die Aufnahme als FLAC in eine lokale Warteschlange, ein zweiter schickt
# sie, sobald MainCore erreichbar ist. Ohne Anmeldung (--maincore-anmelden)
# sammelt sich die Warteschlange nur an.
STIMMPROBEN_ORDNER = Path.home() / ".local" / "state" / "ai-dictation" / "stimmproben"
MAINCORE_KONFIG = Path.home() / ".config" / "ai-dictation" / "maincore.json"
MAINCORE_URL_VORGABE = "https://corenet.cnull"
# MainCore steht hinter Zoraxy, und Zoraxy liefert auf jedem Weg dasselbe
# selbstsignierte Zertifikat (CN=Zoraxy Self-host, bis 2038, ohne Hostnamen) -
# keine CA-Pruefung kann es je bestehen. Deshalb wie die Cobalt-App
# (cobalt_app/lib/utils/http_override.dart) hart auf diesen Fingerabdruck pinnen.
# Wechselt das Zertifikat, zuerst hier eintragen, dann am Server tauschen.
MAINCORE_ZERT_SHA256 = "E4:8C:A7:1C:78:2C:3B:83:BD:C3:36:67:63:48:1D:1E:83:AB:D7:45:8B:6A:9E:06:8D:15:66:09:C1:F3:EA:03"
# shortcut: ueber 2 G Warteschlange (~44 h Sprechzeit bei gemessenen 13 KB/s) werden neue Proben verworfen statt alte geloescht; anheben, wenn MainCore laenger ausfaellt
STIMMPROBEN_MAX_BYTES = 2 * 1024 ** 3
stimmproben_neu = threading.Event()


def stimmprobe_ablegen(audio_np, aufgenommen_am, woerter):
    """Legt eine Aufnahme als Stimmprobe in die Warteschlange (eigener Thread)."""
    try:
        import soundfile as sf

        STIMMPROBEN_ORDNER.mkdir(parents=True, exist_ok=True)
        STIMMPROBEN_ORDNER.chmod(0o700)
        belegt = sum(p.stat().st_size for p in STIMMPROBEN_ORDNER.rglob("*") if p.is_file())
        if belegt > STIMMPROBEN_MAX_BYTES:
            print(f"[WARN] Stimmprobe verworfen: Warteschlange {belegt / 1024 ** 3:.1f} G voll")
            return

        # Wie prepare_audio, aber ohne Verstaerkung: der echte Pegel bleibt messbar.
        settle = int(SETTLE_TIME * SAMPLE_RATE)
        audio = audio_np[settle:] if len(audio_np) > settle * 2 else audio_np
        audio = np.clip(audio - audio.mean(), -1.0, 1.0)
        try:
            mikrofon = subprocess.run(["pactl", "get-default-source"], capture_output=True,
                                      text=True, timeout=5).stdout.strip()
        except Exception:
            mikrofon = ""

        schluessel = str(uuid.uuid4())
        sf.write(STIMMPROBEN_ORDNER / f"{schluessel}.flac", audio, SAMPLE_RATE,
                 format="FLAC", subtype="PCM_16")
        meta = {"schluessel": schluessel, "aufgenommen_am": aufgenommen_am,
                "dauer": round(len(audio) / SAMPLE_RATE, 2), "woerter": woerter,
                "mikrofon": mikrofon, "geraet": socket.gethostname()}
        # Die .json zuletzt und atomar: erst mit ihr gilt die Probe als vollstaendig.
        tmp = STIMMPROBEN_ORDNER / f"{schluessel}.json.tmp"
        tmp.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(tmp, tmp.with_suffix(""))
        stimmproben_neu.set()
    except Exception as e:
        print(f"[DEBUG] Stimmprobe nicht abgelegt: {e}")


def maincore_sitzung():
    """requests-Sitzung, die nur das gepinnte Zoraxy-Zertifikat annimmt.

    Mit assert_fingerprint prueft urllib3 statt CA und Hostname genau den
    Fingerabdruck; verify=False bei den Aufrufen schaltet nur die CA-Pruefung ab.
    """
    import requests
    from requests.adapters import HTTPAdapter

    class Pin(HTTPAdapter):
        def init_poolmanager(self, *args, **kwargs):
            kwargs["assert_fingerprint"] = MAINCORE_ZERT_SHA256
            super().init_poolmanager(*args, **kwargs)

    sitzung = requests.Session()
    sitzung.mount("https://", Pin())
    return sitzung


def stimmproben_senden():
    """Schickt die Warteschlange an MainCore; Netzfehler, 401/403 und 5xx: spaeter erneut."""
    import requests

    def zurueckstellen(meta_pfad, grund):
        # Vom Server abgelehnte Proben nicht endlos wiederholen, aber auch nicht wegwerfen.
        fehler = STIMMPROBEN_ORDNER / "fehler"
        fehler.mkdir(exist_ok=True)
        for pfad in (meta_pfad, meta_pfad.with_suffix(".flac")):
            if pfad.exists():
                os.replace(pfad, fehler / pfad.name)
        print(f"[WARN] Stimmprobe {meta_pfad.stem} nach {fehler} verschoben: {grund}")

    sitzung = maincore_sitzung()
    zustand = None
    pause = 30
    while True:
        stimmproben_neu.wait(timeout=pause)
        stimmproben_neu.clear()
        neu = "ok"
        try:
            konfig = json.loads(MAINCORE_KONFIG.read_text(encoding="utf-8"))
            if not konfig["url"].startswith("https://"):
                raise ValueError("nur https")  # ohne TLS griffe der Pin nicht
            url = konfig["url"].rstrip("/") + "/api/biometrie/stimme/diktat"
            kopf = {"Authorization": f"Bearer {konfig['token']}", "X-Device-ID": konfig["geraet"]}
        except (OSError, ValueError, KeyError):
            konfig = None
            neu = f"keine MainCore-Anmeldung ({Path(__file__).name} --maincore-anmelden)"

        for meta_pfad in (sorted(STIMMPROBEN_ORDNER.glob("*.json")) if konfig else []):
            try:
                meta = json.loads(meta_pfad.read_text(encoding="utf-8"))
                daten = meta_pfad.with_suffix(".flac").read_bytes()
                # Pruefsumme: auf dem Weg zu MainCore ging schon ein CR am Dateiende verloren.
                antwort = sitzung.post(url, headers=kopf, timeout=(10, 120),
                                       data={**meta, "sha256": hashlib.sha256(daten).hexdigest()},
                                       files={"audio": (f"{meta_pfad.stem}.flac", daten, "audio/flac")},
                                       verify=False)  # Pin statt CA, siehe maincore_sitzung
            except requests.RequestException as e:
                neu = f"MainCore nicht erreichbar ({type(e).__name__})"
                break
            except (OSError, ValueError) as e:
                zurueckstellen(meta_pfad, f"Probe unlesbar: {e}")
                continue

            if antwort.status_code in (200, 201):
                meta_pfad.with_suffix(".flac").unlink(missing_ok=True)
                meta_pfad.unlink()
            elif antwort.status_code == 400:
                zurueckstellen(meta_pfad, antwort.text[:200])
            else:
                try:
                    code = antwort.json().get("error_code") or ""
                except ValueError:
                    code = ""
                neu = f"MainCore antwortet {antwort.status_code} {code}".strip()
                if antwort.status_code in (401, 403):
                    neu += f" - Geraet unter /admin/devices freigeben oder {Path(__file__).name} --maincore-anmelden"
                break

        if neu != zustand:
            print(f"[INFO] Stimmproben: {neu}")
            zustand = neu
        # Fehlende Anmeldung kostet nur einen Dateizugriff: oft nachsehen, damit
        # die Proben direkt nach --maincore-anmelden losgehen.
        pause = 30 if konfig is None else 300 if neu == "ok" else min(max(pause, 30) * 2, 1800)


def maincore_anmelden(url):
    """Holt einmalig ein Bearer-Token fuer die Stimmproben (--maincore-anmelden [URL])."""
    import getpass

    if not url.startswith("https://"):
        sys.exit("Nur https-Adressen: ohne TLS griffe der Zertifikats-Pin nicht.")
    geraet = f"ai-dictation-{socket.gethostname()}"
    antwort = maincore_sitzung().post(url.rstrip("/") + "/api/login", timeout=30, verify=False, json={
        "username": input("MainCore-Benutzer: "),
        "password": getpass.getpass("Passwort: "),
        "device_info": {"device_id": geraet, "hostname": socket.gethostname(),
                        "platform": "linux", "app_version": "ai-dictation"},
    })
    try:
        daten = antwort.json()
    except ValueError:
        daten = {}
    if antwort.status_code != 200 or not daten.get("token"):
        sys.exit(f"Anmeldung fehlgeschlagen ({antwort.status_code}): "
                 f"{daten.get('message') or daten.get('error') or antwort.text[:200]}")

    MAINCORE_KONFIG.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(MAINCORE_KONFIG, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"url": url, "token": daten["token"], "geraet": geraet}, f)
    status = daten.get("device_approval_status")
    print(f"Angemeldet, Token in {MAINCORE_KONFIG}. Geraet {geraet}: {status}")
    if status != "genehmigt":
        print(f"Bitte unter {url.rstrip('/')}/admin/devices freigeben - bis dahin warten die Proben.")


def process_dictation():
    """Kompletter Diktier-Workflow - Toggle-basiert."""
    global recording, stop_recording_flag

    if recording:
        # Toggle: Stoppe aktive Aufnahme
        print("→ Stoppe Aufnahme manuell")
        stop_recording_flag = True
        return

    recording = True
    # Gehoert das recording-Flag noch diesem Durchlauf? Waehrend der
    # Transkription kann per Hotkey schon die naechste Aufnahme laufen - deren
    # Flag und Overlay darf das finally unten dann nicht abraeumen.
    nimmt_auf = True

    try:
        # 1. Starte Aufnahme mit Overlay
        print("[DEBUG] Starte Aufnahme...")
        start_overlay()  # Zeige animiertes Overlay
        play_sound("start")
        show_notification("🔴 AUFNAHME LÄUFT\nShift+Strg+Space zum Stoppen\nAuto-Stopp nach 5s Pause", timeout=1500, urgency="critical", icon="media-record")

        aufgenommen_am = datetime.now().astimezone().isoformat(timespec="seconds")
        audio_np, auto_stopped = record_audio()

        # 3. Aufnahme beendet. Das Overlay bleibt stehen und zeigt bis zum
        # fertigen Text den Verarbeiten-Zustand - beim ersten Diktat laedt
        # das Modell einige Sekunden, ohne Anzeige saehe das nach Haenger aus.
        live_pegel.phase(PHASE_VERARBEITEN)
        play_sound("stop")

        # Setze Recording-Flag zurück
        recording = False
        stop_recording_flag = False
        nimmt_auf = False

        if audio_np is None or len(audio_np) < SAMPLE_RATE * 0.5:
            show_notification("⚠️ Aufnahme zu kurz", timeout=1500, urgency="normal", icon="dialog-warning")
            play_sound("error")
            return

        # 4. Transkribiere
        print("[DEBUG] Transkribiere...")
        text = kurz_ohne_punkt(ohne_fuellwoerter(fachbegriffe(transcribe_audio(audio_np))))

        if not text:
            print("[DEBUG] Kein Text erkannt!")
            show_notification("❌ Kein Text erkannt", timeout=1500, urgency="normal", icon="dialog-error")
            play_sound("error")
            return

        # 5. Kopiere Text in Zwischenablage
        print(f"[DEBUG] Text transkribiert: {text[:100]}{'...' if len(text) > 100 else ''}")
        if type_text(text):
            play_sound("success")
        else:
            print("[DEBUG] Fehler beim Kopieren!")
            show_notification(f"❌ Nicht in die Zwischenablage gekommen – Text gesichert in {LETZTE_DIKTATE}",
                              timeout=10000, urgency="critical", icon="dialog-error")
            play_sound("error")

        # Erst nach dem Einfuegen und im eigenen Thread: das Diktat wartet nie darauf.
        threading.Thread(target=stimmprobe_ablegen, daemon=True, name="stimmprobe",
                         args=(audio_np, aufgenommen_am, len(text.split()))).start()

    except Exception as e:
        print(f"Fehler: {e}")
        show_notification(f"❌ Fehler: {e}", timeout=2000, urgency="critical", icon="dialog-error")
        play_sound("error")
    finally:
        if nimmt_auf:
            recording = False
            stop_recording_flag = False
        if not recording:
            stop_overlay()  # Sicherstellen dass Overlay geschlossen wird
        if spiel_braucht_gpu():
            modell_entladen()


def monitor_trigger_file():
    """Überwacht Trigger-Datei."""
    global last_trigger_time

    print("🎙️ KI-Diktierung Daemon gestartet")
    print("Hotkey: Shift + Strg + Leertaste (via GNOME Shortcut)")
    print("Beenden: Strg+C\n")

    # Trigger-File für IPC (wird von trigger-dictation.sh erstellt/gelöscht)
    trigger_file = f"/tmp/dictation-trigger-{os.getenv('USER')}"

    # Initialisiere wenn nicht existiert
    if not os.path.exists(trigger_file):
        Path(trigger_file).touch()

    last_mtime = os.path.getmtime(trigger_file)

    while True:
        try:
            # Prüfe ob Trigger-File existiert
            if not os.path.exists(trigger_file):
                # Wurde gelöscht, erstelle neu
                Path(trigger_file).touch()
                last_mtime = os.path.getmtime(trigger_file)
                time.sleep(0.05)
                continue

            # Prüfe ob Datei modifiziert wurde
            current_mtime = os.path.getmtime(trigger_file)

            if current_mtime > last_mtime:
                current_time = time.time()
                time_diff = current_time - last_trigger_time

                if time_diff < 1.0:
                    # Zu schnell - ignoriere (Mehrfach-Trigger vermeiden)
                    print(f"→ Ignoriere zu schnellen Trigger ({time_diff:.2f}s)")
                else:
                    # Trigger Diktierung
                    print(f"\n✓ Shortcut-Trigger erkannt!")
                    last_trigger_time = current_time

                    # Starte in separatem Thread
                    thread = threading.Thread(target=process_dictation, daemon=True)
                    thread.start()

                last_mtime = current_mtime

            time.sleep(0.05)

        except KeyboardInterrupt:
            print("\n\n✓ Daemon beendet")
            stop_overlay()  # Cleanup
            break
        except Exception as e:
            print(f"Fehler: {e}")
            time.sleep(1)


def main():
    """Hauptfunktion."""
    threading.Thread(target=asr_dienst, daemon=True, name="asr-dienst").start()
    threading.Thread(target=stimmproben_senden, daemon=True, name="stimmproben").start()
    monitor_trigger_file()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--maincore-anmelden"]:
        maincore_anmelden(sys.argv[2] if len(sys.argv) > 2 else MAINCORE_URL_VORGABE)
    else:
        main()
