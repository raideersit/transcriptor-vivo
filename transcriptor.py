#!/usr/bin/env python3
"""
Transcriptor en vivo (Linux y Windows)
--------------------------------------
Captura el audio que suena en el equipo (parlantes/audífonos, NO el micrófono),
lo transcribe con Whisper (faster-whisper, en CPU) y lo va guardando en un
.txt mientras escuchas.

  Linux   -> parec (PulseAudio / PipeWire)
  Windows -> WASAPI loopback (PyAudioWPatch)

Uso rápido:
    python transcriptor.py                    # escucha y transcribe en vivo
    python transcriptor.py --modelo small.en  # más preciso, más lento
    python transcriptor.py --archivo audio.mp3
    python transcriptor.py --listar-fuentes

Detener: Ctrl+C (termina de transcribir lo que ya capturó y cierra).

El módulo también expone la clase `Transcriptor` (iniciar/detener), que usa
el icono de la bandeja (transcriptor_tray.py) para activar y desactivar.
"""

import argparse
import datetime as dt
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

WINDOWS = sys.platform.startswith("win")
RATE = 16000                 # Whisper trabaja a 16 kHz mono
BYTES_POR_MUESTRA = 2        # s16le
FRAME = int(0.1 * RATE)      # ventanas de 100 ms para medir energía
SILENCIO_ABS = 0.001         # por debajo de esto el fragmento es silencio total
CARPETA_SALIDA = os.path.join(os.path.expanduser("~"), "Transcripciones")


# --------------------------------------------------------------------------
# Captura de audio (cada backend entrega int16 / 16 kHz / mono a una cola)
# --------------------------------------------------------------------------
class ErrorCaptura(RuntimeError):
    pass


class CapturaProceso:
    """Linux (parec) o modo prueba (ffmpeg): lee el audio crudo por stdout."""

    def __init__(self, comando):
        self.comando = comando
        self.proc = None
        self.cola = None

    def iniciar(self, cola):
        self.cola = cola
        try:
            self.proc = subprocess.Popen(self.comando, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE)
        except OSError as e:
            raise ErrorCaptura(f"No se pudo ejecutar {self.comando[0]}: {e}")
        threading.Thread(target=self._leer, daemon=True).start()

    def _leer(self):
        bloque = FRAME * BYTES_POR_MUESTRA
        while True:
            datos = self.proc.stdout.read(bloque)
            if not datos:
                break
            self.cola.put(datos)
        self.cola.put(None)

    def detener(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()   # el lector vacía el pipe y cierra con None

    def error(self):
        """Mensaje de error si el proceso murió solo con código != 0."""
        if self.proc and self.proc.poll() not in (None, 0, -15):
            try:
                return self.proc.stderr.read().decode(errors="replace").strip() \
                    or f"{self.comando[0]} terminó con código {self.proc.returncode}"
            except Exception:
                return f"{self.comando[0]} terminó con código {self.proc.returncode}"
        return None


class Remuestreador:
    """Convierte audio mono float32 de `rate_in` a 16 kHz, por bloques."""

    def __init__(self, rate_in):
        self.rate_in = rate_in
        self.step = rate_in / RATE
        self.entero = rate_in % RATE == 0
        self.resto = np.zeros(0, dtype=np.float32)
        self.pos = 0.0

    def procesar(self, x):
        if self.entero:                      # p. ej. 48000 -> 16000: promedio exacto
            f = int(self.step)
            x = np.concatenate([self.resto, x])
            n = len(x) // f
            self.resto = x[n * f:]
            return x[: n * f].reshape(n, f).mean(axis=1) if n else np.zeros(0, np.float32)
        x = np.concatenate([self.resto, x])  # p. ej. 44100: interpolación lineal
        if len(x) < 2 or self.pos > len(x) - 1:
            self.resto = x
            return np.zeros(0, dtype=np.float32)
        n = int((len(x) - 1 - self.pos) // self.step) + 1
        idx = self.pos + np.arange(n) * self.step
        salida = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
        siguiente = self.pos + n * self.step
        corte = int(siguiente)
        self.resto = x[corte:]
        self.pos = siguiente - corte
        return salida


class CapturaWindows:
    """WASAPI loopback: lo que suena por los parlantes/audífonos."""

    def __init__(self, fuente=None):
        self.fuente = fuente if fuente and not fuente.startswith("@") else None
        self.pa = None
        self.stream = None
        self.cola = None
        self.rem = None
        self.canales = 2

    def _dispositivo(self):
        import pyaudiowpatch as pyaudio
        wasapi = self.pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        loops = list(self.pa.get_loopback_device_info_generator())
        if not loops:
            raise ErrorCaptura("Windows no expone ningún dispositivo loopback (WASAPI).")
        if self.fuente:
            for d in loops:
                if self.fuente.lower() in d["name"].lower():
                    return d
            raise ErrorCaptura(f"No hay fuente que contenga '{self.fuente}'. "
                               "Usa --listar-fuentes.")
        pred = self.pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
        if pred.get("isLoopbackDevice"):
            return pred
        for d in loops:
            if pred["name"] in d["name"]:
                return d
        return loops[0]

    def iniciar(self, cola):
        import pyaudiowpatch as pyaudio
        self.cola = cola
        self.pa = pyaudio.PyAudio()
        try:
            dev = self._dispositivo()
        except Exception:
            self.pa.terminate()
            raise
        self.canales = int(dev["maxInputChannels"])
        self.rem = Remuestreador(int(dev["defaultSampleRate"]))

        def callback(datos, frames, tiempo, estado):
            x = np.frombuffer(datos, dtype=np.int16).astype(np.float32) / 32768.0
            if self.canales > 1:
                x = x[: len(x) // self.canales * self.canales]
                x = x.reshape(-1, self.canales).mean(axis=1)
            y = self.rem.procesar(x)
            if len(y):
                self.cola.put((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
            return (None, pyaudio.paContinue)

        self.nombre = dev["name"]
        self.stream = self.pa.open(
            format=pyaudio.paInt16, channels=self.canales,
            rate=int(dev["defaultSampleRate"]), input=True,
            input_device_index=dev["index"],
            frames_per_buffer=int(dev["defaultSampleRate"] * 0.1),
            stream_callback=callback)

    def detener(self):
        try:
            if self.stream:
                self.stream.stop_stream()
                self.stream.close()
            if self.pa:
                self.pa.terminate()
        finally:
            self.stream = self.pa = None
            if self.cola is not None:
                self.cola.put(None)

    def error(self):
        return None


def listar_fuentes():
    if WINDOWS:
        try:
            import pyaudiowpatch as pyaudio
        except ImportError:
            print("Falta PyAudioWPatch: pip install PyAudioWPatch")
            return
        pa = pyaudio.PyAudio()
        print("Salidas de audio capturables (loopback). Usa parte del nombre con --fuente:\n")
        for d in pa.get_loopback_device_info_generator():
            print(f"  {d['name']}")
        print("\nPor defecto se usa la salida que Windows tenga activa ahora.")
        pa.terminate()
        return
    if not shutil.which("pactl"):
        print("No se encontró 'pactl'. Instala: sudo apt install pulseaudio-utils")
        return
    salida = subprocess.run(["pactl", "list", "short", "sources"],
                            capture_output=True, text=True).stdout
    print("Fuentes de audio disponibles (las que terminan en '.monitor' son")
    print("lo que suena por los parlantes/audífonos):\n")
    for linea in salida.strip().splitlines():
        partes = linea.split("\t")
        if len(partes) >= 2:
            marca = "  <-- salida del sistema" if partes[1].endswith(".monitor") else ""
            print(f"  {partes[1]}{marca}")
    print("\nPor defecto se usa @DEFAULT_MONITOR@ (la salida que estés usando ahora).")


def crear_captura(fuente, archivo_prueba=None):
    if archivo_prueba:
        if not shutil.which("ffmpeg"):
            raise ErrorCaptura("--probar-con necesita ffmpeg en el PATH.")
        return CapturaProceso(
            ["ffmpeg", "-loglevel", "error", "-re", "-i", archivo_prueba,
             "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-"])
    if WINDOWS:
        return CapturaWindows(fuente)
    if not shutil.which("parec"):
        raise ErrorCaptura("No se encontró 'parec'. Instala: sudo apt install pulseaudio-utils")
    return CapturaProceso(["parec", f"--device={fuente}", "--format=s16le",
                           f"--rate={RATE}", "--channels=1", "--raw",
                           "--latency-msec=100"])


# --------------------------------------------------------------------------
# Fragmentación: cortar el audio en pausas para no partir palabras
# --------------------------------------------------------------------------
def energia_por_frame(audio):
    n = len(audio) // FRAME
    if n == 0:
        return np.array([])
    ventanas = audio[: n * FRAME].reshape(n, FRAME)
    return np.sqrt(np.mean(ventanas ** 2, axis=1))


def umbral_adaptativo(rms, umbral):
    """Se adapta a audio de volumen bajo: 10 % del nivel alto, con tope `umbral`."""
    if len(rms) == 0:
        return umbral
    ref = float(np.percentile(rms, 90))
    if ref <= 0:
        return umbral
    return float(np.clip(0.1 * ref, 0.0005, umbral))


def buscar_corte(audio, min_seg, max_seg, umbral):
    """
    Devuelve el índice (en muestras) donde cortar, o None si conviene esperar.
    - Desde min_seg, corta en la última pausa dentro de los primeros max_seg.
    - Si se llega a max_seg sin pausa, corta en el punto más bajo de volumen.
    Mirar solo la ventana [0, max_seg] evita fragmentos gigantes si hay atraso.
    """
    duracion = len(audio) / RATE
    if duracion < min_seg:
        return None
    rms = energia_por_frame(audio)
    u = umbral_adaptativo(rms, umbral)
    tope = min(len(rms), int(max_seg * 10))
    desde = int(min_seg * 0.75 * 10)         # no cortar demasiado al inicio
    silencio = rms < u
    # Pausa real: al menos 2 ventanas seguidas (200 ms) en silencio
    for i in range(tope - 2, desde - 1, -1):
        if silencio[i] and silencio[i + 1]:
            return (i + 1) * FRAME           # cortar en medio de la pausa
    if duracion >= max_seg:
        a = int(min_seg * 10)
        zona = rms[a:tope]
        return (a + int(np.argmin(zona))) * FRAME + FRAME // 2
    return None


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------
def ajustar_modelo(modelo, idioma, log=print):
    """Los modelos *.en solo entienden inglés: cambia al multilingüe si hace falta."""
    if idioma and idioma != "en" and modelo.endswith(".en"):
        nuevo = modelo[:-3]
        log(f"Aviso: '{modelo}' es solo inglés; uso '{nuevo}' para idioma '{idioma}'.")
        return nuevo
    return modelo


def cargar_modelo(nombre, hilos, log=print):
    from faster_whisper import WhisperModel
    log(f"Cargando modelo '{nombre}' (la primera vez se descarga)...")
    return WhisperModel(nombre, device="cpu", compute_type="int8", cpu_threads=hilos)


def ruta_salida(salida):
    if salida:
        ruta = os.path.abspath(os.path.expanduser(salida))
        os.makedirs(os.path.dirname(ruta), exist_ok=True)
        return ruta
    os.makedirs(CARPETA_SALIDA, exist_ok=True)
    nombre = dt.datetime.now().strftime("transcripcion_%Y-%m-%d_%H-%M-%S.txt")
    return os.path.join(CARPETA_SALIDA, nombre)


def ruta_libre(ruta):
    """No sobrescribir: agrega _2, _3... si ya existe."""
    base, ext = os.path.splitext(ruta)
    n, candidata = 2, ruta
    while os.path.exists(candidata):
        candidata, n = f"{base}_{n}{ext}", n + 1
    return candidata


def fmt_tiempo(seg):
    m, s = divmod(int(seg), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# --------------------------------------------------------------------------
# Motor en vivo (se puede activar y desactivar las veces que se quiera)
# --------------------------------------------------------------------------
class Transcriptor:
    def __init__(self, modelo="base.en", idioma="en", salida=None,
                 fuente="@DEFAULT_MONITOR@", marcas=False, hilos=None, beam=3,
                 min_seg=6.0, max_seg=15.0, umbral=0.008, probar_con=None,
                 log=print, on_estado=None):
        self.idioma = idioma
        self.modelo_nombre = ajustar_modelo(modelo, idioma, log)
        self.salida_fija = salida
        self.fuente = fuente
        self.marcas = marcas
        self.hilos = hilos or os.cpu_count() or 4
        self.beam = beam
        self.min_seg, self.max_seg, self.umbral = min_seg, max_seg, umbral
        self.probar_con = probar_con
        self.log = log
        self.on_estado = on_estado or (lambda estado: None)
        self.ruta = None
        self.estado = "inactivo"      # inactivo | cargando | activo | deteniendo
        self.error = None
        self._modelo = None
        self._hilo = None
        self._captura = None
        self._parar = threading.Event()

    @property
    def activo(self):
        return self._hilo is not None and self._hilo.is_alive()

    def _set_estado(self, estado):
        self.estado = estado
        try:
            self.on_estado(estado)
        except Exception:
            pass

    def iniciar(self):
        if self.activo:
            return
        self.error = None
        self._parar.clear()
        self._set_estado("cargando")
        self._hilo = threading.Thread(target=self._ejecutar, daemon=True)
        self._hilo.start()

    def detener(self, esperar=False):
        if not self.activo:
            return
        self._parar.set()
        if self.estado == "activo":
            self._set_estado("deteniendo")
        if self._captura:
            self._captura.detener()
        if esperar:
            self._hilo.join()

    def _ejecutar(self):
        try:
            if self._modelo is None:
                self._modelo = cargar_modelo(self.modelo_nombre, self.hilos, self.log)
            if self._parar.is_set():
                return
            self._bucle()
        except Exception as e:                       # mostrar, no morir en silencio
            self.error = str(e) or e.__class__.__name__
            self.log(f"ERROR: {self.error}")
        finally:
            self._captura = None
            self._set_estado("inactivo")

    def _transcribir(self, audio, contexto):
        segmentos, _ = self._modelo.transcribe(
            audio, language=self.idioma, beam_size=self.beam, vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
            initial_prompt=contexto or None, condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segmentos).strip()

    def _bucle(self):
        self.ruta = ruta_libre(ruta_salida(self.salida_fija))
        cola = queue.Queue()
        self._captura = crear_captura(self.fuente, self.probar_con)
        self._captura.iniciar(cola)
        self._set_estado("activo")
        self.log("=" * 60)
        self.log(" Escuchando el audio del sistema. Reproduce lo que quieras.")
        self.log(f" Guardando en: {self.ruta}")
        self.log("=" * 60)

        buffer = np.zeros(0, dtype=np.float32)
        inicio_buffer = 0.0
        contexto = ""
        cerrado = False              # la captura ya terminó (llegó el None)
        avisado_atraso = False
        hubo_audio = False

        with open(self.ruta, "a", encoding="utf-8") as f:
            while not (cerrado and len(buffer) == 0):
                if not cerrado:
                    try:
                        datos = cola.get(timeout=0.5)
                    except queue.Empty:
                        datos = b""
                    trozos = []
                    while datos is not None:
                        if datos:
                            trozos.append(datos)
                        try:
                            datos = cola.get_nowait()
                        except queue.Empty:
                            break
                    if datos is None:
                        cerrado = True
                    if trozos:
                        hubo_audio = True
                        nuevo = np.frombuffer(b"".join(trozos), dtype=np.int16)
                        buffer = np.concatenate(
                            [buffer, nuevo.astype(np.float32) / 32768.0])

                # Avisar si la transcripción va más lenta que el audio
                atraso = len(buffer) / RATE
                if atraso > 3 * self.max_seg and not avisado_atraso:
                    self.log(f"Aviso: ~{atraso:.0f} s de atraso. Usa un modelo más "
                             "pequeño (tiny.en) o --beam 1.")
                    avisado_atraso = True
                elif atraso < self.max_seg:
                    avisado_atraso = False

                corte = buscar_corte(buffer, self.min_seg, self.max_seg, self.umbral)
                if corte is None and cerrado:
                    corte = len(buffer)          # al cerrar, vaciar lo que quede
                if corte is None:
                    continue

                fragmento, buffer = buffer[:corte], buffer[corte:]
                t0 = inicio_buffer
                inicio_buffer += len(fragmento) / RATE

                if np.sqrt(np.mean(fragmento ** 2)) < SILENCIO_ABS:
                    continue

                texto = self._transcribir(fragmento, contexto)
                if not texto:
                    continue
                contexto = " ".join((contexto + " " + texto).split()[-40:])
                linea = f"[{fmt_tiempo(t0)}] {texto}" if self.marcas else texto
                self.log(linea)
                f.write(linea + "\n")
                f.flush()

        err = self._captura.error() if self._captura else None
        if err and not self._parar.is_set():
            self.error = f"La captura de audio falló: {err}"
            self.log(f"ERROR: {self.error}")
        elif not hubo_audio and not self._parar.is_set():
            self.error = "No llegó audio. Revisa --fuente / --listar-fuentes."
            self.log(f"ERROR: {self.error}")
        self.log(f"Detenido. Texto guardado en: {self.ruta}")


# --------------------------------------------------------------------------
# Modos de línea de comandos
# --------------------------------------------------------------------------
def modo_archivo(args):
    modelo_nombre = ajustar_modelo(args.modelo, args.idioma)
    modelo = cargar_modelo(modelo_nombre, args.hilos)
    salida = ruta_libre(args.salida or os.path.splitext(args.archivo)[0] + ".txt")
    print(f"Transcribiendo {args.archivo} ...", flush=True)
    segmentos, _ = modelo.transcribe(args.archivo, language=args.idioma,
                                     beam_size=max(args.beam, 1), vad_filter=True,
                                     vad_parameters={"min_silence_duration_ms": 400})
    with open(salida, "w", encoding="utf-8") as f:
        for s in segmentos:
            linea = s.text.strip()
            if args.marcas:
                linea = f"[{fmt_tiempo(s.start)}] {linea}"
            print(linea, flush=True)
            f.write(linea + "\n")
    print(f"\nListo. Texto guardado en: {salida}")


def modo_vivo(args):
    t = Transcriptor(modelo=args.modelo, idioma=args.idioma, salida=args.salida,
                     fuente=args.fuente, marcas=args.marcas, hilos=args.hilos,
                     beam=args.beam, min_seg=args.min_seg, max_seg=args.max_seg,
                     umbral=args.umbral, probar_con=args.probar_con,
                     log=lambda m: print(m, flush=True))
    signal.signal(signal.SIGTERM, lambda *_: t.detener())
    t.iniciar()
    try:
        while t.activo:
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nDeteniendo (termino de transcribir lo capturado; "
              "Ctrl+C otra vez para salir ya)...", flush=True)
        t.detener()
        try:
            while t.activo:
                time.sleep(0.2)
        except KeyboardInterrupt:
            os._exit(1)
    if t.error:
        sys.exit(1)


def main():
    p = argparse.ArgumentParser(description="Transcribe en vivo el audio del sistema.")
    p.add_argument("--modelo", default="base.en",
                   help="tiny.en | base.en (por defecto) | small.en | distil-small.en "
                        "(con otro idioma se usa la versión multilingüe)")
    p.add_argument("--idioma", default="en", help="Idioma del audio (por defecto: en)")
    p.add_argument("--salida", help="Ruta del .txt (por defecto: ~/Transcripciones/...)")
    p.add_argument("--fuente", default="@DEFAULT_MONITOR@",
                   help="Fuente de captura (ver --listar-fuentes)")
    p.add_argument("--marcas", action="store_true", help="Agregar marcas de tiempo [mm:ss]")
    p.add_argument("--archivo", help="Transcribir un archivo de audio/video en vez de escuchar")
    p.add_argument("--listar-fuentes", action="store_true", help="Mostrar fuentes de audio")
    p.add_argument("--probar-con", metavar="ARCHIVO",
                   help="Prueba el modo en vivo reproduciendo un archivo en tiempo real")
    p.add_argument("--hilos", type=int, default=os.cpu_count() or 4, help="Hilos de CPU")
    p.add_argument("--beam", type=int, default=3, help="Precisión de búsqueda (1 = más rápido)")
    p.add_argument("--min-seg", type=float, default=6.0, help="Duración mínima de cada fragmento")
    p.add_argument("--max-seg", type=float, default=15.0, help="Duración máxima de cada fragmento")
    p.add_argument("--umbral", type=float, default=0.008,
                   help="Volumen máximo considerado silencio (se adapta si el audio es bajo)")
    args = p.parse_args()

    if args.listar_fuentes:
        listar_fuentes()
    elif args.archivo:
        modo_archivo(args)
    else:
        modo_vivo(args)


if __name__ == "__main__":
    main()
