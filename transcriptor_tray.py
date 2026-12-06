"""
Transcriptor en vivo - icono de bandeja (Windows)
-------------------------------------------------
Un icono junto al reloj para activar y desactivar la transcripción cuando quieras:

  - Clic izquierdo (o Ctrl+Alt+T): activar / desactivar
  - Clic derecho: menú (abrir transcripción, abrir carpeta, salir)

Gris = apagado · Ámbar = cargando modelo · Verde = escuchando.
Cada vez que lo activas se crea un .txt nuevo en  Documentos del usuario\\Transcripciones.
"""

import ctypes
import os
import sys
import threading

LOG_DIR = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")),
                       "TranscriptorVivo")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "log.txt")

# Sin consola (--windowed) stdout/stderr no existen: mandarlos a un log.
if sys.stdout is None or sys.stderr is None:
    _log = open(LOG_FILE, "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or _log
    sys.stderr = sys.stderr or _log

import pystray                                   # noqa: E402
from PIL import Image, ImageDraw                 # noqa: E402

import transcriptor as tv                        # noqa: E402

COLORES = {"inactivo": (110, 110, 110), "cargando": (230, 160, 20),
           "deteniendo": (230, 160, 20), "activo": (40, 190, 80)}
TEXTOS = {"inactivo": "apagado", "cargando": "cargando modelo...",
          "deteniendo": "terminando...", "activo": "escuchando"}


def icono(estado):
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((4, 4, 60, 60), fill=COLORES.get(estado, (110, 110, 110)))
    # micrófono simple
    d.rounded_rectangle((26, 14, 38, 36), radius=6, fill="white")
    d.arc((20, 24, 44, 46), 0, 180, fill="white", width=3)
    d.line((32, 46, 32, 52), fill="white", width=3)
    d.line((26, 52, 38, 52), fill="white", width=3)
    return img


def instancia_unica():
    """Evita abrir dos iconos a la vez (mutex con nombre)."""
    k32 = ctypes.windll.kernel32
    h = k32.CreateMutexW(None, False, "Local\\TranscriptorVivoTray")
    if k32.GetLastError() == 183:                # ERROR_ALREADY_EXISTS
        return None
    return h


def main():
    mutex = instancia_unica()
    if mutex is None:
        return

    estado_icono = {}

    def log(msg):
        print(msg, flush=True)

    def al_cambiar(estado):
        ic = estado_icono.get("icon")
        if not ic:
            return
        ic.icon = icono(estado)
        ic.title = f"Transcriptor: {TEXTOS[estado]}"
        ic.update_menu()
        if estado == "activo":
            ic.notify(f"Escuchando. Texto en:\n{t.ruta}", "Transcriptor activado")
        elif estado == "inactivo":
            if t.error:
                ic.notify(t.error, "Transcriptor: error")
            elif t.ruta:
                ic.notify("Guardado en:\n" + t.ruta, "Transcriptor apagado")

    t = tv.Transcriptor(modelo=os.environ.get("TV_MODELO", "base.en"),
                        idioma=os.environ.get("TV_IDIOMA", "en"),
                        log=log, on_estado=al_cambiar)

    def alternar(*_):
        if t.estado == "inactivo":
            t.iniciar()
        elif t.estado in ("cargando", "activo"):
            t.detener()

    def abrir_txt(*_):
        if t.ruta and os.path.exists(t.ruta):
            os.startfile(t.ruta)

    def abrir_carpeta(*_):
        os.makedirs(tv.CARPETA_SALIDA, exist_ok=True)
        os.startfile(tv.CARPETA_SALIDA)

    def salir(ic, *_):
        t.detener(esperar=True)
        ic.stop()

    menu = pystray.Menu(
        pystray.MenuItem(
            lambda _: "Desactivar" if t.estado in ("cargando", "activo") else "Activar",
            alternar, default=True,
            enabled=lambda _: t.estado != "deteniendo"),
        pystray.MenuItem("Abrir transcripción actual", abrir_txt,
                         enabled=lambda _: bool(t.ruta)),
        pystray.MenuItem("Abrir carpeta de transcripciones", abrir_carpeta),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Salir", salir))

    ic = pystray.Icon("TranscriptorVivo", icono("inactivo"),
                      "Transcriptor: apagado", menu)
    estado_icono["icon"] = ic

    # Atajo global Ctrl+Alt+T
    def hotkey():
        u32 = ctypes.windll.user32
        if not u32.RegisterHotKey(None, 1, 0x0001 | 0x0002 | 0x4000, 0x54):
            log("No se pudo registrar Ctrl+Alt+T (¿en uso?).")
            return
        msg = ctypes.wintypes.MSG()
        while u32.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
            if msg.message == 0x0312:            # WM_HOTKEY
                alternar()

    import ctypes.wintypes                       # noqa: F401
    threading.Thread(target=hotkey, daemon=True).start()

    ic.run()


if __name__ == "__main__":
    main()
