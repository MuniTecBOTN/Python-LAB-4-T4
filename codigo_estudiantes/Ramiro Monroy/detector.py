
import cv2
import numpy as np
import time
import os
from datetime import datetime
from ultralytics import YOLO

# ==============================================
# VISION AI PRO 3.0
# ==============================================

MODELO = "yolo11s.pt"

modelo = YOLO(MODELO)

confianza_minima = 0.30
resolucion = 640
mostrar_personas = True

ANCHO = 640
ALTO = 480
PANEL = 320

VENTANA = "VISION AI PRO 3.0"

FUENTE = cv2.FONT_HERSHEY_SIMPLEX

FONDO = (24, 19, 15)
TARJETA = (48, 37, 28)
BLANCO = (245, 245, 245)
GRIS = (170, 160, 150)
VERDE = (153, 211, 52)
AZUL = (248, 189, 56)

os.makedirs("capturas", exist_ok=True)

# ==============================================
# TRADUCCION DE OBJETOS
# ==============================================

nombres = [
    "Persona", "Bicicleta", "Automovil",
    "Motocicleta", "Avion", "Autobus",
    "Tren", "Camion", "Barco",
    "Semaforo", "Hidrante", "Senal de alto",
    "Parquimetro", "Banco", "Pajaro",
    "Gato", "Perro", "Caballo", "Oveja",
    "Vaca", "Elefante", "Oso", "Cebra",
    "Jirafa", "Mochila", "Paraguas",
    "Bolso", "Corbata", "Maleta",
    "Frisbee", "Esquis", "Snowboard",
    "Pelota", "Cometa", "Bate",
    "Guante de beisbol", "Patineta",
    "Tabla de surf", "Raqueta",
    "Botella", "Copa", "Taza",
    "Tenedor", "Cuchillo", "Cuchara",
    "Tazon", "Banano", "Manzana",
    "Sandwich", "Naranja", "Brocoli",
    "Zanahoria", "Hot dog", "Pizza",
    "Dona", "Pastel", "Silla",
    "Sofa", "Planta", "Cama",
    "Mesa", "Inodoro", "Televisor",
    "Computadora", "Raton",
    "Control remoto", "Teclado",
    "Celular", "Microondas", "Horno",
    "Tostadora", "Lavaplatos",
    "Refrigerador", "Libro", "Reloj",
    "Florero", "Tijeras", "Peluche",
    "Secador de cabello", "Cepillo dental"
]

colores = [
    (153, 211, 52),
    (248, 189, 56),
    (36, 191, 251),
    (220, 120, 230),
    (100, 150, 255),
    (220, 230, 80),
    (180, 100, 255)
]

# ==============================================
# FUNCIONES GRAFICAS
# ==============================================

def texto(img, contenido, x, y,
          escala=0.5, color=BLANCO, grosor=1):

    cv2.putText(
        img,
        contenido,
        (x, y),
        FUENTE,
        escala,
        color,
        grosor,
        cv2.LINE_AA
    )


def dibujar_recuadro(img, coordenadas,
                     nombre, confianza, color):

    x1, y1, x2, y2 = coordenadas

    # Recuadro delgado
    cv2.rectangle(
        img,
        (x1, y1),
        (x2, y2),
        color,
        1,
        cv2.LINE_AA
    )

    largo = min(
        20,
        max(1, (x2 - x1) // 3),
        max(1, (y2 - y1) // 3)
    )

    # Esquinas profesionales
    esquinas = [
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1)
    ]

    for x, y, dx, dy in esquinas:

        cv2.line(
            img,
            (x, y),
            (x + largo * dx, y),
            color, 3, cv2.LINE_AA
        )

        cv2.line(
            img,
            (x, y),
            (x, y + largo * dy),
            color, 3, cv2.LINE_AA
        )

    etiqueta = f"{nombre} {confianza * 100:.0f}%"

    (ancho, alto), _ = cv2.getTextSize(
        etiqueta, FUENTE, 0.48, 1
    )

    x = max(0, min(x1, img.shape[1] - ancho - 12))
    y = y1 - 5

    if y - alto - 10 < 0:
        y = min(img.shape[0] - 1, y1 + alto + 15)

    cv2.rectangle(
        img,
        (x, y - alto - 10),
        (x + ancho + 12, y),
        color,
        -1
    )

    texto(
        img, etiqueta,
        x + 6, y - 5,
        0.48, (15, 15, 15), 1
    )


# ==============================================
# ACTIVAR CAMARA
# ==============================================

camara = cv2.VideoCapture(0)

camara.set(cv2.CAP_PROP_FRAME_WIDTH, ANCHO)
camara.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO)

if not camara.isOpened():
    camara.release()
    print("ERROR: No se pudo abrir la camara.")
    raise SystemExit

cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL)
cv2.resizeWindow(VENTANA, 1000, 620)

pausado = False
fps = 0
interfaz = None
mensaje = ""
tiempo_mensaje = 0

print("====================================")
print("       VISION AI PRO 3.0")
print("====================================")
print("Q / ESC : Salir")
print("P       : Pausar")
print("S       : Guardar captura")
print("+       : Aumentar confianza minima")
print("-       : Reducir confianza minima")
print("R       : Cambiar resolucion")
print("H       : Ocultar o mostrar personas")
print("====================================")

# ==============================================
# PROCESAMIENTO PRINCIPAL
# ==============================================

try:

    while True:

        if not pausado:

            inicio = time.perf_counter()

            correcto, frame = camara.read()

            if not correcto:
                print("No se pudo leer la camara.")
                break

            frame = cv2.resize(frame, (ANCHO, ALTO))

            # Detectar objetos sobre imagen original
            resultado = modelo.predict(
                source=frame,
                imgsz=resolucion,
                conf=confianza_minima,
                iou=0.50,
                device="cpu",
                max_det=50,
                verbose=False
            )[0]

            objetos = []
            resumen = {}

            # ==================================
            # ANALIZAR DETECCIONES
            # ==================================

            for caja in resultado.boxes:

                clase = int(caja.cls[0])
                confianza = float(caja.conf[0])

                if clase == 0 and not mostrar_personas:
                    continue

                x1, y1, x2, y2 = map(
                    int, caja.xyxy[0].tolist()
                )

                x1 = max(0, min(ANCHO - 1, x1))
                y1 = max(0, min(ALTO - 1, y1))
                x2 = max(0, min(ANCHO - 1, x2))
                y2 = max(0, min(ALTO - 1, y2))

                if x2 <= x1 or y2 <= y1:
                    continue

                nombre = nombres[clase]
                color = colores[clase % len(colores)]

                objetos.append({
                    "nombre": nombre,
                    "confianza": confianza,
                    "color": color,
                    "caja": (x1, y1, x2, y2)
                })

                # Agrupar objetos por categoria
                if nombre not in resumen:

                    resumen[nombre] = {
                        "cantidad": 0,
                        "confianza": 0,
                        "color": color
                    }

                resumen[nombre]["cantidad"] += 1

                resumen[nombre]["confianza"] = max(
                    resumen[nombre]["confianza"],
                    confianza
                )

            # Dibujar primero detecciones menos confiables
            objetos.sort(
                key=lambda obj: obj["confianza"]
            )

            for objeto in objetos:

                dibujar_recuadro(
                    frame,
                    objeto["caja"],
                    objeto["nombre"],
                    objeto["confianza"],
                    objeto["color"]
                )

            # Calcular FPS
            duracion = time.perf_counter() - inicio

            fps_actual = 1 / max(duracion, 0.001)

            fps = (
                fps * 0.8 + fps_actual * 0.2
                if fps > 0 else fps_actual
            )

            # ==================================
            # INTERFAZ PROFESIONAL
            # ==================================

            ancho_total = ANCHO + PANEL + 30
            alto_total = ALTO + 130

            interfaz = np.zeros(
                (alto_total, ancho_total, 3),
                dtype=np.uint8
            )

            interfaz[:] = FONDO

            # Encabezado
            cv2.rectangle(
                interfaz,
                (0, 0),
                (ancho_total, 65),
                TARJETA, -1
            )

            texto(
                interfaz, "VISION AI",
                18, 30, 0.9, BLANCO, 2
            )

            texto(
                interfaz, "PRO",
                185, 30, 0.75, AZUL, 2
            )

            texto(
                interfaz,
                "SISTEMA DE VISION ARTIFICIAL",
                20, 51, 0.43, GRIS
            )

            cv2.circle(
                interfaz,
                (ancho_total - 150, 28),
                5, VERDE, -1
            )

            texto(
                interfaz,
                "EN DIRECTO",
                ancho_total - 137,
                33, 0.55, VERDE
            )

            # Video principal
            interfaz[
                75:75 + ALTO,
                10:10 + ANCHO
            ] = frame

            cv2.rectangle(
                interfaz,
                (9, 74),
                (ANCHO + 10, ALTO + 75),
                (65, 65, 65), 1
            )

            # Panel lateral
            px = ANCHO + 20

            cv2.rectangle(
                interfaz,
                (px, 75),
                (px + PANEL, 75 + ALTO),
                TARJETA, -1
            )

            texto(
                interfaz,
                "OBJETOS DETECTADOS",
                px + 15, 103,
                0.55, GRIS
            )

            texto(
                interfaz,
                f"{len(objetos):02d}",
                px + 15, 155,
                1.65, BLANCO, 3
            )

            texto(
                interfaz,
                f"{len(resumen)} categorias",
                px + 110, 151,
                0.48, GRIS
            )

            cv2.line(
                interfaz,
                (px + 15, 170),
                (px + PANEL - 15, 170),
                (80, 80, 80), 1
            )

            # Ordenar categorias por confianza
            lista = sorted(
                resumen.items(),
                key=lambda item: item[1]["confianza"],
                reverse=True
            )

            if not lista:

                texto(
                    interfaz,
                    "Buscando objetos...",
                    px + 15, 210,
                    0.55, GRIS
                )

            for i, (nombre, datos) in enumerate(lista[:5]):

                y = 198 + i * 43

                color = datos["color"]
                confianza = datos["confianza"]
                cantidad = datos["cantidad"]

                cv2.circle(
                    interfaz,
                    (px + 18, y - 4),
                    4, color, -1
                )

                etiqueta = f"{nombre} x{cantidad}"

                texto(
                    interfaz,
                    etiqueta,
                    px + 29, y,
                    0.45, BLANCO
                )

                texto(
                    interfaz,
                    f"{confianza * 100:.0f}%",
                    px + PANEL - 60, y,
                    0.45, color
                )

                # Barra de confianza
                cv2.rectangle(
                    interfaz,
                    (px + 15, y + 10),
                    (px + PANEL - 15, y + 15),
                    (75, 75, 75), -1
                )

                progreso = int(
                    (PANEL - 30) * confianza
                )

                cv2.rectangle(
                    interfaz,
                    (px + 15, y + 10),
                    (px + 15 + progreso, y + 15),
                    color, -1
                )

            if len(lista) > 5:

                texto(
                    interfaz,
                    f"+ {len(lista) - 5} categorias",
                    px + 15, 412,
                    0.42, GRIS
                )

            cv2.line(
                interfaz,
                (px + 15, 425),
                (px + PANEL - 15, 425),
                (80, 80, 80), 1
            )

            texto(
                interfaz,
                "RENDIMIENTO DEL SISTEMA",
                px + 15, 448,
                0.43, GRIS
            )

            texto(
                interfaz,
                f"FPS: {fps:.1f}",
                px + 15, 473,
                0.55, VERDE
            )

            texto(
                interfaz,
                f"Modelo: {MODELO}",
                px + 15, 496,
                0.45, BLANCO
            )

            texto(
                interfaz,
                f"Confianza minima: {confianza_minima * 100:.0f}%",
                px + 15, 519,
                0.45, BLANCO
            )

            texto(
                interfaz,
                f"Resolucion: {resolucion} | CPU",
                px + 15, 541,
                0.45, GRIS
            )

            # Controles inferiores
            texto(
                interfaz,
                "Q / ESC: Salir | P: Pausar | S: Captura",
                15, 578,
                0.44, GRIS
            )

            texto(
                interfaz,
                "+/-: Confianza | R: Resolucion | H: Personas",
                15, 598,
                0.44, GRIS
            )

            texto(
                interfaz,
                "VERSION 3.0",
                ancho_total - 115,
                598, 0.42, AZUL
            )

        if interfaz is None:
            break

        pantalla = interfaz.copy()

        # ======================================
        # PAUSA Y NOTIFICACIONES
        # ======================================

        if pausado:

            cv2.rectangle(
                pantalla,
                (150, 260),
                (500, 325),
                FONDO, -1
            )

            texto(
                pantalla,
                "CAMARA PAUSADA",
                185, 299,
                0.8, BLANCO, 2
            )

        if mensaje and time.time() < tiempo_mensaje:

            cv2.rectangle(
                pantalla,
                (20, 90),
                (620, 123),
                FONDO, -1
            )

            texto(
                pantalla,
                mensaje,
                30, 112,
                0.5, VERDE
            )

        cv2.imshow(VENTANA, pantalla)

        tecla = cv2.waitKey(1) & 0xFF

        # ======================================
        # CONTROLES DEL TECLADO
        # ======================================

        if tecla in (ord("q"), ord("Q"), 27):
            break

        elif tecla in (ord("p"), ord("P")):

            pausado = not pausado

        elif tecla in (ord("+"), ord("=")):

            confianza_minima = min(
                0.90, round(confianza_minima + 0.05, 2)
            )

            mensaje = (
                f"Confianza minima: {confianza_minima * 100:.0f}%"
            )

            tiempo_mensaje = time.time() + 2

        elif tecla in (ord("-"), ord("_")):

            confianza_minima = max(
                0.10, round(confianza_minima - 0.05, 2)
            )

            mensaje = (
                f"Confianza minima: {confianza_minima * 100:.0f}%"
            )

            tiempo_mensaje = time.time() + 2

        elif tecla in (ord("r"), ord("R")):

            opciones = [320, 480, 640]

            indice = opciones.index(resolucion)

            resolucion = opciones[
                (indice + 1) % len(opciones)
            ]

            mensaje = f"Resolucion cambiada a {resolucion}"

            tiempo_mensaje = time.time() + 2

        elif tecla in (ord("h"), ord("H")):

            mostrar_personas = not mostrar_personas

            mensaje = (
                "Deteccion de personas activada"
                if mostrar_personas
                else "Deteccion de personas desactivada"
            )

            tiempo_mensaje = time.time() + 2

        elif tecla in (ord("s"), ord("S")):

            fecha = datetime.now().strftime(
                "%Y%m%d_%H%M%S_%f"
            )

            ruta = f"capturas/deteccion_{fecha}.jpg"

            if cv2.imwrite(ruta, pantalla):

                mensaje = "Captura guardada correctamente"
                print(f"Captura guardada: {ruta}")

            else:

                mensaje = "Error al guardar captura"

            tiempo_mensaje = time.time() + 2

        try:

            if cv2.getWindowProperty(
                VENTANA,
                cv2.WND_PROP_VISIBLE
            ) < 1:
                break

        except cv2.error:
            break

except KeyboardInterrupt:

    print("Sistema detenido.")

finally:

    camara.release()
    cv2.destroyAllWindows()

    print("Camara cerrada correctamente.")
