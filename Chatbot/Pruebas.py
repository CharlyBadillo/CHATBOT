import json
import random
import os
import tkinter as tk
from tkinter import messagebox, Toplevel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sentence_transformers import SentenceTransformer, util
import unicodedata
import string
from datetime import datetime
import locale

# Rutas y variables
DIRECTORIO_CONOCIMIENTOS = "Conocimiento/"
DIRECTORIO_HISTORIAL = "Historial/"
RUTA_HISTORIAL = os.path.join(DIRECTORIO_HISTORIAL, "historial_conversacion.txt")
esperando_respuesta = None
nueva_respuesta = None
categorias = []

if not os.path.exists(DIRECTORIO_HISTORIAL):
    os.makedirs(DIRECTORIO_HISTORIAL)

# Guardar el historial
def guardar_en_historial(mensaje):
    with open(RUTA_HISTORIAL, "a", encoding="utf-8") as f:
        f.write(mensaje + "\n")

def normalizar_pregunta(pregunta):
    pregunta = pregunta.lower()
    pregunta = ''.join(c for c in unicodedata.normalize('NFD', pregunta) if unicodedata.category(c) != 'Mn')
    pregunta = pregunta.translate(str.maketrans('', '', string.punctuation))
    return pregunta

def cargar_conocimientos():
    conocimientos = {}
    if not os.path.exists(DIRECTORIO_CONOCIMIENTOS):
        os.makedirs(DIRECTORIO_CONOCIMIENTOS)
    for archivo in os.listdir(DIRECTORIO_CONOCIMIENTOS):
        if archivo.endswith(".json"):
            ruta = os.path.join(DIRECTORIO_CONOCIMIENTOS, archivo)
            try:
                with open(ruta, "r", encoding="utf-8") as f:
                    datos = json.load(f)
                    conocimientos.update(datos)
            except json.JSONDecodeError:
                print(f"Error al leer el archivo {archivo}")
    return conocimientos if conocimientos else {}

modelo_semantico = SentenceTransformer('all-MiniLM-L6-v2')

def guardar_conocimiento(pregunta, respuesta, categoria):
    ruta = os.path.join(DIRECTORIO_CONOCIMIENTOS, f"{categoria}.json")
    datos = {}
    if os.path.exists(ruta):
        try:
            with open(ruta, "r", encoding="utf-8") as f:
                datos = json.load(f)
        except json.JSONDecodeError:
            print(f"Error al leer {ruta}, creando nuevo archivo.")
    if pregunta in datos:
        if respuesta not in datos[pregunta]:
            datos[pregunta].append(respuesta)
    else:
        datos[pregunta] = [respuesta]
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=4, ensure_ascii=False)

def entrenar_modelo():
    global pipeline, embeddings_preguntas
    preguntas = list(preguntas_respuestas.keys())
    respuestas = [" ".join(resp) for resp in preguntas_respuestas.values()]
    embeddings_preguntas = modelo_semantico.encode(preguntas, convert_to_tensor=True)
    vectorizador = TfidfVectorizer()
    modelo = MultinomialNB()
    pipeline = make_pipeline(vectorizador, modelo)
    if preguntas:
        pipeline.fit(preguntas, respuestas)

def cargar_palabras_clave():
    try:
        with open("categorias_palabras_clave.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except:
        return {}

def asignar_categoria(pregunta):
    categorias_clave = cargar_palabras_clave()
    pregunta_normalizada = normalizar_pregunta(pregunta)
    for categoria, palabras in categorias_clave.items():
        for palabra in palabras:
            if palabra in pregunta_normalizada:
                return categoria
    return "respuesta agregada"

def responder(pregunta):
    global esperando_respuesta, nueva_respuesta, preguntas_respuestas
    pregunta = normalizar_pregunta(pregunta)

    if esperando_respuesta:
        nueva_respuesta = pregunta
        agregar_burbuja("Bot: ¡Gracias! He aprendido una nueva respuesta.\n", "bot")
        guardar_en_historial("Bot: ¡Gracias! He aprendido una nueva respuesta.")
        categoria = asignar_categoria(pregunta)

        # Guardar en conocimientos (pregunta → respuesta)
        guardar_conocimiento(esperando_respuesta, nueva_respuesta, categoria)

        # ✅ Guardar también en respuestas sugeridas (solo la respuesta)
        guardar_respuesta_sugerida(nueva_respuesta)

        # Recargar conocimientos y reentrenar
        preguntas_respuestas = cargar_conocimientos()
        entrenar_modelo()

        esperando_respuesta = None
        nueva_respuesta = None
        messagebox.showinfo("Aprendizaje", f"La respuesta ha sido guardada en '{categoria}'.")
        return

    # Si la pregunta ya existe en conocimientos
    if pregunta in preguntas_respuestas:
        return random.choice(preguntas_respuestas[pregunta])

    # Buscar similitud semántica
    pregunta_embedding = modelo_semantico.encode(pregunta, convert_to_tensor=True)
    similitudes = util.cos_sim(pregunta_embedding, embeddings_preguntas)[0]
    indice_max = similitudes.argmax().item()
    similitud_max = similitudes[indice_max].item()

    if similitud_max > 0.7:
        pregunta_mas_parecida = list(preguntas_respuestas.keys())[indice_max]
        return random.choice(preguntas_respuestas[pregunta_mas_parecida])
    
    # Si no se encuentra respuesta
    agregar_burbuja(f"Bot: No sé la respuesta. ¿Cómo debería responder a '{pregunta}'?\n", "bot")
    guardar_en_historial(f"Bot: No sé la respuesta. ¿Cómo debería responder a '{pregunta}'?")
    esperando_respuesta = pregunta

def guardar_respuesta_sugerida(respuesta):
    ruta = "respuestas_sugeridas.json"
    sugeridas = []
    if os.path.exists(ruta):
        try:
            with open(ruta, "r", encoding="utf-8") as f:
                sugeridas = json.load(f)
        except json.JSONDecodeError:
            print("Error al leer el archivo respuestas_sugeridas.json")
    if respuesta not in sugeridas:
        sugeridas.append(respuesta)
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(sugeridas, f, indent=4, ensure_ascii=False)
        print(f"✅ Guardada en respuestas_sugeridas: {respuesta}")
    else:
        print(f"⚠️ Ya estaba guardada: {respuesta}")

def enviar_mensaje(event=None):
    entrada_usuario = entrada_texto.get().strip()
    if entrada_usuario:
        hora = datetime.now().strftime("[%H:%M]")
        mensaje_usuario = f"{hora} Tú: {entrada_usuario}"
        agregar_burbuja(mensaje_usuario, "usuario")
        guardar_en_historial(mensaje_usuario)

        respuesta = responder(entrada_usuario)
        if respuesta:
            hora_respuesta = datetime.now().strftime("[%H:%M]")
            mensaje_bot = f"{hora_respuesta} Bot: {respuesta}"
            agregar_burbuja(mensaje_bot, "bot")
            guardar_en_historial(mensaje_bot)

        entrada_texto.delete(0, tk.END)

def mostrar_historial():
    if not os.path.exists(RUTA_HISTORIAL):
        messagebox.showinfo("Historial", "Aún no hay historial guardado.")
        return

    with open(RUTA_HISTORIAL, "r", encoding="utf-8") as f:
        contenido = f.read()

    ventana_historial = Toplevel(ventana)
    ventana_historial.title("Historial de conversación")
    ventana_historial.geometry("600x500")
    ventana_historial.configure(bg=color_fondo)
    ventana_historial.iconbitmap("Icono.ico")

    frame_historial = tk.Frame(ventana_historial, bg=color_fondo)
    frame_historial.pack(fill="both", expand=True, padx=10, pady=(10, 5))

    scrollbar = tk.Scrollbar(frame_historial)
    texto_historial = tk.Text(frame_historial, wrap="word", font=fuente, yscrollcommand=scrollbar.set,
                              bg=color_entrada, fg=color_texto, relief="groove", bd=2)
    scrollbar.config(command=texto_historial.yview)
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    texto_historial.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    texto_historial.insert(tk.END, contenido)
    texto_historial.config(state="disabled")

def mostrar_ayuda():
    ayuda_texto = (
        "Propósito principal:\n\n"
        "   - Bot: Mi propósito es ayudarte a resolver todas las dudas que tengas sobre tus estudios.\n\n"
        "¿Qué preguntar?:\n\n"
        "   - Bot: Puedes preguntarme cosas básicas acerca de cualquier carrera.\n"
        "       - Ejemplos:\n"
        "           • ¿Qué es una variable?\n"
        "           • ¿Qué es una base de datos?\n"
        "           • ¿Qué es un sensor y cómo funciona?\n"
        "           • ¿Qué es un microcontrolador?\n\n"
        "Instrucciones de uso:\n\n"
        "   - Escribe una pregunta y pulsa Enter o haz clic en 'Enviar'.\n"
        "   - Si el bot no conoce la respuesta, podrás enseñársela.\n"
        "   - Usa 'Ver Historial' para revisar tus conversaciones.\n"
        "   - ¡Explora libremente y entrena a tu asistente!\n\n"
        "Explicación de objetos:\n\n"
        "   Botones:\n"
        "       - 'Enviar': Envía tu mensaje al bot.\n"
        "       - 'Ver Historial': Muestra las conversaciones guardadas.\n"
        "       - 'Borrar Historial': Borra el historial almacenado.\n\n"
        "   Áreas:\n"
        "       - Área de texto: Muestra la conversación.\n"
        "       - Campo de texto: Lugar donde escribes tus preguntas.\n"
    )

    ventana_ayuda = Toplevel(ventana)
    ventana_ayuda.title("Ayuda del ChatBot")
    ventana_ayuda.geometry("650x500")
    ventana_ayuda.configure(bg=color_fondo)
    ventana_ayuda.iconbitmap("Icono.ico")

    frame_texto = tk.Frame(ventana_ayuda, bg=color_fondo)
    frame_texto.pack(expand=True, fill="both", padx=10, pady=10)

    scrollbar = tk.Scrollbar(frame_texto)
    texto_ayuda = tk.Text(
        frame_texto,
        wrap="word",
        font=fuente,
        yscrollcommand=scrollbar.set,
        bg=color_entrada,
        fg=color_texto,
        relief="groove",
        bd=2
    )
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    texto_ayuda.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    texto_ayuda.insert(tk.END, ayuda_texto)
    texto_ayuda.config(state="disabled")

def saludo_inicial():
    dias = {
        "Monday": "Lunes",
        "Tuesday": "Martes",
        "Wednesday": "Miércoles",
        "Thursday": "Jueves",
        "Friday": "Viernes",
        "Saturday": "Sábado",
        "Sunday": "Domingo"
    }

    meses = {
        "January": "enero",
        "February": "febrero",
        "March": "marzo",
        "April": "abril",
        "May": "mayo",
        "June": "junio",
        "July": "julio",
        "August": "agosto",
        "September": "septiembre",
        "October": "octubre",
        "November": "noviembre",
        "December": "diciembre"
    }

    fecha_actual = datetime.now()
    dia = dias[fecha_actual.strftime("%A")]
    mes = meses[fecha_actual.strftime("%B")]
    fecha_formateada = f"{dia} {fecha_actual.day} de {mes} de {fecha_actual.year}"

    encabezado = f"Fecha: [{fecha_formateada}]"
    agregar_burbuja(encabezado, "bot")
    guardar_en_historial(encabezado)

    saludo = "Bot: ¡Hola! Soy tu asistente virtual de escritorio. ¿Cómo puedo ayudarte?"
    agregar_burbuja(saludo, "bot")
    guardar_en_historial(saludo)

def agregar_burbuja(texto, remitente="bot"):
    frame_mensaje = tk.Frame(scrollable_frame, bg=color_fondo)
    color_burbuja = "#d1e7dd" if remitente == "usuario" else "#e2e3e5"
    justificacion = "w" if remitente == "usuario" else "e"
    anchor_frame = "w" if remitente == "usuario" else "e"

    burbuja = tk.Label(
        frame_mensaje,
        text=texto,
        bg=color_burbuja,
        fg=color_texto,
        font=fuente,
        wraplength=500,
        justify="left",
        padx=10,
        pady=5,
        bd=1,
        relief="solid"
    )

    burbuja.pack(anchor=justificacion)
    frame_mensaje.pack(fill="x", pady=3, padx=10, anchor=anchor_frame)
    canvas.update_idletasks()
    canvas.yview_moveto(1.0)

#  Carga de conocimiento y entrenamiento
preguntas_respuestas = cargar_conocimientos()
entrenar_modelo()

# Interfaz
ventana = tk.Tk()
ventana.iconbitmap("Icono.ico")
ventana.title("ChatBot")
ventana.geometry("800x600")
ventana.configure(bg="#aacce7")

# Estilos
fuente = ("Calibri", 12)
color_fondo = "#aacce7"
color_entrada = "#ffffff"
color_texto = "#1a1a1a"
color_boton = "#2a6ebb"
color_bot = "#003366"
color_usuario = "#556B2F"

# Nuevo marco de chat con burbujas
frame_chat = tk.Frame(ventana, bg=color_fondo)
frame_chat.pack(padx=10, pady=10, fill="both", expand=True)

canvas = tk.Canvas(frame_chat, bg=color_fondo, highlightthickness=0)
scrollbar = tk.Scrollbar(frame_chat, orient="vertical", command=canvas.yview)
scrollable_frame = tk.Frame(canvas, bg=color_fondo)

scrollable_frame.bind(
    "<Configure>",
    lambda e: canvas.configure(
        scrollregion=canvas.bbox("all")
    )
)

canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
canvas.configure(yscrollcommand=scrollbar.set)

canvas.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")

# Entrada y botones
frame_inferior = tk.Frame(ventana, bg=color_fondo)
frame_inferior.pack(fill="x", padx=10, pady=5)

entrada_texto = tk.Entry(frame_inferior, font=fuente, bg=color_entrada, fg=color_texto)
entrada_texto.pack(side=tk.LEFT, fill="x", expand=True, padx=(0, 5))
entrada_texto.bind("<Return>", enviar_mensaje)

boton_enviar = tk.Button(frame_inferior, text="Enviar", font=fuente, bg=color_boton,
                         fg="white", command=enviar_mensaje, width=10)
boton_enviar.pack(side=tk.LEFT)

frame_botones = tk.Frame(ventana, bg=color_fondo)
frame_botones.pack(pady=5)

boton_historial = tk.Button(frame_botones, text="Ver Historial", font=fuente,
                            bg=color_boton, fg="white", command=mostrar_historial, width=15)
boton_historial.pack(side=tk.LEFT, padx=10)

boton_ayuda = tk.Button(frame_botones, text="Ayuda", font=fuente,
                        bg=color_boton, fg="white", command=mostrar_ayuda, width=10)
boton_ayuda.pack(side=tk.LEFT, padx=10)

saludo_inicial()
ventana.mainloop()