import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from datetime import datetime
from pathlib import Path

import queue
from time import perf_counter

from controlador_sessio_portable import ControladorSessio
from monitor_recursos import MonitorRecursos
from requisits_equip import comprovar_requisits

import estil_gui as e


class Aplicacio:

    def __init__(self, finestra):

        self.finestra = finestra

        finestra.title("PrototipASR V2")
        finestra.geometry(
            f"{e.AMPLADA_FINESTRA}x{e.ALCADA_FINESTRA}"
        )
        finestra.minsize(
            e.AMPLADA_MINIMA,
            e.ALCADA_MINIMA
        )
        finestra.configure(bg=e.COLOR_FONS)

        self.crear_capcalera()
        self.crear_controls()
        self.crear_estat()
        self.crear_recursos()
        self.crear_transcripcio()

        self.controlador = ControladorSessio()

        self.monitor = MonitorRecursos()

        self.finestra.after(
            e.INTERVAL_RECURSOS_MS,
            self.actualitzar_recursos
        )
        self.inici_captura = None
        self.final_captura = None
        self.text_consolidat = ""
        self.text_provisional = ""
        self.tancament_pendent = False
        self.error_sessio = False

        self.boto_iniciar.configure(
            command=self.iniciar_sessio,
            state="normal"
        )

        self.boto_aturar.configure(
            command=self.aturar_sessio
        )

        self.boto_copiar.configure(
            command=self.copiar_text
        )

        self.boto_desar.configure(
            command=self.desar_text
        )

        self.requisits = None

        self.finestra.after(
            0,
            self.validar_equip_inicial
        )

        self.finestra.protocol(
            "WM_DELETE_WINDOW",
            self.tancar_aplicacio
        )

        self.finestra.after(
            e.INTERVAL_GUI_MS,
            self.actualitzar_gui
        )

    def crear_capcalera(self):

        cap = tk.Frame(
            self.finestra,
            bg=e.COLOR_FONS
        )
        cap.pack(
            fill="x",
            padx=e.MARGE_EXTERIOR,
            pady=(20, 12)
        )

        tk.Label(
            cap,
            text="PrototipASR V2",
            font=e.FONT_TITOL,
            fg=e.COLOR_TEXT,
            bg=e.COLOR_FONS
        ).pack(anchor="w")

        tk.Label(
            cap,
            text="Reconeixement automàtic de la parla",
            font=e.FONT_SUBTITOL,
            fg=e.GRIS_FOSC,
            bg=e.COLOR_FONS
        ).pack(anchor="w")

        tk.Label(
            cap,
            text="Whisper E52  |  CPU  |  Processament local",
            font=e.FONT_SUBTITOL,
            fg=e.GRIS_FOSC,
            bg=e.COLOR_FONS
        ).pack(anchor="w", pady=(4, 0))

        tk.Frame(
            self.finestra,
            bg=e.BLAU_CORPORATIU,
            height=3
        ).pack(fill="x", padx=e.MARGE_EXTERIOR)

    def crear_boto(self, pare, text, color, fg, actiu):

        boto = tk.Button(
            pare,
            text=text,
            font=e.FONT_BOTO,
            bg=color,
            fg=fg,
            activebackground=actiu,
            activeforeground=fg,
            disabledforeground=fg,
            relief="flat",
            bd=0,
            padx=18,
            pady=10,
            cursor="hand2"
        )

        boto.pack(
            side="left",
            padx=(0, e.SEPARACIO_CONTROLS)
        )

        return boto

    def crear_controls(self):

        controls = tk.Frame(
            self.finestra,
            bg=e.COLOR_FONS
        )

        controls.pack(
            fill="x",
            padx=e.MARGE_EXTERIOR,
            pady=(16, 8)
        )

        self.boto_iniciar = self.crear_boto(
            controls, "Iniciar",
            e.BLAU_CORPORATIU, e.BLANC,
            e.BLAU_ACTIU
        )

        self.boto_aturar = self.crear_boto(
            controls, "Aturar",
            e.VERMELL, e.BLANC,
            e.VERMELL_ACTIU
        )

        self.boto_copiar = self.crear_boto(
            controls, "Copiar text",
            e.GRIS_CLAR, e.NEGRE,
            e.GRIS_VORA
        )

        self.boto_desar = self.crear_boto(
            controls, "Desar text",
            e.GRIS_CLAR, e.NEGRE,
            e.GRIS_VORA
        )

        # Controls pendents de connectar al motor.
        for boto in (
            self.boto_iniciar,
            self.boto_aturar,
            self.boto_copiar,
            self.boto_desar
        ):
            boto.configure(state="disabled")

    def crear_estat(self):

        marc = tk.Frame(
            self.finestra,
            bg=e.COLOR_FONS
        )

        marc.pack(
            fill="x",
            padx=e.MARGE_EXTERIOR,
            pady=(4, 8)
        )

        self.indicador = tk.Canvas(
            marc,
            width=16,
            height=16,
            bg=e.COLOR_FONS,
            highlightthickness=0
        )

        self.indicador.pack(side="left")

        self.punt_estat = self.indicador.create_oval(
            3, 3, 13, 13,
            fill=e.GRIS_MITJA,
            outline=""
        )

        self.estat = tk.Label(
            marc,
            text="Preparat per iniciar",
            font=e.FONT_ESTAT,
            fg=e.COLOR_TEXT,
            bg=e.COLOR_FONS
        )
        self.estat.pack(side="left", padx=6)

        self.temps = tk.Label(
            marc,
            text="00:00",
            font=e.FONT_ESTAT,
            fg=e.GRIS_FOSC,
            bg=e.COLOR_FONS
        )
        self.temps.pack(side="right")

    def crear_transcripcio(self):

        marc = tk.Frame(
            self.finestra,
            bg=e.COLOR_FONS
        )

        marc.pack(
            fill="both",
            expand=True,
            padx=e.MARGE_EXTERIOR,
            pady=(8, 12)
        )

        tk.Label(
            marc,
            text="TRANSCRIPCIÓ EN TEMPS REAL",
            font=e.FONT_SECCIO,
            fg=e.COLOR_TEXT,
            bg=e.COLOR_FONS
        ).pack(anchor="w", pady=(0, 6))

        contenidor = tk.Frame(
            marc,
            bg=e.BLANC,
            highlightbackground=e.GRIS_VORA,
            highlightthickness=1
        )
        contenidor.pack(fill="both", expand=True)

        estil = ttk.Style(self.finestra)

        estil.layout(
            "Corporatiu.Vertical.TScrollbar",
            [
                (
                    "Vertical.Scrollbar.trough",
                    {
                        "sticky": "ns",
                        "children": [
                            (
                                "Vertical.Scrollbar.thumb",
                                {"sticky": "nswe"}
                            )
                        ]
                    }
                )
            ]
        )

        estil.configure(
            "Corporatiu.Vertical.TScrollbar",
            background=e.GRIS_VORA,
            troughcolor=e.BLANC,
            bordercolor=e.BLANC,
            lightcolor=e.GRIS_VORA,
            darkcolor=e.GRIS_VORA,
            relief="flat",
            borderwidth=0,
            arrowsize=8
        )

        estil.map(
            "Corporatiu.Vertical.TScrollbar",
            background=[
                ("pressed", e.GRIS_FOSC),
                ("active", e.GRIS_MITJA)
            ]
        )

        barra = ttk.Scrollbar(
            contenidor,
            orient="vertical",
            style="Corporatiu.Vertical.TScrollbar"
        )
        barra.pack(side="right", fill="y")

        self.text = tk.Text(
            contenidor,
            font=e.FONT_TEXT,
            bg=e.BLANC,
            fg=e.NEGRE,
            wrap="word",
            relief="flat",
            padx=16,
            pady=16,
            yscrollcommand=barra.set
        )

        self.text.pack(
            side="left",
            fill="both",
            expand=True
        )

        barra.configure(command=self.text.yview)

        self.text.tag_configure(
            "consolidat",
            foreground=e.NEGRE,
            font=e.FONT_TEXT
        )

        self.text.tag_configure(
            "provisional",
            foreground=e.GRIS_FOSC,
            font=e.FONT_PROVISIONAL
        )

        self.text.configure(state="disabled")

        llegenda = tk.Frame(
            marc,
            bg=e.COLOR_FONS
        )
        llegenda.pack(fill="x", pady=(6, 0))

        tk.Label(
            llegenda,
            text="Text consolidat",
            font=e.FONT_SUBTITOL,
            fg=e.NEGRE,
            bg=e.COLOR_FONS
        ).pack(side="left")

        tk.Label(
            llegenda,
            text="Text provisional",
            font=(e.FONT_FAMILIA, 10, "italic"),
            fg=e.GRIS_FOSC,
            bg=e.COLOR_FONS
        ).pack(side="left", padx=20)

    def crear_recursos(self):

        marc = tk.Frame(
            self.finestra,
            bg=e.COLOR_PANELL
        )

        marc.pack(
            side="bottom",
            fill="x",
            padx=e.MARGE_EXTERIOR,
            pady=(0, 20)
        )

        tk.Label(
            marc,
            text="RENDIMENT DEL SISTEMA",
            font=e.FONT_SECCIO,
            fg=e.NEGRE,
            bg=e.COLOR_PANELL
        ).pack(anchor="w", padx=12, pady=(10, 4))

        estil = ttk.Style(self.finestra)
        estil.theme_use("clam")

        estil.configure(
            "Corporatiu.Horizontal.TProgressbar",
            background=e.BLAU_CORPORATIU,
            troughcolor=e.GRIS_VORA,
            bordercolor=e.GRIS_VORA,
            lightcolor=e.BLAU_CORPORATIU,
            darkcolor=e.BLAU_CORPORATIU
        )

        metriques = tk.Frame(
            marc,
            bg=e.COLOR_PANELL
        )
        metriques.pack(fill="x", padx=12, pady=4)

        metriques.columnconfigure(0, weight=1)
        metriques.columnconfigure(1, weight=1)

        self.cpu_label, self.cpu_barra = (
            self.crear_metrica(metriques, "CPU", 0)
        )

        self.ram_label, self.ram_barra = (
            self.crear_metrica(metriques, "RAM", 1)
        )

        peu = tk.Frame(marc, bg=e.COLOR_PANELL)
        peu.pack(fill="x", padx=12, pady=(6, 10))

        self.fils_label = tk.Label(
            peu,
            text="Fils ASR: --",
            font=e.FONT_METRIQUES,
            fg=e.GRIS_FOSC,
            bg=e.COLOR_PANELL
        )
        self.fils_label.pack(side="left")

        self.compatibilitat_label = tk.Label(
            peu,
            text="Equip pendent de comprovar",
            font=e.FONT_METRIQUES,
            fg=e.GRIS_FOSC,
            bg=e.COLOR_PANELL
        )
        self.compatibilitat_label.pack(side="right")

    def crear_metrica(self, pare, nom, columna):

        marc = tk.Frame(
            pare,
            bg=e.COLOR_PANELL
        )
        marc.grid(
            row=0,
            column=columna,
            sticky="ew",
            padx=(0, 12)
        )

        etiqueta = tk.Label(
            marc,
            text=f"{nom}: -- %",
            font=e.FONT_METRIQUES,
            fg=e.NEGRE,
            bg=e.COLOR_PANELL
        )
        etiqueta.pack(anchor="w")

        barra = ttk.Progressbar(
            marc,
            style="Corporatiu.Horizontal.TProgressbar",
            orient="horizontal",
            mode="determinate",
            maximum=100,
            value=0
        )
        barra.pack(fill="x", pady=(4, 0))

        return etiqueta, barra



    def mostrar_estat(self, text, color):

        self.estat.configure(text=text)

        self.indicador.itemconfigure(
            self.punt_estat,
            fill=color
        )

    def mostrar_text(self, consolidat, provisional):

        self.text_consolidat = consolidat
        self.text_provisional = provisional

        seguir_final = self.text.yview()[1] >= 0.99
        posicio = self.text.yview()[0]

        self.text.configure(state="normal")
        self.text.delete("1.0", "end")

        if consolidat:

            self.text.insert(
                "end",
                consolidat,
                "consolidat"
            )

        if provisional:

            if consolidat:
                self.text.insert("end", " ")

            self.text.insert(
                "end",
                provisional,
                "provisional"
            )

        self.text.configure(state="disabled")

        if seguir_final:
            self.text.see("end")
        else:
            self.text.yview_moveto(posicio)

    def iniciar_sessio(self):

        if self.controlador.sessio_activa():
            return

        if not self.validar_equip(abans_iniciar=True):
            return

        if self.text_consolidat:

            continuar = messagebox.askyesno(
                "Nova sessió",
                "La nova sessió substituirà "
                "la transcripció anterior. Continuar?"
            )

            if not continuar:
                return

        self.inici_captura = None
        self.final_captura = None
        self.error_sessio = False

        self.temps.configure(text="00:00")

        self.boto_iniciar.configure(state="disabled")
        self.boto_aturar.configure(state="normal")

        self.mostrar_estat(
            "Carregant el model...",
            e.BLAU_CORPORATIU
        )

        try:

            self.controlador.iniciar()
            self.mostrar_text("", "")

            self.boto_copiar.configure(
                state="disabled"
            )

            self.boto_desar.configure(
                state="disabled"
            )

        except Exception as error:

            self.error_sessio = True

            self.mostrar_estat(
                "Error d'inicialització",
                e.VERMELL
            )

            self.boto_iniciar.configure(state="normal")
            self.boto_aturar.configure(state="disabled")

            messagebox.showerror(
                "Error",
                str(error)
            )

    def aturar_sessio(self):

        if not self.controlador.sessio_activa():
            return

        self.final_captura = perf_counter()

        self.boto_aturar.configure(state="disabled")

        self.mostrar_estat(
            "Finalitzant transcripció...",
            e.BLAU_CORPORATIU
        )

        self.controlador.aturar()

    def processar_esdeveniment(self, tipus, valor):

        if tipus == "fils":

            self.fils_label.configure(
                text=(
                    f"Fils ASR: {valor['assignats']} "
                    f"de {valor['disponibles']}"
                )
            )

        elif tipus == "carregant":

            if not self.controlador.aturada_sollicitada.is_set():

                self.mostrar_estat(
                    "Carregant el model...",
                    e.BLAU_CORPORATIU
                )

        elif tipus == "captura_activa":

            self.inici_captura = valor

            if not self.controlador.aturada_sollicitada.is_set():

                self.mostrar_estat(
                    "Micròfon actiu - Transcripció en curs",
                    e.BLAU_CORPORATIU
                )

        elif tipus == "resultat":

            self.mostrar_text(
                valor.text_consolidat,
                valor.text_provisional
            )

        elif tipus == "finalitzant":

            self.mostrar_estat(
                "Finalitzant transcripció...",
                e.BLAU_CORPORATIU
            )

        elif tipus == "error":

            self.error_sessio = True

            self.mostrar_estat(
                "Error de transcripció",
                e.VERMELL
            )

            messagebox.showerror(
                "Error de transcripció",
                str(valor)
            )

        elif tipus == "finalitzat":

            self.finalitzar_sessio(valor)

    def finalitzar_sessio(self, resum):

        self.boto_aturar.configure(state="disabled")

        if resum is not None:

            self.mostrar_text(
                resum["text_consolidat"],
                resum["text_provisional"]
            )

            durada = resum["mostres_rebudes"] / 16000

            self.mostrar_temps(durada)

            self.inici_captura = None

            problemes = (
                resum["errors"]
                + resum["incidencies"]
            )

            if problemes:

                self.error_sessio = True

                messagebox.showwarning(
                    "Incidències de la sessió",
                    "\n".join(problemes)
                )

        else:

            self.error_sessio = True
            self.inici_captura = None

        if self.error_sessio:

            self.mostrar_estat(
                "Sessió finalitzada amb incidències",
                e.VERMELL
            )

        else:

            self.mostrar_estat(
                "Transcripció finalitzada",
                e.GRIS_MITJA
            )

        self.esperar_final_fil()

    def esperar_final_fil(self):

        if self.controlador.sessio_activa():

            self.finestra.after(
                e.INTERVAL_GUI_MS,
                self.esperar_final_fil
            )

            return

        if self.tancament_pendent:
            self.finestra.destroy()
        else:
            self.boto_iniciar.configure(state="normal")

            estat_exportacio = (
                "normal"
                if self.text_consolidat.strip()
                else "disabled"
            )

            self.boto_copiar.configure(
                state=estat_exportacio
            )

            self.boto_desar.configure(
                state=estat_exportacio
            )

    def mostrar_temps(self, segons):

        segons = max(0, int(segons))

        minuts, segons = divmod(segons, 60)

        self.temps.configure(
            text=f"{minuts:02d}:{segons:02d}"
        )

    def actualitzar_gui(self):

        for _ in range(100):

            try:

                tipus, valor = (
                    self.controlador.cua_gui.get_nowait()
                )

            except queue.Empty:
                break

            self.processar_esdeveniment(tipus, valor)

            if self.tancament_pendent and not self.controlador.sessio_activa():
                return

        if self.inici_captura is not None:

            final = (
                self.final_captura
                if self.final_captura is not None
                else perf_counter()
            )

            self.mostrar_temps(
                final - self.inici_captura
            )

        self.finestra.after(
            e.INTERVAL_GUI_MS,
            self.actualitzar_gui
        )

    def tancar_aplicacio(self):

        if self.controlador.sessio_activa():

            if self.tancament_pendent:
                return

            continuar = messagebox.askyesno(
                "Tancar aplicació",
                "Hi ha una sessió activa. "
                "Vols finalitzar-la i tancar l'aplicació?"
            )

            if continuar:

                self.tancament_pendent = True
                self.aturar_sessio()

            return

        self.finestra.destroy()


    def actualitzar_recursos(self):

        try:

            dades = self.monitor.mesurar()

            cpu = dades["cpu_total_percent"]
            ram = dades["ram_total_percent"]

            self.cpu_label.configure(
                text=f"CPU: {cpu:.0f} %"
            )

            self.ram_label.configure(
                text=f"RAM: {ram:.0f} %"
            )

            self.cpu_barra.configure(value=cpu)
            self.ram_barra.configure(value=ram)

        except Exception as error:

            self.cpu_label.configure(
                text="CPU: no disponible"
            )

            self.ram_label.configure(
                text="RAM: no disponible"
            )

            self.cpu_barra.configure(value=0)
            self.ram_barra.configure(value=0)

            print(f"Error monitoratge: {error}")

        finally:

            self.finestra.after(
                e.INTERVAL_RECURSOS_MS,
                self.actualitzar_recursos
            )


    def validar_equip_inicial(self):

        self.validar_equip()

    def validar_equip(self, abans_iniciar=False):

        try:

            self.requisits = comprovar_requisits()

        except Exception as error:

            self.compatibilitat_label.configure(
                text="Compatibilitat no comprovada",
                fg=e.VERMELL
            )

            messagebox.showerror(
                "Error de comprovació",
                str(error)
            )

            return False

        dades = self.requisits
        estat = dades["estat"]

        etiquetes = {
            "compatible": "Equip compatible",
            "compatible_amb_avisos":
                "Equip compatible amb avisos",
            "rendiment_no_garantit":
                "Rendiment no garantit",
            "no_compatible":
                "Equip no compatible"
        }

        color = (
            e.VERMELL
            if estat in (
                "no_compatible",
                "rendiment_no_garantit"
            )
            else e.GRIS_FOSC
        )

        self.compatibilitat_label.configure(
            text=etiquetes[estat],
            fg=color
        )

        if dades["fils_recomanats"] is not None:

            self.fils_label.configure(
                text=(
                    f"Fils ASR: "
                    f"{dades['fils_recomanats']} de "
                    f"{dades['processadors_disponibles']}"
                )
            )

        if not dades["compatible"]:

            self.boto_iniciar.configure(
                state="disabled"
            )

            self.mostrar_estat(
                "Equip no compatible",
                e.VERMELL
            )

            messagebox.showerror(
                "Equip no compatible",
                "\n".join(dades["errors"])
            )

            return False

        if dades["requereix_confirmacio"]:

            missatge = "\n".join(
                dades["incompliments_minims"]
                + dades["avisos"]
            )

            if abans_iniciar:

                return messagebox.askyesno(
                    "Rendiment no garantit",
                    missatge
                    + "\n\nLa transcripció pot ser lenta "
                    "o acumular retards."
                    + "\n\nVols continuar?"
                )

            messagebox.showwarning(
                "Rendiment no garantit",
                missatge
            )

        elif dades["avisos"] and not abans_iniciar:

            messagebox.showwarning(
                "Requisits recomanats",
                "\n".join(dades["avisos"])
            )

        return True


    def copiar_text(self):

        if self.controlador.sessio_activa():
            return

        text = self.text_consolidat.strip()

        if not text:
            return

        try:

            self.finestra.clipboard_clear()
            self.finestra.clipboard_append(text)

            messagebox.showinfo(
                "Copiar text",
                "Transcripció copiada al porta-retalls."
            )

        except Exception as error:

            messagebox.showerror(
                "Error en copiar",
                str(error)
            )

    def desar_text(self):

        if self.controlador.sessio_activa():
            return

        text = self.text_consolidat.strip()

        if not text:
            return

        nom = datetime.now().strftime(
            "Transcripcio_%Y%m%d_%H%M%S.txt"
        )

        ruta = filedialog.asksaveasfilename(
            parent=self.finestra,
            title="Desar transcripció",
            initialfile=nom,
            defaultextension=".txt",
            filetypes=[
                ("Fitxer de text", "*.txt")
            ],
            confirmoverwrite=True
        )

        if not ruta:
            return

        try:

            Path(ruta).write_text(
                text + "\n",
                encoding="utf-8"
            )

            messagebox.showinfo(
                "Desar text",
                "Transcripció desada correctament."
            )

        except Exception as error:

            messagebox.showerror(
                "Error en desar",
                str(error)
            )

if __name__ == "__main__":

    finestra = tk.Tk()
    Aplicacio(finestra)
    finestra.mainloop()







