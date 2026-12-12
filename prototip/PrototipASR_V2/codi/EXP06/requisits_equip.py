import platform
import struct
import psutil


MIN_PROCESSADORS = 8
REC_PROCESSADORS = 12

MIN_RAM_TOTAL_GIB = 7.0
REC_RAM_TOTAL_GIB = 14.0

MIN_RAM_DISPONIBLE_GIB = 2.0
REC_RAM_DISPONIBLE_GIB = 4.0


def comprovar_requisits():

    errors = []
    avisos = []
    incompliments_minims = []

    proces = psutil.Process()

    processadors_logics = psutil.cpu_count(logical=True) or 1

    processadors_disponibles = len(
        proces.cpu_affinity()
    )

    ram = psutil.virtual_memory()

    ram_total = ram.total / 1024**3
    ram_disponible = ram.available / 1024**3

    sistema = platform.system()
    versio = platform.version()
    arquitectura = struct.calcsize("P") * 8

    # Compatibilitat tecnica

    if sistema != "Windows":
        errors.append(
            "Cal un sistema Windows compatible."
        )

    if arquitectura != 64:
        errors.append(
            "Cal una aplicacio de 64 bits."
        )

    if processadors_disponibles < 1:
        errors.append(
            "No hi ha processadors accessibles."
        )

    # Requisits de rendiment CPU

    if processadors_disponibles < MIN_PROCESSADORS:

        incompliments_minims.append(
            "Es recomana un minim de 8 processadors logics accessibles."
        )

    elif processadors_disponibles < REC_PROCESSADORS:

        avisos.append(
            "Es recomanen 12 processadors logics o mes."
        )

    # Requisits de memoria RAM total

    if ram_total < MIN_RAM_TOTAL_GIB:

        incompliments_minims.append(
            "Es recomana un minim de 8 GB de RAM instal·lada."
        )

    elif ram_total < REC_RAM_TOTAL_GIB:

        avisos.append(
            "Es recomanen 16 GB de RAM instal·lada."
        )

    # Requisits de memoria RAM disponible

    if ram_disponible < MIN_RAM_DISPONIBLE_GIB:

        incompliments_minims.append(
            "Es recomana un minim de 2 GiB de RAM disponible."
        )

    elif ram_disponible < REC_RAM_DISPONIBLE_GIB:

        avisos.append(
            "Es recomanen 4 GiB de RAM disponible."
        )

    # Assignacio automatica de fils

    fils_recomanats = max(
        1,
        int(processadors_disponibles * 0.75)
    )

    # Classificacio final

    if errors:

        estat = "no_compatible"

    elif incompliments_minims:

        estat = "rendiment_no_garantit"

    elif avisos:

        estat = "compatible_amb_avisos"

    else:

        estat = "compatible"

    return {
        "estat": estat,
        "compatible": not errors,
        "compleix_minims": not errors and not incompliments_minims,
        "requereix_confirmacio": bool(incompliments_minims) and not errors,
        "sistema": sistema,
        "versio": versio,
        "arquitectura_bits": arquitectura,
        "processadors_logics": processadors_logics,
        "processadors_disponibles": processadors_disponibles,
        "ram_total_gib": round(ram_total, 2),
        "ram_disponible_gib": round(ram_disponible, 2),
        "fils_recomanats": fils_recomanats if not errors else None,
        "errors": errors,
        "avisos": avisos,
        "incompliments_minims": incompliments_minims
    }
