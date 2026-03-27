"""
Pipeline de detección de cambios en datos de empleados.
Compara dos versiones de un CSV y clasifica los cambios según reglas de negocio.

Escenarios detectados:
  - Alta
  - Baja
  - Reingreso
  - Cambio de puesto
  - Cambio de contrato
  - Cambio de tabla de beneficios
  - Cambios de supervisor
  - Cambios tipo de nómina
  - Cambio de información personal
  - Cambio de nivel
  - Sin cambio
"""
import pandas as pd
import numpy as np

# ============================================================
# CONFIGURACIÓN
# ============================================================
ARCHIVO_ANTERIOR = 'muestra_empleados_smx.csv'
ARCHIVO_NUEVO = 'muestra_empleados_smx_v2.csv'
SNAPSHOT_SALIDA = 'snapshot_empleados.csv'

# Clave compuesta para identificar registros únicos
CLAVE = ['NUMERO_EMPLEADO', 'DESC_NOMINA']

# Columnas que definen cada tipo de cambio
COLUMNAS_PUESTO = ['DESC_TRABAJO']
COLUMNAS_CONTRATO = ['SIST_ANTG']
COLUMNAS_SUPERVISOR = ['SUPERVISOR']
COLUMNAS_NOMINA = ['DESC_NOMINA']
COLUMNAS_NIVEL = ['CLAVE_AREA', 'ORGANIZACION', 'LINEA']
COLUMNAS_PERSONALES = [
    'NOMBRES', 'APELLIDO_PATERNO', 'APELLIDO_MATERNO', 'SEXO',
    'CURP', 'RFC', 'NSS', 'FECHA_NACIMIENTO', 'DIR_CALLE',
    'DIR_CIUDAD', 'DIR_COLONIA', 'DIR_CODIGO_POSTAL', 'CORREO',
    'ESTADO_CIVIL', 'DIR_PAIS'
]


# ============================================================
# FUNCIONES DEL PIPELINE
# ============================================================

def cargar_datos(ruta):
    """Carga un CSV y normaliza los datos."""
    df = pd.read_csv(ruta)
    df.columns = df.columns.str.strip().str.upper()
    # Normalizar strings
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace('nan', np.nan).replace('NULL', np.nan)
    # Asegurar que NUMERO_EMPLEADO sea string para merge consistente
    df['NUMERO_EMPLEADO'] = df['NUMERO_EMPLEADO'].astype(str).str.strip()
    return df


def generar_clave(df):
    """Genera una clave compuesta como columna auxiliar."""
    df = df.copy()
    df['_CLAVE'] = df[CLAVE[0]].astype(str) + '|' + df[CLAVE[1]].astype(str)
    return df


def comparar_dataframes(df_anterior, df_nuevo):
    """
    Compara dos DataFrames usando clave compuesta.
    Cuando la clave no hace match pero el NUMERO_EMPLEADO sí existe
    en ambos lados, se trata como cambio de nómina (no como alta+baja).

    Retorna:
    - altas: registros realmente nuevos
    - bajas: registros realmente eliminados
    - comunes_ant: registros comunes del anterior (incluye pareados por empleado)
    - comunes_nvo: registros comunes del nuevo (incluye pareados por empleado)
    - cambios_nomina: DataFrame con cambios detectados por match secundario
    """
    claves_ant = set(df_anterior['_CLAVE'])
    claves_nvo = set(df_nuevo['_CLAVE'])

    claves_altas_candidatas = claves_nvo - claves_ant
    claves_bajas_candidatas = claves_ant - claves_nvo
    claves_comunes = claves_ant & claves_nvo

    # Registros candidatos a alta/baja
    altas_cand = df_nuevo[df_nuevo['_CLAVE'].isin(claves_altas_candidatas)].copy()
    bajas_cand = df_anterior[df_anterior['_CLAVE'].isin(claves_bajas_candidatas)].copy()

    # Match secundario: si un NUMERO_EMPLEADO aparece en ambos candidatos,
    # es un cambio de nómina, no una alta+baja real
    emps_altas = set(altas_cand['NUMERO_EMPLEADO'])
    emps_bajas = set(bajas_cand['NUMERO_EMPLEADO'])
    emps_cambio_nomina = emps_altas & emps_bajas

    cambios_nomina = []
    comunes_ant_extra = []
    comunes_nvo_extra = []

    for emp in emps_cambio_nomina:
        rows_baja = bajas_cand[bajas_cand['NUMERO_EMPLEADO'] == emp]
        rows_alta = altas_cand[altas_cand['NUMERO_EMPLEADO'] == emp]
        # Parear por orden (si hay múltiples, parear 1 a 1)
        for i in range(min(len(rows_baja), len(rows_alta))):
            row_ant = rows_baja.iloc[i]
            row_nvo = rows_alta.iloc[i]
            comunes_ant_extra.append(row_ant)
            comunes_nvo_extra.append(row_nvo)

    # Quitar los pareados de altas/bajas candidatas
    altas = altas_cand[~altas_cand['NUMERO_EMPLEADO'].isin(emps_cambio_nomina)].copy()
    bajas = bajas_cand[~bajas_cand['NUMERO_EMPLEADO'].isin(emps_cambio_nomina)].copy()

    # Registros comunes por clave exacta
    comunes_ant = df_anterior[df_anterior['_CLAVE'].isin(claves_comunes)].copy()
    comunes_nvo = df_nuevo[df_nuevo['_CLAVE'].isin(claves_comunes)].copy()

    # Agregar los pareados por match secundario
    if comunes_ant_extra:
        comunes_ant = pd.concat([comunes_ant, pd.DataFrame(comunes_ant_extra)], ignore_index=True)
    if comunes_nvo_extra:
        comunes_nvo = pd.concat([comunes_nvo, pd.DataFrame(comunes_nvo_extra)], ignore_index=True)

    return altas, bajas, comunes_ant, comunes_nvo


def detectar_columnas_modificadas(row_ant, row_nvo, columnas_comparar):
    """
    Compara dos filas y retorna:
    - lista de columnas que cambiaron
    - diccionario con detalle {columna: (valor_anterior, valor_nuevo)}
    """
    cambios = []
    detalle = {}
    for col in columnas_comparar:
        val_ant = str(row_ant.get(col, ''))
        val_nvo = str(row_nvo.get(col, ''))
        if val_ant != val_nvo:
            cambios.append(col)
            detalle[col] = (val_ant, val_nvo)
    return cambios, detalle


def clasificar_cambio(columnas_modificadas, row_ant, row_nvo):
    """
    Clasifica el tipo de cambio según las columnas modificadas
    y las reglas de negocio. Retorna lista de tipos detectados.
    """
    tipos = []

    if not columnas_modificadas:
        return ['Sin cambio']

    # Reingreso: tenia FEC_BAJA y ahora no
    fec_baja_ant = str(row_ant.get('FEC_BAJA', ''))
    fec_baja_nvo = str(row_nvo.get('FEC_BAJA', ''))
    if fec_baja_ant not in ('', 'nan', 'None') and fec_baja_nvo in ('', 'nan', 'None'):
        tipos.append('Reingreso')

    # Baja: no tenia FEC_BAJA y ahora si
    if fec_baja_ant in ('', 'nan', 'None') and fec_baja_nvo not in ('', 'nan', 'None'):
        tipos.append('Baja')

    # Cambio de puesto
    if any(c in columnas_modificadas for c in COLUMNAS_PUESTO):
        tipos.append('Cambio de puesto')

    # Cambio de tabla de beneficios: DESC_NOMINA + SIST_ANTG cambian juntos
    nomina_cambio = any(c in columnas_modificadas for c in COLUMNAS_NOMINA)
    contrato_cambio = any(c in columnas_modificadas for c in COLUMNAS_CONTRATO)
    if nomina_cambio and contrato_cambio:
        tipos.append('Cambio de tabla de beneficios')
    else:
        # Cambio tipo de nómina (solo DESC_NOMINA sin SIST_ANTG)
        if nomina_cambio:
            tipos.append('Cambios tipo de nomina')
        # Cambio de contrato (solo SIST_ANTG sin DESC_NOMINA)
        if contrato_cambio:
            tipos.append('Cambio de contrato')

    # Cambio de supervisor
    if any(c in columnas_modificadas for c in COLUMNAS_SUPERVISOR):
        tipos.append('Cambios de supervisor')

    # Cambio de nivel
    if any(c in columnas_modificadas for c in COLUMNAS_NIVEL):
        tipos.append('Cambio de nivel')

    # Cambio de información personal
    if any(c in columnas_modificadas for c in COLUMNAS_PERSONALES):
        tipos.append('Cambio de informacion personal')

    return tipos if tipos else ['Sin cambio']


def procesar_cambios(comunes_ant, comunes_nvo):
    """
    Procesa registros comunes para detectar y clasificar cambios.
    Usa NUMERO_EMPLEADO para parear filas (soporta match secundario
    donde la clave compuesta cambió por cambio de nómina).
    Retorna DataFrame con columnas TIPO_CAMBIO y COLUMNAS_MODIFICADAS.
    """
    columnas_comparar = [c for c in comunes_ant.columns if c not in ['_CLAVE']]
    resultados = []
    procesados_ant = set()

    for i in range(len(comunes_nvo)):
        row_nvo = comunes_nvo.iloc[i]
        clave_nvo = row_nvo['_CLAVE']

        # Buscar pareja: primero por clave exacta, luego por NUMERO_EMPLEADO
        match_ant = comunes_ant[
            (comunes_ant['_CLAVE'] == clave_nvo)
            & (~comunes_ant.index.isin(procesados_ant))
        ]

        if match_ant.empty:
            # Match secundario por NUMERO_EMPLEADO (cambio de nómina)
            match_ant = comunes_ant[
                (comunes_ant['NUMERO_EMPLEADO'] == row_nvo['NUMERO_EMPLEADO'])
                & (~comunes_ant.index.isin(procesados_ant))
            ]

        if match_ant.empty:
            continue

        row_ant = match_ant.iloc[0]
        procesados_ant.add(match_ant.index[0])

        cols_mod, detalle = detectar_columnas_modificadas(row_ant, row_nvo, columnas_comparar)
        tipos = clasificar_cambio(cols_mod, row_ant, row_nvo)

        # Formatear detalle: "COL: valor_ant → valor_nvo"
        detalle_str = ' | '.join(
            f'{col}: {ant} → {nvo}' for col, (ant, nvo) in detalle.items()
        )

        resultados.append({
            '_CLAVE': clave_nvo,
            'TIPO_CAMBIO': ', '.join(tipos),
            'COLUMNAS_MODIFICADAS': ', '.join(cols_mod) if cols_mod else '',
            'DETALLE_CAMBIOS': detalle_str
        })

    return pd.DataFrame(resultados)


def generar_salida(df_nuevo, altas, bajas, cambios_df):
    """
    Genera el DataFrame final con todos los registros clasificados.
    """
    # Registros nuevos con clasificación
    df_resultado = df_nuevo.copy()

    # Merge con cambios detectados
    df_resultado = df_resultado.merge(
        cambios_df[['_CLAVE', 'TIPO_CAMBIO', 'COLUMNAS_MODIFICADAS', 'DETALLE_CAMBIOS']],
        on='_CLAVE',
        how='left'
    )

    # Marcar altas
    df_resultado.loc[
        df_resultado['_CLAVE'].isin(altas['_CLAVE']),
        'TIPO_CAMBIO'
    ] = 'Alta'

    # Rellenar sin cambio donde no hay clasificación
    df_resultado['TIPO_CAMBIO'] = df_resultado['TIPO_CAMBIO'].fillna('Sin cambio')
    df_resultado['COLUMNAS_MODIFICADAS'] = df_resultado['COLUMNAS_MODIFICADAS'].fillna('')
    df_resultado['DETALLE_CAMBIOS'] = df_resultado['DETALLE_CAMBIOS'].fillna('')

    return df_resultado


def imprimir_resultados(df_resultado, bajas, df_anterior, df_nuevo):
    """Imprime el resumen del pipeline por consola."""
    sep = '=' * 70

    print(f'\n{sep}')
    print('  PIPELINE DE DETECCIÓN DE CAMBIOS - EMPLEADOS')
    print(f'{sep}')

    print(f'\n  Registros en archivo anterior: {len(df_anterior)}')
    print(f'  Registros en archivo nuevo:    {len(df_nuevo)}')

    # --- Métricas ---
    print(f'\n{sep}')
    print('  RESUMEN DE MÉTRICAS')
    print(f'{sep}')

    tipos_conteo = df_resultado['TIPO_CAMBIO'].value_counts()
    total_cambios = 0

    for tipo in [
        'Alta', 'Reingreso', 'Baja',
        'Cambio de puesto', 'Cambio de contrato',
        'Cambio de tabla de beneficios', 'Cambios de supervisor',
        'Cambios tipo de nomina', 'Cambio de informacion personal',
        'Cambio de nivel', 'Sin cambio'
    ]:
        # Contar registros que contienen este tipo (puede haber múltiples)
        conteo = df_resultado['TIPO_CAMBIO'].str.contains(tipo, na=False).sum()
        if conteo > 0:
            print(f'    {tipo:40s} {conteo:>5d}')
            if tipo != 'Sin cambio':
                total_cambios += conteo

    # Bajas por desaparición del archivo
    if len(bajas) > 0:
        print(f'    {"Baja (eliminado del archivo)":40s} {len(bajas):>5d}')
        total_cambios += len(bajas)

    print(f'    {"─" * 46}')
    print(f'    {"TOTAL CON CAMBIOS":40s} {total_cambios:>5d}')

    # --- Detalle de altas ---
    altas_df = df_resultado[df_resultado['TIPO_CAMBIO'] == 'Alta']
    if len(altas_df) > 0:
        print(f'\n{sep}')
        print('  DETALLE: ALTAS')
        print(f'{sep}')
        for _, row in altas_df.iterrows():
            print(f'    [{row["NUMERO_EMPLEADO"]}] {row["NOMBRES"]} {row["APELLIDO_PATERNO"]} '
                  f'- {row["DESC_NOMINA"]} - {row["DESC_TRABAJO"]}')

    # --- Detalle de bajas por desaparición ---
    if len(bajas) > 0:
        print(f'\n{sep}')
        print('  DETALLE: BAJAS (eliminados del archivo)')
        print(f'{sep}')
        for _, row in bajas.iterrows():
            print(f'    [{row["NUMERO_EMPLEADO"]}] {row["NOMBRES"]} {row["APELLIDO_PATERNO"]} '
                  f'- {row["DESC_NOMINA"]}')

    # --- Detalle de cambios ---
    cambios = df_resultado[
        (~df_resultado['TIPO_CAMBIO'].isin(['Alta', 'Sin cambio']))
        & (df_resultado['TIPO_CAMBIO'] != '')
    ].drop_duplicates(subset=['NUMERO_EMPLEADO', 'TIPO_CAMBIO', 'COLUMNAS_MODIFICADAS'])
    if len(cambios) > 0:
        print(f'\n{sep}')
        print('  DETALLE: CAMBIOS DETECTADOS')
        print(f'{sep}')
        for _, row in cambios.iterrows():
            print(f'\n    [{row["NUMERO_EMPLEADO"]}] {row["NOMBRES"]} {row["APELLIDO_PATERNO"]}')
            print(f'      Tipo:     {row["TIPO_CAMBIO"]}')
            print(f'      Columnas: {row["COLUMNAS_MODIFICADAS"]}')
            if row['DETALLE_CAMBIOS']:
                for cambio in row['DETALLE_CAMBIOS'].split(' | '):
                    print(f'      → {cambio}')

    print(f'\n{sep}')
    print('  FIN DEL REPORTE')
    print(f'{sep}\n')


def actualizar_snapshot(df_nuevo):
    """Guarda el archivo nuevo como snapshot para futuras ejecuciones."""
    df_salida = df_nuevo.drop(columns=['_CLAVE'], errors='ignore')
    df_salida.to_csv(SNAPSHOT_SALIDA, index=False)
    print(f'  Snapshot actualizado: {SNAPSHOT_SALIDA}')


# ============================================================
# MAIN
# ============================================================

def main():
    # 1. Cargar datos
    print('\n  Cargando archivos...')
    df_anterior = cargar_datos(ARCHIVO_ANTERIOR)
    df_nuevo = cargar_datos(ARCHIVO_NUEVO)

    # 2. Generar claves compuestas
    df_anterior = generar_clave(df_anterior)
    df_nuevo = generar_clave(df_nuevo)

    # 3. Comparar
    print('  Comparando versiones...')
    altas, bajas, comunes_ant, comunes_nvo = comparar_dataframes(df_anterior, df_nuevo)

    # 4. Procesar cambios en registros comunes
    print('  Clasificando cambios...')
    cambios_df = procesar_cambios(comunes_ant, comunes_nvo)

    # 5. Generar salida
    df_resultado = generar_salida(df_nuevo, altas, bajas, cambios_df)

    # 6. Imprimir resultados
    imprimir_resultados(df_resultado, bajas, df_anterior, df_nuevo)

    # 7. Actualizar snapshot
    actualizar_snapshot(df_nuevo)


if __name__ == '__main__':
    main()
