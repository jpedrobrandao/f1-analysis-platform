from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import ORJSONResponse 
from fastapi.middleware.cors import CORSMiddleware
import fastf1 as ff1
import pandas as pd
import numpy as np 
import os
from datetime import timedelta
import logging 
import traceback

# Configuração do Logging
logging.basicConfig(level=logging.INFO) 
logger = logging.getLogger(__name__)
# ff1.set_log_level('DEBUG') 

ErgastConnectionError, SessionNotAvailableError, DataNotLoadedError = Exception, Exception, Exception
try:
    from fastf1.core import ErgastConnectionError as F1ErgastConnectionError
    from fastf1.core import SessionNotAvailableError as F1SessionNotAvailableError
    from fastf1.core import DataNotLoadedError as F1DataNotLoadedError
    ErgastConnectionError, SessionNotAvailableError, DataNotLoadedError = F1ErgastConnectionError, F1SessionNotAvailableError, F1DataNotLoadedError
    logger.info("Exceções do FastF1 importadas de fastf1.core")
except ImportError:
    logger.warning("Não foi possível importar exceções de fastf1.core. Usando fallbacks.")
    try:
        from fastf1.ergast import ErgastConnectionError as F1ErgastErgastConnectionError
        ErgastConnectionError = F1ErgastErgastConnectionError
        logger.info("ErgastConnectionError importada de fastf1.ergast")
    except ImportError:
        logger.warning("ErgastConnectionError também não encontrada em fastf1.ergast.")

# --- Configuração do Cache do FastF1 ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
default_cache_path = os.path.join(project_root, 'fastf1_cache_data')
cache_dir = os.getenv('FF1_CACHE_DIR', default_cache_path)

if not os.path.exists(cache_dir):
    try: os.makedirs(cache_dir); logger.info(f"Cache directory created: {cache_dir}")
    except Exception as e:
        logger.error(f"Could not create cache directory {cache_dir}: {e}")
        user_home_cache_path = os.path.join(os.path.expanduser("~"), 'fastf1_cache')
        if not os.path.exists(user_home_cache_path):
            try: os.makedirs(user_home_cache_path); cache_dir = user_home_cache_path; logger.info(f"Cache dir created at fallback: {cache_dir}")
            except Exception as e_home: logger.error(f"Could not create cache dir in home {user_home_cache_path}: {e_home}"); cache_dir = None
        else: cache_dir = user_home_cache_path; logger.info(f"Using existing cache dir at fallback: {cache_dir}")
if cache_dir:
    try: ff1.Cache.enable_cache(cache_dir); logger.info(f"FastF1 cache enabled at: {cache_dir}")
    except Exception as e: logger.error(f"Error during FastF1 cache setup with {cache_dir}: {e}")
else: logger.warning("FastF1 cache directory not configured.")

app = FastAPI(default_response_class=ORJSONResponse)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# --- Funções Auxiliares ---
def format_timedelta_to_seconds(td_input):
    if pd.isna(td_input) or td_input is None: return None
    td_object = td_input.to_pytimedelta() if hasattr(td_input, 'to_pytimedelta') else td_input if isinstance(td_input, timedelta) else None
    if td_object is None or not hasattr(td_object, 'total_seconds'): return None
    return td_object.total_seconds()

def format_timedelta_to_str(td_input):
    sec = format_timedelta_to_seconds(td_input)
    if sec is None: return "N/A" if pd.isna(td_input) or td_input is None else str(td_input)
    sign = "-" if sec < 0 else ""; total_seconds = abs(sec)
    hours, remainder = divmod(total_seconds, 3600); minutes, seconds = divmod(remainder, 60)
    if hours > 0: return f"{sign}{int(hours):02d}:{int(minutes):02d}:{seconds:06.3f}"
    return f"{sign}{int(minutes):02d}:{seconds:06.3f}"

def clean_df_for_json(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan)

def get_driver_lap_telemetry_data(session: ff1.core.Session, driver_identifier: str, lap_specifier: str, requested_channels_list: list):
    try: laps_driver = session.laps.pick_driver(driver_identifier)
    except Exception: raise HTTPException(status_code=404, detail=f"Piloto {driver_identifier} não encontrado.")
    if laps_driver.empty: raise HTTPException(status_code=404, detail=f"Piloto {driver_identifier} não tem voltas.")
    
    lap_to_process, lap_data_for_details = None, None
    if lap_specifier.lower() == "best": lap_data_obj = laps_driver.pick_fastest()
    else:
        try: lap_number = int(lap_specifier); lap_data_obj = laps_driver.pick_lap(lap_number)
        except ValueError: raise HTTPException(status_code=400, detail=f"Especificador de volta inválido.")
    if lap_data_obj is None or (isinstance(lap_data_obj, pd.Series) and pd.isna(lap_data_obj.get('LapTime'))): raise HTTPException(status_code=404, detail=f"Volta solicitada não encontrada para {driver_identifier}.")
    lap_to_process = lap_data_obj; lap_data_for_details = lap_data_obj.iloc[0] if isinstance(lap_data_obj, pd.DataFrame) else lap_data_obj
    
    telemetry = lap_to_process.get_telemetry().copy()
    all_available_raw_channels = telemetry.columns.tolist()
    logger.info(f"Telemetria bruta para {driver_identifier} V{getattr(lap_data_for_details, 'LapNumber', 'N/A')}: {telemetry.shape}. Colunas BRUTAS: {all_available_raw_channels}")
    
    if 'Brake' in telemetry.columns and telemetry['Brake'].dtype == 'bool': logger.info(f"Convertendo 'Brake' bool para numérico"); telemetry['Brake'] = telemetry['Brake'].astype(int) * 100
    if 'nGear' in telemetry.columns and 'Gear' not in telemetry.columns: telemetry.rename(columns={'nGear': 'Gear'}, inplace=True)
    if 'Distance' not in telemetry.columns: telemetry = telemetry.add_distance()
    
    available_channels = telemetry.columns.tolist()
    final_channels_to_send = [rc for rc in requested_channels_list if rc in available_channels]
    if 'Time' not in final_channels_to_send and 'Time' in available_channels: final_channels_to_send.append('Time')
    if 'Distance' not in final_channels_to_send and 'Distance' in available_channels: final_channels_to_send.append('Distance')
    
    final_channels_to_send = list(set(final_channels_to_send))
    logger.info(f"Canais finais para {driver_identifier}: {final_channels_to_send}")
    
    lap_time_val = lap_data_for_details.get('LapTime', pd.NaT); lap_number_val = lap_data_for_details.get('LapNumber', None)
    lap_details = {"driver": driver_identifier,"lap_specifier": lap_specifier,"lap_time_str": format_timedelta_to_str(lap_time_val),"lap_number_actual": int(lap_number_val) if pd.notna(lap_number_val) else "N/A"}
    
    return telemetry[final_channels_to_send].copy(), lap_details

# --- Endpoints ---

@app.get("/api/telemetry_comparison/")
async def get_telemetry_comparison(
    year: int, gp_event: str, session_type: str,
    driver1_identifier: str, lap1_specifier: str,
    driver2_identifier: str, lap2_specifier: str,
    channels: str = Query("Speed,RPM,Throttle,Brake,Gear,X,Y", description="Canais.")
):
    try:
        session = ff1.get_session(year, gp_event, session_type)
        session.load(laps=True, telemetry=True, weather=False, messages=False)
        
        requested_channels_list = [channel.strip() for channel in channels.split(',')]
        
        tel1_df, lap1_details = get_driver_lap_telemetry_data(session, driver1_identifier, lap1_specifier, requested_channels_list)
        tel2_df, lap2_details = get_driver_lap_telemetry_data(session, driver2_identifier, lap2_specifier, requested_channels_list)

        if tel1_df.empty or tel2_df.empty:
            raise HTTPException(status_code=404, detail="Telemetria não encontrada para um ou ambos os pilotos.")

        # --- Lógica de Alinhamento e Cálculo do Delta ---
        
        # Converter timedelta para segundos ANTES de alinhar
        if 'Time' in tel1_df.columns:
            tel1_df['Time_sec'] = tel1_df['Time'].apply(format_timedelta_to_seconds)
        if 'Time' in tel2_df.columns:
            tel2_df['Time_sec'] = tel2_df['Time'].apply(format_timedelta_to_seconds)

        tel1_indexed = tel1_df.set_index('Distance')[~tel1_df.set_index('Distance').index.duplicated(keep='first')].sort_index()
        tel2_indexed = tel2_df.set_index('Distance')[~tel2_df.set_index('Distance').index.duplicated(keep='first')].sort_index()
        
        common_distance_index = np.union1d(tel1_indexed.index, tel2_indexed.index)
        
        # Interpolar apenas as colunas numéricas, excluindo as de tempo originais
        numeric_cols_d1 = [col for col in tel1_indexed.columns if pd.api.types.is_numeric_dtype(tel1_indexed[col])]
        numeric_cols_d2 = [col for col in tel2_indexed.columns if pd.api.types.is_numeric_dtype(tel2_indexed[col])]
        
        tel1_aligned = tel1_indexed[numeric_cols_d1].reindex(common_distance_index).interpolate(method='index', limit_direction='both')
        tel2_aligned = tel2_indexed[numeric_cols_d2].reindex(common_distance_index).interpolate(method='index', limit_direction='both')

        cols1 = {col: f"{col}_d1" for col in tel1_aligned.columns}
        cols2 = {col: f"{col}_d2" for col in tel2_aligned.columns}
        merged_telemetry_df = pd.concat([tel1_aligned.rename(columns=cols1), tel2_aligned.rename(columns=cols2)], axis=1).reset_index()

        # Calcular o Delta Time
        merged_telemetry_df['Delta'] = merged_telemetry_df['Time_sec_d1'] - merged_telemetry_df['Time_sec_d2']

        # Limpar colunas de tempo intermediárias, e garantir JSON compliance
        cols_to_drop = ['Time_sec_d1', 'Time_sec_d2']
        merged_telemetry_df_cleaned = clean_df_for_json(merged_telemetry_df.drop(columns=cols_to_drop))
        
        return {
            "lap1_details": lap1_details,
            "lap2_details": lap2_details,
            "comparison_telemetry": merged_telemetry_df_cleaned.to_dict(orient='records')
        }

    except Exception as e:
        logger.error(f"COMPARISON: Erro inesperado: {type(e).__name__} - {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Erro interno no servidor: {str(e)}")

# ... (outros endpoints e if __name__ == "__main__": devem ser colados aqui da versão anterior)
@app.get("/api/telemetry_lap/")
async def get_single_lap_telemetry(year: int, gp_event: str, session_type: str, driver_identifier: str, lap_specifier: str, channels: str = Query("Speed,RPM,Throttle,Brake,Gear,Distance,X,Y,Z")):
    try:
        requested_channels_list = [channel.strip() for channel in channels.split(',')]
        session = ff1.get_session(year, gp_event, session_type); session.load(laps=True, telemetry=True, weather=False, messages=False)
        telemetry_df, lap_details = get_driver_lap_telemetry_data(session, driver_identifier, lap_specifier, requested_channels_list)
        return {"lap_details": lap_details, "telemetry": clean_df_for_json(telemetry_df).to_dict(orient='records')}
    except Exception as e:
        logger.error(f"SINGLE TELEMETRY: Erro inesperado: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Erro interno no servidor: {str(e)}")

@app.get("/api/race-data/{year}/{gp_event}")
async def get_race_data(year: int, gp_event: str):
    try:
        session = ff1.get_session(year, gp_event, 'R'); session.load(laps=True, telemetry=False, weather=False, messages=False)
        if session.results is None or session.results.empty: raise HTTPException(status_code=404, detail=f"Resultados não encontrados para {year} {gp_event}.")
        results_df = session.results.copy()
        if 'Time' in results_df.columns: results_df['TimeString'] = results_df['Time'].apply(format_timedelta_to_str)
        else: results_df['TimeString'] = None
        dashboard_data = {"session_info": {"name": session.event['EventName'],"country": session.event['Country'],"circuit": session.event['Location'],"date": session.date.strftime('%Y-%m-%d %H:%M:%S')},"results": []}
        for _, row in results_df.iterrows(): dashboard_data["results"].append({"driver_number": int(row['DriverNumber']) if pd.notna(row['DriverNumber']) else None,"abbreviation": row['Abbreviation'],"full_name": row['FullName'] if 'FullName' in row and pd.notna(row['FullName']) else row.get('Driver', {}).get('BroadcastName', 'N/A'),"team_name": row['TeamName'],"position": int(row['Position']) if pd.notna(row['Position']) else None,"grid_position": int(row['GridPosition']) if pd.notna(row['GridPosition']) else None,"points": int(row['Points']) if pd.notna(row['Points']) else None,"status": row['Status'],"time": row['TimeString']})
        fastest_laps_data = []
        if session.laps is not None and not session.laps.empty:
            laps_with_time = session.laps.pick_quicklaps()
            if not laps_with_time.empty:
                fastest_laps_grouped = laps_with_time.loc[laps_with_time.groupby('DriverNumber')['LapTime'].idxmin()].copy()
                if 'LapTime' in fastest_laps_grouped.columns: fastest_laps_grouped['LapTimeString'] = fastest_laps_grouped['LapTime'].apply(format_timedelta_to_str)
                for _, lap_row in fastest_laps_grouped.iterrows(): fastest_laps_data.append({"driver_number": int(lap_row['DriverNumber']) if pd.notna(lap_row['DriverNumber']) else None,"lap_time": lap_row.get('LapTimeString', None),"lap_number": int(lap_row['LapNumber']) if pd.notna(lap_row['LapNumber']) else None})
        dashboard_data["fastest_laps_per_driver"] = fastest_laps_data
        return dashboard_data
    except Exception as e: logger.error(f"Erro em get_race_data: {e}"); traceback.print_exc(); raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/lap_times_evolution/")
async def get_lap_times_evolution(year: int, gp_event: str, session_type: str, drivers: str = Query(..., description="Códigos.")):
    try:
        session = ff1.get_session(year, gp_event, session_type); session.load(laps=True, telemetry=False, weather=False, messages=False)
        if session.laps is None or session.laps.empty: raise HTTPException(status_code=404, detail="Nenhuma volta para esta sessão.")
        driver_codes = [d.strip().upper() for d in drivers.split(',')]; all_laps_data = [];
        for driver_code in driver_codes:
            try: driver_laps_all = session.laps.pick_driver(driver_code)
            except Exception: continue 
            if driver_laps_all.empty: continue
            timed_laps = driver_laps_all[pd.notna(driver_laps_all['LapTime']) & pd.to_numeric(driver_laps_all['LapNumber'], errors='coerce').notna() & (pd.to_numeric(driver_laps_all['LapNumber'], errors='coerce') >= 1)].copy()
            if timed_laps.empty: continue
            timed_laps['LapNumber'] = pd.to_numeric(timed_laps['LapNumber'], errors='coerce').astype(int)
            timed_laps['LapTimeSeconds'] = timed_laps['LapTime'].apply(format_timedelta_to_seconds)
            relevant_cols = ['Driver', 'LapNumber', 'LapTimeSeconds', 'Compound', 'TyreLife', 'Stint', 'Position', 'IsAccurate']
            cols_to_select = [col for col in relevant_cols if col in timed_laps.columns]
            driver_lap_data = timed_laps[cols_to_select]; all_laps_data.extend(clean_df_for_json(driver_lap_data).to_dict(orient='records'))
        if not all_laps_data: raise HTTPException(status_code=404, detail=f"Nenhum dado de volta encontrado para os pilotos: {drivers}")
        return {"lap_times_evolution": all_laps_data}
    except Exception as e: logger.error(f"Erro em get_lap_times_evolution: {e}"); traceback.print_exc(); raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/tyre_strategy/")
async def get_tyre_strategy(year: int, gp_event: str):
    session_type = 'R' 
    try:
        session = ff1.get_session(year, gp_event, session_type); session.load(laps=True, telemetry=False, weather=False, messages=False)
        if session.laps is None or session.laps.empty: raise HTTPException(status_code=404, detail="Nenhuma volta para análise de estratégia.")
        laps_df = session.laps.copy(); required_cols = ['Driver', 'Stint', 'Compound', 'TyreLife', 'LapNumber']
        for col in required_cols:
            if col not in laps_df.columns: raise HTTPException(status_code=500, detail=f"Dados incompletos: falta '{col}'.")
        laps_df['LapNumber'] = pd.to_numeric(laps_df['LapNumber'], errors='coerce'); laps_df = laps_df.dropna(subset=['LapNumber']); laps_df['LapNumber'] = laps_df['LapNumber'].astype(int)
        strategy_data = []; drivers = laps_df['Driver'].unique()
        for driver_code in drivers:
            driver_laps = laps_df[laps_df['Driver'] == driver_code].sort_values(by='LapNumber')
            if driver_laps.empty: continue
            driver_stints_info = []
            for stint_number, stint_laps in driver_laps.groupby('Stint'):
                if stint_laps.empty: continue
                compound = stint_laps['Compound'].iloc[0]; start_lap = stint_laps['LapNumber'].min(); end_lap = stint_laps['LapNumber'].max()
                stint_duration_laps = (end_lap - start_lap) + 1; tyre_life_at_start = stint_laps.sort_values(by='LapNumber')['TyreLife'].iloc[0]
                driver_stints_info.append({"stint_number": int(stint_number),"compound": compound,"start_lap": int(start_lap),"end_lap": int(end_lap),"duration_laps": int(stint_duration_laps),"tyre_life_at_start": int(tyre_life_at_start) if pd.notna(tyre_life_at_start) else None})
            if driver_stints_info: strategy_data.append({"driver_code": driver_code, "stints": driver_stints_info})
        if not strategy_data: raise HTTPException(status_code=404, detail="Nenhuma informação de estratégia processada.")
        return {"tyre_strategies": strategy_data}
    except Exception as e: logger.error(f"Erro em get_tyre_strategy: {e}"); traceback.print_exc(); raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/sector_analysis/")
async def get_sector_analysis(year: int, gp_event: str, session_type: str, drivers: str = Query(..., description="Códigos.")):
    try:
        session = ff1.get_session(year, gp_event, session_type); session.load(laps=True, telemetry=False, weather=False, messages=False)
        if session.laps is None or session.laps.empty: raise HTTPException(status_code=404, detail="Nenhuma volta para análise de setor.")
        driver_codes = [d.strip().upper() for d in drivers.split(',')]; sector_analysis_results = []; sector_time_cols = ['Sector1Time', 'Sector2Time', 'Sector3Time']
        for driver_code in driver_codes:
            try: driver_laps = session.laps.pick_driver(driver_code)
            except Exception: continue
            if driver_laps.empty: continue
            best_sectors = {"driver_code": driver_code}; valid_sector_times_found = False
            for sector_col in sector_time_cols:
                if sector_col in driver_laps.columns and pd.notna(driver_laps[sector_col]).any():
                    sector_times_seconds = driver_laps[sector_col].apply(format_timedelta_to_seconds); min_sector_time_seconds = sector_times_seconds.min()
                    if pd.notna(min_sector_time_seconds): best_sectors[sector_col] = min_sector_time_seconds; best_sectors[f"{sector_col}String"] = format_timedelta_to_str(pd.to_timedelta(min_sector_time_seconds, unit='s')); valid_sector_times_found = True
                    else: best_sectors[sector_col] = None; best_sectors[f"{sector_col}String"] = "N/A"
                else: best_sectors[sector_col] = None; best_sectors[f"{sector_col}String"] = "N/A"
            if valid_sector_times_found:
                fastest_lap_of_driver = driver_laps.pick_fastest()
                if fastest_lap_of_driver is not None and pd.notna(fastest_lap_of_driver['LapTime']): best_sectors['BestLapTime'] = format_timedelta_to_seconds(fastest_lap_of_driver['LapTime']); best_sectors['BestLapTimeString'] = format_timedelta_to_str(fastest_lap_of_driver['LapTime'])
                else: best_sectors['BestLapTime'] = None; best_sectors['BestLapTimeString'] = "N/A"
                sector_analysis_results.append(best_sectors)
        if not sector_analysis_results: raise HTTPException(status_code=404, detail=f"Nenhuma análise de setor gerada para {drivers}")
        return {"sector_analysis": sector_analysis_results}
    except Exception as e: logger.error(f"Erro em get_sector_analysis: {e}"); traceback.print_exc(); raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)