import pandas as pd

from player_value.config import (
    CUTOFF_DATE, SEASON_END, SEASON_START, TARGET_LEAGUE, TRAIN_LEAGUES,
)

def build_features(players, valuations, appearances):
    """Construye el conjunto de datos final con estadísticas y datos de los jugadores"""

    #Convierte las fechas a tipo datetime para poder compararlas y filtrarlas correctamente
    valuations = valuations.assign(date=pd.to_datetime(valuations["date"]))
    appearances = appearances.assign(date=pd.to_datetime(appearances["date"]))

    #Conserva únicamente la última valoración conocida de cada jugador hasta la fecha de corte
    latest = (
        valuations[valuations["date"] <= CUTOFF_DATE]
        .sort_values("date")
        .drop_duplicates("player_id", keep="last")
    )

    #Filtra las apariciones a los partidos de las 5 grandes ligas disputados durante la temporada 25/26
    big5 = appearances[
        appearances["competition_id"].isin(TRAIN_LEAGUES)
        & appearances["date"].between(SEASON_START, SEASON_END)
    ]

    main_league = (
        big5
        .groupby(["player_id", "competition_id"], as_index=False)["minutes_played"]
        .sum()                             
        .sort_values("minutes_played")     
        .drop_duplicates("player_id", keep="last")  
        .rename(columns={"competition_id": "league"})
    )

    #Agrupa las apariciones por jugador y suma sus minutos, goles y asistencias
    stats = big5.groupby("player_id", as_index=False).agg(
        appearances=("game_id", "nunique"),
        minutes=("minutes_played", "sum"),
        goals=("goals", "sum"),
        assists=("assists", "sum"),
    )
    
    stats = stats.merge(
        main_league[["player_id", "league"]],
        on="player_id", how="left", validate="one_to_one",
    )

    #Marca a los jugadores que han jugado algún partido de La Liga
    laliga_ids = big5.loc[big5["competition_id"] == TARGET_LEAGUE, "player_id"]
    stats["in_laliga"] = stats["player_id"].isin(laliga_ids)

    #Une las estadísticas con la última valoración y la información general del jugador
    dataset = (
        stats
        .merge(
            latest[["player_id", "date", "market_value_in_eur"]],
            on="player_id", how="left", validate="one_to_one",
        )
        .merge(
            players[["player_id", "name", "date_of_birth",
                "position", "contract_expiration_date"]],
            on="player_id", how="left", validate="one_to_one",
        )
    )

    #Elimina jugadores sin valoración, ya que no pueden utilizarse para entrenar el modelo
    model_data = dataset.dropna(subset=["market_value_in_eur"]).copy()

    #Convierte las fechas a tipo datetime
    birth = pd.to_datetime(model_data["date_of_birth"])
    contract_end = pd.to_datetime(model_data["contract_expiration_date"])

    #Calcula la edad aproximada y los meses restantes de contrato desde la fecha de corte
    model_data["age"] = (CUTOFF_DATE - birth).dt.days // 365.25
    model_data["contract_months"] = (contract_end - CUTOFF_DATE).dt.days // 30.44

    #Devuelve el conjunto de datos preparado para el análisis y el modelo
    return model_data