from pydantic import BaseModel, Field
from typing import Literal, Optional, Callable
import DataAcquisition as DAQ

import yaml
from pathlib import Path


class Material(BaseModel):
    """
    Materialeigenschaften
    """

    config_id: str
    material: str
    thickness: float  # mm
    strain: int  # GPa
    info: str

    @classmethod
    def from_config(
        cls,
        config_id: str,
        yaml_path: Path = DAQ.PATH_DB
        / "Metadaten/Entitäten/Materialien.yaml",
    ):
        data = DAQ.load_yaml_config(yaml_path)
        try:
            config = data[config_id]
        except KeyError as exc:
            raise ValueError(f"Konfiguration '{config_id}' nicht gefunden") from exc

        return cls(config_id=config_id, **config)


class Machine(BaseModel):
    """Maschinenparameter"""

    name: str
    OT: float  # Pos
    UT: float  # mm
    velocity: int
    acceleration: int
    info: str

    @classmethod
    def from_config(
        cls,
        config_id: str,
        yaml_path: Path = DAQ.PATH_DB
        / "Metadaten/Entitäten/Maschinen.yaml",
    ):
        data = DAQ.load_yaml_config(yaml_path)
        try:
            config = data[config_id]
        except KeyError as exc:
            raise ValueError(f"Konfiguration '{config_id}' nicht gefunden") from exc

        return cls(name=config["name"], OT=float(config["OT"]), UT=float(config["UT"]),
                   velocity=int(config["velocity"]), acceleration=int(config["acceleration"]),
                   info=config["info"])


class Tool(BaseModel):
    """Werkzeugparameter"""

    # load yaml
    pass


class Error(BaseModel):
    """Aufgetretene Fehler/Ursachen"""

    description: str

    @classmethod
    def from_config(
        cls,
        config_id: str,
        yaml_path: Path = DAQ.PATH_DB
        / "Metadaten/Entitäten/Bedienfehler.yaml",
    ):
        data = DAQ.load_yaml_config(yaml_path)
        try:
            config = data[config_id]
        except KeyError as exc:
            raise ValueError(f"Konfiguration '{config_id}' nicht gefunden") from exc

        return cls(config_id=config_id, **config)


class Product(BaseModel):
    ID: int = Field(
        "Identifikationsnummer für produziertes Bauteil. Aufsteigend Nummeriert"
    )

    def init_details(self):
        self.material = Material.from_config()


class SensorData(BaseModel):
    """Referenz zu Sensordaten zu einem bestimmten Produkt"""

    product: Product
    sensor: Literal[
        "Time",
        "Force",
        "Position",
        "Velocity",
        "Torque",
    ]

    def get(self):
        p = DAQ.Bauteil(self.product.ID)
        return p.Prozessdaten[self.sensor].to_numpy()


class SensorDataSegment(BaseModel):
    """Referenz zu Segment von Sensordaten"""

    sensor_data: SensorData
    start: int = Field("Start of Interval")
    end: int = Field("End of Interval")

    def get(self):
        signal = self.sensor_data.get()
        return signal[self.start : self.end]


class PreprocessedDataSegment(SensorData):
    """Referenz zu vorverarbeitetem Signal"""

    processing_steps: list[Callable] = Field("Verfügbare Funktionen")

    def get(self):
        signal = self.sensor_data.get()
        for step in self.processing_steps:
            signal = step(signal)
        return signal


class CobotMovements(BaseModel):
    move: Literal["Inspect", "GrabGood", "GrabBad"] = Field(
        description="Auswahl möglicher Cobot-Bewegungen:"
        "- Inspect: Bewege Cobot zur Qualitätsinspektion mit der KAmera und zurück in die Ausgangsposition"
        "- GrabGood: Entnehme ein GUtteil aus der PResse und sortiere es weg"
        "- GrabBad: Entnehme ein Schlechtteil aus der Presse und sortiere es weg"
    )


if __name__ == "__main__":
    m = Material.from_config("Alu_1mm_C1")
    print(m)