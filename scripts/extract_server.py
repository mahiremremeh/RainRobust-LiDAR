"""Extract the official local Windows CARLA archive into the ignored runtime folder."""

from pathlib import Path
from zipfile import ZipFile

archive = Path("CARLA_0.9.16.zip")
destination = Path(".runtime").resolve()
with ZipFile(archive) as package:
    for item in package.infolist():
        path = (destination / item.filename).resolve()
        if not path.is_relative_to(destination):
            raise ValueError("Archive entry outside destination")
    print("Extracting", len(package.infolist()), "entries", flush=True)
    package.extractall(destination)
print("Server executables", list(destination.rglob("CarlaUE4.exe")))
