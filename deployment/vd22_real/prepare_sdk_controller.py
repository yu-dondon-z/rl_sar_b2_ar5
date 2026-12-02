"""Create an isolated per-run z1_ctrl/config pair with terminal load set.

Never edits the installed vendor controller or its config. The returned build
directory must only be launched by the foreground prepare-only runner.
"""
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import hashlib
import json

TERMINAL_LOAD_KG = 2.93


def prepare(installed_root: Path, run_root: Path) -> Path:
    installed_root = Path(installed_root).resolve()
    run_root = Path(run_root).resolve()
    binary = installed_root/'build/z1_ctrl'
    config = installed_root/'config/config.xml'
    if not binary.is_file() or not config.is_file():
        raise FileNotFoundError('installed z1_ctrl binary/config.xml not found')
    tree = ET.parse(config)
    collision = tree.getroot().find('collision')
    load = None if collision is None else collision.find('load')
    if load is None:
        raise ValueError('vendor config is missing collision/load')
    # Refuse surprising units/content rather than silently inheriting unknown
    # load assumptions. The isolated copy always records the selected model.
    dest = run_root/'z1_controller'
    dest.mkdir(parents=True, exist_ok=False)
    build = dest/'build'
    conf = dest/'config'
    build.mkdir()
    shutil.copytree(installed_root/'config',conf)
    shutil.copy2(binary, build/'z1_ctrl')
    (build/'z1_ctrl').chmod((build/'z1_ctrl').stat().st_mode | 0o111)
    copied = ET.parse(conf/'config.xml')
    copied.find('./collision/load').text = f'{TERMINAL_LOAD_KG:.2f}'
    copied.write(conf/'config.xml', encoding='utf-8', xml_declaration=True)
    # Preserve vendor relative-RPATH layouts, without modifying the install.
    if (installed_root/'lib').is_dir():
        shutil.copytree(installed_root/'lib',dest/'lib')
    if float(ET.parse(conf/'config.xml').findtext('./collision/load')) != TERMINAL_LOAD_KG:
        raise ValueError('copied controller load differs from requested terminal model')
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    (dest/'identity.json').write_text(json.dumps(dict(
        source_root=str(installed_root),load_kg=TERMINAL_LOAD_KG,
        assumption='terminal point load; not offset COM calibration',
        binary_sha256=digest(build/'z1_ctrl'),
        original_config_sha256=digest(config),
        effective_config_sha256=digest(conf/'config.xml'),
        motor_io=False),indent=2))
    return build
