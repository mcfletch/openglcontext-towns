"""oglc-hero writes the cathedral and the demo offers its cameras and doors."""
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from openglcontext_towns.heroes.cathedral.build import DOOR_NAMES, VIEWS
from openglcontext_towns.heroes.cli import HEROES, main

DEMO = Path(__file__).resolve().parent.parent.parent / 'demos' / 'walk_cathedral.py'


class TestTheCommand:
    def test_the_cathedral_is_one_of_the_heroes(self):
        assert 'cathedral' in HEROES

    def test_the_demo_names_every_camera_and_the_keys_of_the_doors(self):
        done = subprocess.run([sys.executable, str(DEMO), '--help'], capture_output=True, text=True, check=True)  # noqa: S603 the project's own script
        squeezed = ''.join(done.stdout.split())
        for view in VIEWS:
            assert view.name in squeezed
        for option in ('--door', '--wicket', '--cloister-door', '--nunnery-door', '--gate', '--fly', '--style'):
            assert option in done.stdout
        assert 'great doors' in done.stdout and 'wicket' in done.stdout

    def test_every_door_the_demo_drives_is_a_pair_of_the_document(self):
        text = DEMO.read_text()
        for door in DOOR_NAMES:
            assert "'%s'" % door in text

    def test_the_command_writes_a_glb_with_the_cameras(self, hero_lib, tmp_path, monkeypatch):
        import openglcontext_towns.heroes.library as library

        monkeypatch.setattr(library, 'hero_library', lambda textures, **kwargs: hero_lib)
        target = tmp_path / 'cathedral.glb'
        assert main(['cathedral', str(target), '--door', 'open', '--wicket', 'open']) == 0
        data = target.read_bytes()
        assert data[:4] == b'glTF' and len(data) > 1_000_000
        assert b'church-nave' in data and b'great-door-open' in data

    @pytest.mark.parametrize(('arguments', 'dappled'), [([], True), (['--style', 'elvish'], True), (['--style', 'gothic'], False)])
    def test_the_command_writes_the_style_asked_for_and_elvish_by_default(self, hero_lib, tmp_path, monkeypatch, arguments, dappled):
        import openglcontext_towns.heroes.library as library

        monkeypatch.setattr(library, 'hero_library', lambda textures, **kwargs: hero_lib)
        target = tmp_path / 'cathedral.glb'
        assert main(['cathedral', str(target), *arguments]) == 0
        # only the elvish church has pools of dappled light on its floor
        assert (b'"dapple-1"' in target.read_bytes()) == dappled

    def test_the_demo_keeps_each_style_in_a_file_of_its_own(self):
        demo = runpy.run_path(str(DEMO))
        assert demo['default_out']('elvish') != demo['default_out']('gothic')
        assert demo['default_out']('gothic').name == 'silver-huntress-gothic.glb'
