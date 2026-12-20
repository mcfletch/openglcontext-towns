"""``oglc-herotown slice`` names the folder its grass cards come from and stops where they are missing."""
from __future__ import annotations

from pathlib import Path

import pytest

from openglcontext_towns.herotown import cli
from openglcontext_towns.herotown.gatelane import bake
from openglcontext_towns.herotown.trees import GRASS_CARDS, missing_grass_cards


@pytest.fixture
def baked(monkeypatch):
    """The slice's bake, replaced by a record of the folders it was asked to write."""
    asked: list[Path] = []
    monkeypatch.setattr(bake, 'bake_gatelane', lambda out, **named: asked.append(out) or [])
    monkeypatch.delenv('OPENGLCONTEXT_TOWNS_TREES', raising=False)
    return asked


def _cards(folder: Path, names=tuple(GRASS_CARDS)) -> Path:
    folder.mkdir(exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b'')
    return folder


def test_a_folder_with_every_card_is_missing_none(tmp_path):
    assert missing_grass_cards(_cards(tmp_path / 'trees')) == []


def test_no_folder_is_missing_every_card(tmp_path):
    assert missing_grass_cards(None) == list(GRASS_CARDS)
    assert missing_grass_cards(tmp_path) == list(GRASS_CARDS)


def test_the_slice_is_not_baked_where_a_grass_card_is_missing(baked, tmp_path, capsys, monkeypatch):
    trees = _cards(tmp_path / 'trees', tuple(GRASS_CARDS)[:3])
    monkeypatch.setattr('openglcontext_towns.trees.trees_directory', lambda: trees)
    assert cli.main(['slice', str(tmp_path / 'out')]) == 2
    error = capsys.readouterr().err
    assert tuple(GRASS_CARDS)[3] in error and '--trees' in error
    assert baked == []


def test_the_slice_is_baked_from_the_folder_named_with_trees(baked, tmp_path, capsys):
    trees = _cards(tmp_path / 'trees')
    assert cli.main(['slice', str(tmp_path / 'out'), '--trees', str(trees)]) == 0
    assert 'grass cards from %s' % trees in capsys.readouterr().out
    assert baked == [tmp_path / 'out']


def test_a_slice_without_the_cards_is_baked_where_that_is_asked_for(baked, tmp_path):
    empty = tmp_path / 'empty'
    empty.mkdir()
    assert cli.main(['slice', str(tmp_path / 'out'), '--trees', str(empty), '--allow-missing-inputs']) == 0
    assert baked == [tmp_path / 'out']
