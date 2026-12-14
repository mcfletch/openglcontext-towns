"""Walk the Wyvern's Nest, a tavern in an old watchtower, and open its door.

    python demos/walk_tavern.py                 # write the tavern if needed and walk it, starting in the street
    python demos/walk_tavern.py --camera hearth # start by the hearth; PageUp and PageDown step through the cameras
    python demos/walk_tavern.py --door open     # the door starts open

``o`` opens and shuts the front door. The interior is drawn to a camera inside the tower or the annex and to one in front of the open door:
within 18 m the whole room, from there to 70 m a stand-in room of a few hundred triangles. Closed, the door shows the street a tower of stone and no room.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=Path('samples/wyverns-nest.glb'), help='where the building is written; made if it is missing')
    parser.add_argument('--rebuild', action='store_true', help='write the building again')
    parser.add_argument('--door', choices=('closed', 'open'), default='closed')
    parser.add_argument('--camera', default='street', help='the camera to start at: street, door, hearth, bar, alcoves, gallery, upstairs, annex, stable, garden, aerial')
    parser.add_argument('--fly', action='store_true', help='fly instead of walking with gravity')
    args = parser.parse_args(argv)
    from OpenGLContext.viewer import ViewerContext, ViewerOptions
    from OpenGLContext.viewer.sceneviewer import KeyBinding

    from openglcontext_towns.heroes.doorcontrol import DoorControl
    from openglcontext_towns.heroes.library import hero_library
    from openglcontext_towns.heroes.tavern.build import write_tavern
    from openglcontext_towns.textures import texture_directory
    if args.rebuild or not args.out.exists():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_tavern(args.out, hero_library(texture_directory()), door_open=args.door == 'open')

    class TavernViewer(ViewerContext):  # type: ignore[misc] # the viewer's context class is built per window system
        options = ViewerOptions(source=str(args.out), camera=args.camera, physics=not args.fly)
        viewerKeys = (*ViewerContext.viewerKeys, KeyBinding('o', 'toggleDoor', 'Open or shut the front door'))

        def toggleDoor(self, event: object = None) -> None:
            DoorControl(self.scene).toggle()

    TavernViewer.ContextMainLoop()
    return 0


if __name__ == '__main__':
    sys.exit(main())
