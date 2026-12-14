"""Walk the Hand and Eye, a magic shop on a street, and open its doors.

    python demos/walk_shop.py                  # write the shop if needed and walk it, starting in the street
    python demos/walk_shop.py --camera shop    # start behind the counter; PageUp and PageDown step through the cameras
    python demos/walk_shop.py --door open      # the front door starts open
    python demos/walk_shop.py --cellar open --camera cellar   # the trapdoor starts open; start in the cellar
    python demos/walk_shop.py --still --rebuild                # the building without its motion

``o`` opens and shuts the front door, ``p`` the door to the storeroom, ``k`` draws or gathers the velvet drapes of the workshop's windows, ``t`` lifts and lowers the trapdoor to the cellar and
``l`` opens and shuts the cellar's door to the sewer. The sign and the hanging lamps swing, the machines in the workshop turn, the fire and the lamps flicker and the water in the sewer flows, in one animation that loops every minute.
The rooms are drawn to a camera inside them, to one in front of the open
door or at the window within 6 m, and from there to 60 m a stand-in of the shop room. The stair from the storeroom leads up to the workshop.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=Path('samples/hand-and-eye.glb'), help='where the building is written; made if it is missing')
    parser.add_argument('--rebuild', action='store_true', help='write the building again')
    parser.add_argument('--door', choices=('closed', 'open'), default='closed')
    parser.add_argument('--cellar', choices=('closed', 'open'), default='closed', help='the trapdoor to the cellar at the start')
    parser.add_argument('--sewer-door', choices=('closed', 'open'), default='closed', help="the cellar's door to the sewer at the start")
    parser.add_argument('--drapes', choices=('drawn', 'open'), default='open', help='the workshop drapes at the start')
    parser.add_argument('--camera', default='street', help='the camera to start at: street, door, shop, shelves, storeroom, stairs, workshop, trapdoor, cellar, sewer, aerial')
    parser.add_argument('--still', action='store_true', help='write the building without its animation: nothing swings, turns or flickers (with --rebuild)')
    parser.add_argument('--fly', action='store_true', help='fly instead of walking with gravity')
    args = parser.parse_args(argv)
    from OpenGLContext.viewer import ViewerContext, ViewerOptions
    from OpenGLContext.viewer.sceneviewer import KeyBinding

    from openglcontext_towns.heroes.doorcontrol import DoorControl
    from openglcontext_towns.heroes.library import hero_library
    from openglcontext_towns.heroes.shop.build import write_shop
    from openglcontext_towns.heroes.shop.drapecontrol import drape_controls
    from openglcontext_towns.textures import texture_directory
    if args.rebuild or not args.out.exists():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_shop(args.out, hero_library(texture_directory()), door_open=args.door == 'open', drapes=args.drapes, cellar_open=args.cellar == 'open',
                   sewer_door_open=args.sewer_door == 'open', motion=not args.still)

    class ShopViewer(ViewerContext):  # type: ignore[misc] # the viewer's context class is built per window system
        options = ViewerOptions(source=str(args.out), camera=args.camera, physics=not args.fly)
        viewerKeys = (*ViewerContext.viewerKeys, KeyBinding('o', 'toggleDoor', 'Open or shut the front door'),
                      KeyBinding('p', 'toggleStoreDoor', 'Open or shut the door to the storeroom'),
                      KeyBinding('k', 'toggleDrapes', "Draw or gather the workshop's drapes"),
                      KeyBinding('t', 'toggleTrap', 'Lift or lower the trapdoor to the cellar'),
                      KeyBinding('l', 'toggleSewerDoor', "Open or shut the cellar's door to the sewer"))

        def toggleDoor(self, event: object = None) -> None:
            DoorControl(self.scene).toggle()

        def toggleStoreDoor(self, event: object = None) -> None:
            DoorControl.named(self.scene, 'store-door').toggle()

        def toggleTrap(self, event: object = None) -> None:
            DoorControl.named(self.scene, 'cellar-trap').toggle()

        def toggleSewerDoor(self, event: object = None) -> None:
            DoorControl.named(self.scene, 'sewer-door').toggle()

        def toggleDrapes(self, event: object = None) -> None:
            controls = list(drape_controls(self.scene).values())
            draw = any(not control.is_drawn for control in controls)
            for control in controls:
                if draw:
                    control.draw()
                else:
                    control.gather()

    ShopViewer.ContextMainLoop()
    return 0


if __name__ == '__main__':
    sys.exit(main())
