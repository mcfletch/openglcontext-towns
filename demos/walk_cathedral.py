"""Walk the Cathedral of the Silver Huntress, its nunnery and its close, and open their doors.

    python demos/walk_cathedral.py                       # write the site if needed and walk it, starting on the plaza
    python demos/walk_cathedral.py --camera church-nave  # start inside the great doors; PageUp and PageDown step through the cameras
    python demos/walk_cathedral.py --style gothic        # the human church; the default is the elvish one
    python demos/walk_cathedral.py --door open --wicket open
    python demos/walk_cathedral.py --camera church-balcony --fly

``o`` opens and shuts the great doors, ``w`` the wicket in the left leaf (while the great doors are shut), ``c`` the pointed door from the south aisle to the cloister walk,
``n`` the nunnery's north door, ``g`` the gate of the close and ``p`` its postern. The church's interior is drawn to a camera inside it, before an open door within 14 m and at the
cloister door; from there to 140 m a stand-in of the nave shows through the open doors. The balconies are reached by the stair along each aisle's outer wall.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def default_out(style: str) -> Path:
    """The file the site of ``style`` is kept in when ``--out`` names none."""
    return Path('samples/silver-huntress%s.glb' % ('' if style == 'elvish' else '-' + style))


def main(argv: list[str] | None = None) -> int:
    from openglcontext_towns.heroes.cathedral.build import VIEWS

    names = ', '.join(view.name for view in VIEWS)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=None, help='where the site is written; made if it is missing (default samples/silver-huntress.glb, samples/silver-huntress-gothic.glb)')
    parser.add_argument('--style', choices=('elvish', 'gothic'), default='elvish', help='the church: elvish tracery or a human gothic church')
    parser.add_argument('--rebuild', action='store_true', help='write the site again')
    parser.add_argument('--door', choices=('closed', 'open'), default='closed', help='the great doors at the start')
    parser.add_argument('--wicket', choices=('closed', 'open'), default='closed', help='the wicket at the start')
    parser.add_argument('--cloister-door', choices=('closed', 'open'), default='closed', help="the church's door to the cloister walk at the start")
    parser.add_argument('--nunnery-door', choices=('closed', 'open'), default='closed', help="the nunnery's north door at the start")
    parser.add_argument('--gate', choices=('closed', 'open'), default='closed', help="the close's gate at the start")
    parser.add_argument('--camera', default='church-west', help='the camera to start at: %s' % names)
    parser.add_argument('--fly', action='store_true', help='fly instead of walking with gravity')
    args = parser.parse_args(argv)
    args.out = args.out or default_out(args.style)
    from OpenGLContext.viewer import ViewerContext, ViewerOptions
    from OpenGLContext.viewer.sceneviewer import KeyBinding

    from openglcontext_towns.heroes.cathedral.build import write_cathedral
    from openglcontext_towns.heroes.doorcontrol import DoorControl
    from openglcontext_towns.heroes.library import hero_library
    from openglcontext_towns.textures import texture_directory
    if args.rebuild or not args.out.exists():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_cathedral(args.out, hero_library(texture_directory()), style=args.style, door_open=args.door == 'open', wicket_open=args.wicket == 'open', cloister_open=args.cloister_door == 'open',
                        nunnery_door_open=args.nunnery_door == 'open', gate_open=args.gate == 'open')

    class CathedralViewer(ViewerContext):  # type: ignore[misc] # the viewer's context class is built per window system
        options = ViewerOptions(source=str(args.out), camera=args.camera, physics=not args.fly)
        viewerKeys = (*ViewerContext.viewerKeys, KeyBinding('o', 'toggleDoors', 'Open or shut the great doors'), KeyBinding('w', 'toggleWicket', 'Open or shut the wicket'),
                      KeyBinding('c', 'toggleCloister', "Open or shut the church's door to the cloister walk"), KeyBinding('n', 'toggleNunnery', "Open or shut the nunnery's north door"),
                      KeyBinding('g', 'toggleGate', "Open or shut the close's gate"), KeyBinding('p', 'togglePostern', "Open or shut the close's postern"))

        def toggleDoors(self, event: object = None) -> None:
            DoorControl.named(self.scene, 'great-door').toggle()

        def toggleWicket(self, event: object = None) -> None:
            DoorControl.named(self.scene, 'wicket').toggle()

        def toggleCloister(self, event: object = None) -> None:
            DoorControl.named(self.scene, 'cloister-door').toggle()

        def toggleNunnery(self, event: object = None) -> None:
            DoorControl.named(self.scene, 'nunnery-door').toggle()

        def toggleGate(self, event: object = None) -> None:
            DoorControl.named(self.scene, 'yard-gate').toggle()

        def togglePostern(self, event: object = None) -> None:
            DoorControl.named(self.scene, 'yard-postern').toggle()

    CathedralViewer.ContextMainLoop()
    return 0


if __name__ == '__main__':
    sys.exit(main())
