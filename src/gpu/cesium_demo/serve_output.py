#!/usr/bin/env python3
import argparse
import mimetypes
import posixpath
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

DEMO_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DEMO_DIR.parent
DEFAULT_OUTPUT_DIR = Path('/mnt/github/map_data_processing/data/uav3d_cpu_project/output')
DEFAULT_MOUNT_PATH = '/static/uav3d_cpu_project/output'
CESIUM_CANDIDATES = [
    PROJECT_DIR / 'node_modules' / 'cesium',
    Path('/mnt/github/map_data_processing/node_modules/cesium'),
]
CESIUM_DIR = next((path for path in CESIUM_CANDIDATES if path.exists()), CESIUM_CANDIDATES[0])
CESIUM_MOUNT_PATH = '/cesium'
PLAYCANVAS_CANDIDATES = [
    DEMO_DIR.parents[3] / 'supersplat' / 'node_modules' / 'playcanvas' / 'build',
    Path('/mnt/github/map_data_processing/supersplat/node_modules/playcanvas/build'),
]
PLAYCANVAS_DIR = next((path for path in PLAYCANVAS_CANDIDATES if path.exists()), PLAYCANVAS_CANDIDATES[0])
PLAYCANVAS_MOUNT_PATH = '/playcanvas'
SPLAT_TRANSFORM_CANDIDATES = [
    DEMO_DIR.parents[3] / 'supersplat' / 'node_modules' / '@playcanvas' / 'splat-transform' / 'dist',
    Path('/mnt/github/map_data_processing/supersplat/node_modules/@playcanvas/splat-transform/dist'),
]
SPLAT_TRANSFORM_DIR = next((path for path in SPLAT_TRANSFORM_CANDIDATES if path.exists()), SPLAT_TRANSFORM_CANDIDATES[0])
SPLAT_TRANSFORM_MOUNT_PATH = '/splat-transform'
DEV_KIT_STATIC_CANDIDATES = [
    Path('/mnt/github/map_data_processing/cesium_dev_kit/public/static/data'),
]
DEV_KIT_STATIC_DIR = next((path for path in DEV_KIT_STATIC_CANDIDATES if path.exists()), DEV_KIT_STATIC_CANDIDATES[0])
DEV_KIT_STATIC_MOUNT_PATH = '/dev-kit-static'

mimetypes.add_type('application/javascript', '.mjs')

mimetypes.add_type('application/geo+json', '.geojson')
mimetypes.add_type('application/json', '.json')
mimetypes.add_type('text/plain', '.obj')
mimetypes.add_type('application/octet-stream', '.ply')


class DemoRequestHandler(SimpleHTTPRequestHandler):
    demo_dir = DEMO_DIR
    output_dir = DEFAULT_OUTPUT_DIR
    mount_path = DEFAULT_MOUNT_PATH
    cesium_dir = CESIUM_DIR
    cesium_mount_path = CESIUM_MOUNT_PATH
    playcanvas_dir = PLAYCANVAS_DIR
    playcanvas_mount_path = PLAYCANVAS_MOUNT_PATH
    splat_transform_dir = SPLAT_TRANSFORM_DIR
    splat_transform_mount_path = SPLAT_TRANSFORM_MOUNT_PATH
    dev_kit_static_dir = DEV_KIT_STATIC_DIR
    dev_kit_static_mount_path = DEV_KIT_STATIC_MOUNT_PATH

    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def translate_path(self, path):
        parsed = urlparse(path)
        clean_path = posixpath.normpath(unquote(parsed.path))

        if clean_path == '/':
            clean_path = '/index.html'

        if clean_path.startswith(self.mount_path):
            relative = clean_path[len(self.mount_path):].lstrip('/')
            return str(self._safe_join(self.output_dir, relative))

        if clean_path.startswith(self.cesium_mount_path):
            relative = clean_path[len(self.cesium_mount_path):].lstrip('/')
            return str(self._safe_join(self.cesium_dir, relative))

        if clean_path.startswith(self.playcanvas_mount_path):
            relative = clean_path[len(self.playcanvas_mount_path):].lstrip('/')
            return str(self._safe_join(self.playcanvas_dir, relative))

        if clean_path.startswith(self.splat_transform_mount_path):
            relative = clean_path[len(self.splat_transform_mount_path):].lstrip('/')
            return str(self._safe_join(self.splat_transform_dir, relative))

        if clean_path.startswith(self.dev_kit_static_mount_path):
            relative = clean_path[len(self.dev_kit_static_mount_path):].lstrip('/')
            return str(self._safe_join(self.dev_kit_static_dir, relative))

        relative = clean_path.lstrip('/')
        return str(self._safe_join(self.demo_dir, relative))

    def do_GET(self):
        parsed = urlparse(self.path)
        clean_path = posixpath.normpath(unquote(parsed.path))

        if clean_path == '/healthz':
            body = b'ok\n'
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        return super().do_GET()

    def log_message(self, format, *args):
        print(f'[{self.log_date_time_string()}] {self.address_string()} {format % args}')

    @staticmethod
    def _safe_join(base_dir: Path, relative: str) -> Path:
        candidate = (base_dir / relative).resolve()
        base_resolved = base_dir.resolve()
        if candidate != base_resolved and base_resolved not in candidate.parents:
            return base_resolved / '__forbidden__'
        return candidate


def parse_args():
    parser = argparse.ArgumentParser(description='Serve cesium_demo and map an output directory to an HTTP path.')
    parser.add_argument('--host', default='0.0.0.0', help='Bind host, default: 0.0.0.0')
    parser.add_argument('--port', type=int, default=8010, help='Bind port, default: 8010')
    parser.add_argument('--output-dir', default=str(DEFAULT_OUTPUT_DIR), help='Filesystem output directory to expose')
    parser.add_argument('--mount-path', default=DEFAULT_MOUNT_PATH, help='HTTP mount path for the output directory')
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    mount_path = args.mount_path if args.mount_path.startswith('/') else f'/{args.mount_path}'
    mount_path = mount_path.rstrip('/') or '/'

    DemoRequestHandler.output_dir = output_dir
    DemoRequestHandler.mount_path = mount_path

    server = ThreadingHTTPServer((args.host, args.port), DemoRequestHandler)
    print('Serving Cesium demo')
    print(f'  demo_dir   : {DEMO_DIR}')
    print(f'  output_dir : {output_dir}')
    print(f'  mount_path : {mount_path}')
    print(f'  cesium_dir : {DemoRequestHandler.cesium_dir}')
    print(f'  cesium_url : http://{args.host}:{args.port}{DemoRequestHandler.cesium_mount_path}/Build/Cesium/Cesium.js')
    print(f'  playcanvas : {DemoRequestHandler.playcanvas_dir}')
    print(f'  pc_url     : http://{args.host}:{args.port}{DemoRequestHandler.playcanvas_mount_path}/playcanvas.min.js')
    print(f'  dev_kit_static: {DemoRequestHandler.dev_kit_static_dir}')
    print(f'  url        : http://{args.host}:{args.port}/')
    print(f'  dataRoot   : http://{args.host}:{args.port}{mount_path}')

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopping server.')
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
