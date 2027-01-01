"""Policy server: runs a trained LeRobot ACT checkpoint and answers the Jetson.

Run this on the Mac (or any machine with the `lerobot` environment):

    python -m handservos.policy.policy_server --checkpoint PATH/TO/checkpoints/040000/pretrained_model
    python -m handservos.policy.policy_server --checkpoint ... --selftest      # time one forward pass, then exit
    python -m handservos.policy.policy_server --dummy                          # no LeRobot: hold still (protocol test)

Protocol (HTTP, JSON):
    GET  /health  -> {"ok": true, "cameras": [...], "n_action_steps": N, "image_size": [W, H]}
    POST /act     <- {"state": [6 angles], "images": {"csi": <base64 PNG>, "usb": ...}}
                  -> {"actions": [[6 angles] x N], "latency": seconds}

Images are the BGR frames the Jetson resized to the training size (INTER_AREA);
the server converts them to RGB like convert_to_lerobot.py did.  Each request
runs one policy inference and returns the n_action_steps actions that LeRobot
would play before querying again (policy.select_action semantics).

Only the Mac needs torch/lerobot/cv2.  The Jetson never imports this file.
"""
import argparse
import base64
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

JOINTS = 6


def decode_png(b64):
    import cv2
    import numpy as np
    buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)           # BGR
    if img is None:
        raise ValueError('could not decode image')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class DummyPolicy:
    """Holds the arm where it is.  For testing the Jetson side without LeRobot."""
    cameras = ['csi', 'usb']
    n_action_steps = 20
    image_size = (320, 180)

    def act(self, state, images):
        return [list(state) for _ in range(self.n_action_steps)]


class ACTRunner:
    """Loads a LeRobot checkpoint folder (the `pretrained_model` directory)."""

    def __init__(self, checkpoint, device=None, n_action_steps=None):
        import torch
        self.torch = torch
        if device is None:
            device = ('cuda' if torch.cuda.is_available() else
                      'mps' if torch.backends.mps.is_available() else 'cpu')
        self.device = device
        try:
            from lerobot.policies.act.modeling_act import ACTPolicy
            from lerobot.policies.factory import make_pre_post_processors
            from lerobot.configs.policies import PreTrainedConfig
        except ImportError as e:                         # older LeRobot layout
            raise SystemExit(f'Could not import LeRobot ACT ({e}).  Run this in the conda '
                             'env where `lerobot[training,dataset]` is installed.')
        cfg = PreTrainedConfig.from_pretrained(checkpoint)
        cfg.device = device                              # the checkpoint says "cuda"
        self.policy = ACTPolicy.from_pretrained(checkpoint, config=cfg)
        self.policy.to(device).eval()
        try:
            self.pre, self.post = make_pre_post_processors(
                self.policy.config, pretrained_path=checkpoint,
                preprocessor_overrides={'device_processor': {'device': device}})
        except TypeError:
            self.pre, self.post = make_pre_post_processors(
                self.policy.config, pretrained_path=checkpoint)
        c = self.policy.config
        if n_action_steps:                 # replan more often than the training default
            if not 1 <= n_action_steps <= c.chunk_size:
                raise SystemExit(f'--n-action-steps must be 1..{c.chunk_size}')
            c.n_action_steps = n_action_steps
        self.n_action_steps = int(c.n_action_steps)
        self.image_keys = [k for k in c.input_features if k.startswith('observation.images.')]
        self.cameras = [k.rsplit('.', 1)[1] for k in self.image_keys]
        shape = c.input_features[self.image_keys[0]].shape        # (C, H, W)
        self.image_size = (int(shape[2]), int(shape[1]))           # (W, H)
        print(f'Loaded {checkpoint} on {device}: cameras={self.cameras} '
              f'image_size={self.image_size} chunk={c.chunk_size} '
              f'n_action_steps={self.n_action_steps}')

    def act(self, state, images):
        torch = self.torch
        missing = [c for c in self.cameras if c not in images]
        if missing:
            raise ValueError(f'missing camera images: {missing} (model wants {self.cameras})')
        batch = {'observation.state': torch.tensor(state, dtype=torch.float32).unsqueeze(0)}
        for cam, key in zip(self.cameras, self.image_keys):
            img = torch.from_numpy(images[cam]).permute(2, 0, 1).float() / 255.0   # CHW 0..1
            batch[key] = img.unsqueeze(0)
        with torch.inference_mode():
            self.policy.reset()                       # fresh chunk for this observation
            batch = self.pre(batch)
            out = []
            for _ in range(self.n_action_steps):      # first call infers, the rest pop the queue
                a = self.policy.select_action(batch)
                a = self.post(a)
                out.append([float(x) for x in a.reshape(-1).cpu().tolist()])
        return out


class Handler(BaseHTTPRequestHandler):
    runner = None
    lock = threading.Lock()

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != '/health':
            return self._send(404, {'error': 'not found'})
        r = self.runner
        self._send(200, {'ok': True, 'cameras': r.cameras,
                         'n_action_steps': r.n_action_steps,
                         'image_size': list(r.image_size)})

    def do_POST(self):
        if self.path != '/act':
            return self._send(404, {'error': 'not found'})
        try:
            n = int(self.headers.get('Content-Length', 0))
            req = json.loads(self.rfile.read(n))
            state = [float(x) for x in req['state']]
            if len(state) != JOINTS:
                raise ValueError(f'state must have {JOINTS} values, got {len(state)}')
            images = {k: decode_png(v) for k, v in req['images'].items()}
            t0 = time.monotonic()
            with self.lock:
                actions = self.runner.act(state, images)
            dt = time.monotonic() - t0
            print(f'/act state={[round(s) for s in state]} -> {len(actions)} actions '
                  f'(first {[round(a, 1) for a in actions[0]]}) in {dt * 1000:.0f} ms')
            self._send(200, {'actions': actions, 'latency': dt})
        except Exception as e:                           # report to the client, keep serving
            print(f'/act failed: {e!r}')
            self._send(400, {'error': str(e)})

    def log_message(self, *a):
        pass


def make_server(runner, host='0.0.0.0', port=8000):
    handler = type('H', (Handler,), {'runner': runner})
    return ThreadingHTTPServer((host, port), handler)


def selftest(runner):
    import numpy as np
    w, h = runner.image_size
    rng = np.random.default_rng(0)
    imgs = {c: rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for c in runner.cameras}
    state = [71, 90, 40, 80, 30, 1]
    for i in range(4):
        t0 = time.monotonic()
        acts = runner.act(state, imgs)
        print(f'forward pass {i}: {(time.monotonic() - t0) * 1000:.0f} ms '
              f'(first is slower: warm-up)  first action {[round(a, 1) for a in acts[0]]}')
    print('Selftest OK.  The numbers are meaningless (random images); only the time matters.')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', help='the pretrained_model folder of a checkpoint')
    p.add_argument('--device', choices=['cpu', 'mps', 'cuda'], help='default: best available')
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--n-action-steps', type=int, metavar='N',
                   help='actions played per query (1..chunk size; the checkpoint was trained '
                        'with 20).  Smaller = replans more often, reacts faster')
    p.add_argument('--selftest', action='store_true')
    p.add_argument('--dummy', action='store_true', help='hold still; no LeRobot needed')
    args = p.parse_args(argv)
    if args.dummy:
        runner = DummyPolicy()
    elif args.checkpoint:
        runner = ACTRunner(args.checkpoint, args.device, args.n_action_steps)
    else:
        p.error('give --checkpoint (or --dummy)')
    if args.selftest:
        selftest(runner)
        return 0
    server = make_server(runner, args.host, args.port)
    print(f'Serving on {args.host}:{args.port} (Ctrl-C to stop)')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
