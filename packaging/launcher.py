"""Entry point for the packaged FlyScope executable (see docs/PACKAGING.md).

Normal start runs the local web app with the bundled suite models. When the
packaged executable is started with --flyscope-worker (the app spawns it
for model inference), it runs the inference worker loop instead.
"""

import os
import sys


def bundle_root():
    if getattr(sys, "frozen", False):
        return sys._MEIPASS
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    args = sys.argv[1:]
    if args and args[0] == "--flyscope-worker":
        from tools.suite_worker import main as worker_main

        worker_main(args[1:])
        return
    root = bundle_root()
    models_dir = os.path.join(root, "models")
    if os.path.isdir(models_dir):
        os.environ.setdefault("FLYSCOPE_SUITE_MODELS_DIR", models_dir)
    torch_home = os.path.join(root, "torch_home")
    if os.path.isdir(os.path.join(torch_home, "hub")):
        # Bundled torch hub cache keeps DINOv2 fully offline.
        os.environ.setdefault("TORCH_HOME", torch_home)
    from flyscope.web import app

    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    main()
