"""Entry point. Dev: `python app.py`. Production: `gunicorn app:app` (see Dockerfile)."""

import os

from dotenv import load_dotenv

load_dotenv()

from lms import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    # threaded: focus frames and chat requests shouldn't queue behind each other.
    # use_reloader=False: a reload mid-request was seen corrupting native detector state.
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG") == "1",
        threaded=True,
        use_reloader=False,
    )
