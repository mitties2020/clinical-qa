"""
Education tab: lecture videos and posters hosted with the app.

Files live in media/education/ (outside /static, so nginx never serves them publicly)
and are streamed only to signed-in users. send_file(conditional=True) answers HTTP
Range requests, so the browser can seek and change playback speed without
downloading the whole file first.
"""
import os
import re

from flask import Blueprint, abort, send_from_directory, session

bp = Blueprint("education_media", __name__, url_prefix="/api/education/media")

MEDIA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "media", "education")
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,80}\.(mp4|jpg)$")


@bp.route("/<name>", methods=["GET", "HEAD"])
def media_file(name):
    if session.get("authenticated") is not True:
        abort(401)
    if not NAME_RE.match(name) or not os.path.isfile(os.path.join(MEDIA_DIR, name)):
        abort(404)
    response = send_from_directory(MEDIA_DIR, name, conditional=True, max_age=7 * 24 * 3600)
    response.headers["Cache-Control"] = "private, max-age=604800"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response
