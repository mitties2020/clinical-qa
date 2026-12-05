"""Private CPD portfolio editor and code-gated, read-only visitor view."""
import json
import os
import re
import secrets
import shutil
import threading
import time
from datetime import datetime, timezone
from functools import wraps

from flask import Blueprint, current_app, jsonify, redirect, render_template, request, send_file, session, url_for

bp = Blueprint("cpd_portfolio", __name__)
ID_RE = re.compile(r"^[a-f0-9]{32}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MAX_FILE_BYTES = int(os.getenv("CPD_MAX_FILE_MB") or "50") * 1024 * 1024
CSRF_HEADER = "X-Cpd-Portfolio"
INSECURE_SECRET = "dev-insecure-change-me"
_lock = threading.Lock()
_failed_attempts = {}
_attempt_lock = threading.Lock()


def _storage():
    if current_app.secret_key == INSECURE_SECRET:
        return None, "Portfolio storage is unavailable until the server secret is configured."
    root = (os.getenv("CERT_STORAGE_DIR") or "").strip()
    if not root and os.path.ismount("/var/data"):
        root = "/var/data/vivid-education"
    if not root:
        return None, "Portfolio storage is not configured on the server yet."
    try:
        os.makedirs(os.path.join(root, "files"), exist_ok=True)
        probe = os.path.join(root, ".cpd-write-test")
        with open(probe, "w", encoding="utf-8") as fh:
            fh.write("ok")
        os.remove(probe)
    except OSError:
        return None, "Portfolio storage folder is not writable."
    return root, None


def _index_file(root):
    return os.path.join(root, "cpd-portfolio.json")


def _read(root):
    try:
        with open(_index_file(root), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("activities"), list):
            if not isinstance(data.get("portfolio"), dict):
                data["portfolio"] = {}
            return data
    except (OSError, ValueError):
        pass
    return {"activities": [], "portfolio": {"name": "", "period": "2026", "activity_ids": [], "certificate_ids": []}}


def _write(root, data):
    path = _index_file(root)
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(temp, path)


def _certificates(root):
    try:
        with open(os.path.join(root, "index.json"), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data.get("certificates", []) if isinstance(data, dict) else []
    except (OSError, ValueError):
        return []


def _clean(value, limit=1000):
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", str(value or "")).strip()[:limit]


def _activity(body, current=None):
    item = dict(current or {})
    title = _clean(body.get("title", item.get("title")), 200)
    if not title:
        raise ValueError("Activity title is required.")
    date = _clean(body.get("date", item.get("date")), 10)
    if date and not DATE_RE.fullmatch(date):
        raise ValueError("Enter a valid activity date.")
    try:
        hours = float(body.get("hours", item.get("hours", 0)))
    except (TypeError, ValueError):
        raise ValueError("Enter the activity hours as a number.")
    if hours < 0 or hours > 1000:
        raise ValueError("Activity hours must be between 0 and 1000.")
    requirements = body.get("requirements", item.get("requirements", []))
    if not isinstance(requirements, list):
        requirements = []
    valid_requirements = {"Culturally Safe Practice", "Addressing Health Inequities", "Professionalism", "Ethical Practice"}
    return {
        **item,
        "title": title,
        "date": date,
        "hours": round(hours, 2),
        "activity_type": _clean(body.get("activity_type", item.get("activity_type")), 80),
        "category": _clean(body.get("category", item.get("category")), 100),
        "description": _clean(body.get("description", item.get("description")), 2000),
        "learning": _clean(body.get("learning", item.get("learning")), 3000),
        "requirements": [x for x in requirements if isinstance(x, str) and x in valid_requirements],
    }


def _activity_by_id(data, activity_id):
    return next((item for item in data["activities"] if item.get("id") == activity_id), None)


def _file_path(root, file_id):
    return os.path.join(root, "files", file_id)


def _is_viewer():
    unlocked = session.get("cpd_portfolio_unlocked") is True
    started = float(session.get("cpd_portfolio_unlocked_at") or 0)
    if unlocked and time.time() - started < 3600:
        return True
    session.pop("cpd_portfolio_unlocked", None)
    session.pop("cpd_portfolio_unlocked_at", None)
    return False


def _manager_required(f):
    @wraps(f)
    def wrapped(*args, **kwargs):
        if session.get("authenticated") is not True:
            if request.path.startswith("/api/"):
                return jsonify({"ok": False, "error": "Unauthorized"}), 401
            return redirect(url_for("login"))
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get(CSRF_HEADER) != "1":
            return jsonify({"ok": False, "error": "Missing request header"}), 403
        return f(*args, **kwargs)
    return wrapped


def _available_file_ids(root, portfolio, data):
    allowed = set()
    selected_activity_ids = set(portfolio.get("activity_ids", []))
    selected_cert_ids = set(portfolio.get("certificate_ids", []))
    for activity in data.get("activities", []):
        if activity.get("id") in selected_activity_ids:
            allowed.update(f.get("id") for f in activity.get("files", []))
    for cert in _certificates(root):
        if cert.get("id") in selected_cert_ids:
            allowed.update(f.get("id") for f in cert.get("files", []))
    return {x for x in allowed if ID_RE.fullmatch(str(x))}


def _public_data(root):
    data = _read(root)
    config = data.get("portfolio", {})
    activity_ids = {x for x in config.get("activity_ids", []) if isinstance(x, str)}
    certificate_ids = {x for x in config.get("certificate_ids", []) if isinstance(x, str)}
    activities = [dict(x) for x in data["activities"] if x.get("id") in activity_ids]
    certificates = []
    for cert in _certificates(root):
        if cert.get("id") in certificate_ids:
            certificates.append({k: cert.get(k) for k in ("id", "name", "date", "provider", "files")})
    return {
        "name": _clean(config.get("name") or "CPD portfolio", 120),
        "period": _clean(config.get("period") or "2026", 40),
        "activities": activities,
        "certificates": certificates,
        "generated": datetime.now(timezone.utc).strftime("%d %B %Y"),
        "storage_error": None,
    }


@bp.after_request
def _private_responses(response):
    if request.path.startswith("/api/cpd-portfolio") or request.path.startswith("/mycpdportfolio"):
        response.headers["Cache-Control"] = "private, no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@bp.get("/cpd-portfolio/manage")
@_manager_required
def manage_page():
    root, reason = _storage()
    return render_template("cpd-portfolio-manage.html", storage_error=reason if not root else None)


@bp.get("/cpd-portfolio/preview")
@_manager_required
def preview_page():
    root, reason = _storage()
    data = _public_data(root) if root else {"name": "CPD portfolio", "period": "2026", "activities": [], "certificates": [], "generated": "", "storage_error": reason}
    return render_template("cpd-portfolio-view.html", portfolio=data, preview=True)


@bp.get("/mycpdportfolio")
def visitor_page():
    if _is_viewer():
        root, reason = _storage()
        data = _public_data(root) if root else {"name": "CPD portfolio", "period": "2026", "activities": [], "certificates": [], "generated": "", "storage_error": reason}
        return render_template("cpd-portfolio-view.html", portfolio=data, preview=False)
    return render_template("login.html", cpd_access=True)


@bp.post("/api/cpd-portfolio/unlock")
def visitor_unlock():
    if request.headers.get(CSRF_HEADER) != "1":
        return jsonify({"ok": False, "error": "Could not verify the access request."}), 403
    configured_code = (os.getenv("CPD_PORTFOLIO_ACCESS_CODE") or "").strip()
    if not configured_code:
        return jsonify({"ok": False, "error": "Portfolio access is not configured yet."}), 503
    ip = request.remote_addr or "unknown"
    now = time.time()
    with _attempt_lock:
        attempts = [t for t in _failed_attempts.get(ip, []) if now - t < 900]
        if len(attempts) >= 6:
            _failed_attempts[ip] = attempts
            return jsonify({"ok": False, "error": "Too many attempts. Please try again later."}), 429
    code = str((request.get_json(silent=True) or {}).get("code") or "").strip()
    import hmac
    if not hmac.compare_digest(code, configured_code):
        attempts.append(now)
        with _attempt_lock:
            _failed_attempts[ip] = attempts
        return jsonify({"ok": False, "error": "That access code was not recognised."}), 401
    with _attempt_lock:
        _failed_attempts.pop(ip, None)
    session["cpd_portfolio_unlocked"] = True
    session["cpd_portfolio_unlocked_at"] = now
    return jsonify({"ok": True})


@bp.post("/api/cpd-portfolio/lock")
def visitor_lock():
    if request.headers.get(CSRF_HEADER) != "1":
        return jsonify({"ok": False}), 403
    session.pop("cpd_portfolio_unlocked", None)
    session.pop("cpd_portfolio_unlocked_at", None)
    return jsonify({"ok": True})


@bp.get("/api/cpd-portfolio/admin")
@_manager_required
def admin_data():
    root, reason = _storage()
    if not root:
        return jsonify({"ok": True, "enabled": False, "reason": reason, "activities": [], "certificates": [], "portfolio": {}})
    with _lock:
        data = _read(root)
        certs = _certificates(root)
    return jsonify({"ok": True, "enabled": True, "activities": data["activities"], "certificates": certs, "portfolio": data["portfolio"]})


@bp.post("/api/cpd-portfolio/activities")
@_manager_required
def create_activity():
    root, reason = _storage()
    if not root:
        return jsonify({"ok": False, "error": reason}), 503
    try:
        item = _activity(request.get_json(silent=True) or {})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    item.update({"id": secrets.token_hex(16), "files": [], "created": datetime.now(timezone.utc).isoformat()})
    with _lock:
        data = _read(root)
        data["activities"].append(item)
        _write(root, data)
    return jsonify({"ok": True, "activity": item}), 201


@bp.patch("/api/cpd-portfolio/activities/<activity_id>")
@_manager_required
def update_activity(activity_id):
    if not ID_RE.fullmatch(activity_id):
        return jsonify({"ok": False, "error": "Activity not found."}), 404
    root, reason = _storage()
    if not root:
        return jsonify({"ok": False, "error": reason}), 503
    with _lock:
        data = _read(root)
        item = _activity_by_id(data, activity_id)
        if not item:
            return jsonify({"ok": False, "error": "Activity not found."}), 404
        try:
            updated = _activity(request.get_json(silent=True) or {}, item)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        item.update(updated)
        _write(root, data)
    return jsonify({"ok": True, "activity": item})


@bp.delete("/api/cpd-portfolio/activities/<activity_id>")
@_manager_required
def delete_activity(activity_id):
    if not ID_RE.fullmatch(activity_id):
        return jsonify({"ok": False, "error": "Activity not found."}), 404
    root, reason = _storage()
    if not root:
        return jsonify({"ok": False, "error": reason}), 503
    with _lock:
        data = _read(root)
        item = _activity_by_id(data, activity_id)
        if not item:
            return jsonify({"ok": False, "error": "Activity not found."}), 404
        data["activities"].remove(item)
        data["portfolio"]["activity_ids"] = [x for x in data["portfolio"].get("activity_ids", []) if x != activity_id]
        _write(root, data)
    for entry in item.get("files", []):
        if ID_RE.fullmatch(str(entry.get("id", ""))):
            try:
                os.remove(_file_path(root, entry["id"]))
            except OSError:
                pass
    return jsonify({"ok": True})


@bp.post("/api/cpd-portfolio/activities/<activity_id>/files")
@_manager_required
def upload_activity_file(activity_id):
    if not ID_RE.fullmatch(activity_id):
        return jsonify({"ok": False, "error": "Activity not found."}), 404
    root, reason = _storage()
    if not root:
        return jsonify({"ok": False, "error": reason}), 503
    request.max_content_length = MAX_FILE_BYTES + 1024 * 1024
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return jsonify({"ok": False, "error": "Choose a file first."}), 400
    with _lock:
        if not _activity_by_id(_read(root), activity_id):
            return jsonify({"ok": False, "error": "Activity not found."}), 404
    if (request.content_length or 0) + 50 * 1024 * 1024 > shutil.disk_usage(root).free:
        return jsonify({"ok": False, "error": "Server storage is full."}), 507
    file_id = secrets.token_hex(16)
    dest = _file_path(root, file_id)
    temp = dest + ".part"
    size = 0
    try:
        with open(temp, "wb") as out:
            while True:
                chunk = upload.stream.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_FILE_BYTES:
                    raise ValueError("File is over the size limit.")
                out.write(chunk)
        os.replace(temp, dest)
    except ValueError as exc:
        try: os.remove(temp)
        except OSError: pass
        return jsonify({"ok": False, "error": str(exc)}), 413
    except OSError:
        try: os.remove(temp)
        except OSError: pass
        return jsonify({"ok": False, "error": "Could not save the file."}), 500
    name = os.path.basename(upload.filename.replace("\\", "/"))[:180] or "evidence"
    meta = {"id": file_id, "name": name, "type": (upload.mimetype or "application/octet-stream")[:100].lower(), "size": size}
    with _lock:
        data = _read(root)
        item = _activity_by_id(data, activity_id)
        if not item:
            try: os.remove(dest)
            except OSError: pass
            return jsonify({"ok": False, "error": "Activity not found."}), 404
        item.setdefault("files", []).append(meta)
        _write(root, data)
    return jsonify({"ok": True, "file": meta}), 201


@bp.delete("/api/cpd-portfolio/activities/<activity_id>/files/<file_id>")
@_manager_required
def delete_activity_file(activity_id, file_id):
    if not (ID_RE.fullmatch(activity_id) and ID_RE.fullmatch(file_id)):
        return jsonify({"ok": False, "error": "File not found."}), 404
    root, reason = _storage()
    if not root:
        return jsonify({"ok": False, "error": reason}), 503
    with _lock:
        data = _read(root)
        item = _activity_by_id(data, activity_id)
        if not item or not any(f.get("id") == file_id for f in item.get("files", [])):
            return jsonify({"ok": False, "error": "File not found."}), 404
        item["files"] = [f for f in item["files"] if f.get("id") != file_id]
        _write(root, data)
    try: os.remove(_file_path(root, file_id))
    except OSError: pass
    return jsonify({"ok": True})


@bp.put("/api/cpd-portfolio/portfolio")
@_manager_required
def save_portfolio():
    root, reason = _storage()
    if not root:
        return jsonify({"ok": False, "error": reason}), 503
    body = request.get_json(silent=True) or {}
    with _lock:
        data = _read(root)
        valid_activities = {x.get("id") for x in data["activities"]}
        valid_certs = {x.get("id") for x in _certificates(root)}
        activity_ids = body.get("activity_ids") if isinstance(body.get("activity_ids"), list) else []
        certificate_ids = body.get("certificate_ids") if isinstance(body.get("certificate_ids"), list) else []
        data["portfolio"] = {
            "name": _clean(body.get("name") or "CPD portfolio", 120),
            "period": _clean(body.get("period") or "2026", 40),
            "activity_ids": [x for x in activity_ids if isinstance(x, str) and x in valid_activities],
            "certificate_ids": [x for x in certificate_ids if isinstance(x, str) and x in valid_certs],
            "updated": datetime.now(timezone.utc).isoformat(),
        }
        _write(root, data)
    return jsonify({"ok": True, "portfolio": data["portfolio"]})


@bp.get("/api/cpd-portfolio/public/files/<file_id>")
def public_file(file_id):
    if not _is_viewer() or not ID_RE.fullmatch(file_id):
        return jsonify({"ok": False, "error": "Not found."}), 404
    root, _ = _storage()
    if not root:
        return jsonify({"ok": False, "error": "Not found."}), 404
    with _lock:
        data = _read(root)
        config = data.get("portfolio", {})
        allowed = _available_file_ids(root, config, data)
        meta = next((f for activity in data["activities"] for f in activity.get("files", []) if f.get("id") == file_id), None)
        if not meta:
            meta = next((f for cert in _certificates(root) for f in cert.get("files", []) if f.get("id") == file_id), None)
    path = _file_path(root, file_id)
    if file_id not in allowed or not meta or not os.path.isfile(path):
        return jsonify({"ok": False, "error": "Not found."}), 404
    mime = (meta.get("type") or "application/octet-stream").lower()
    inline = mime in {"application/pdf", "image/png", "image/jpeg", "image/webp"} and request.args.get("download") != "1"
    response = send_file(path, mimetype=mime if inline else "application/octet-stream", as_attachment=not inline, download_name=meta.get("name") or "evidence", max_age=0)
    response.headers["Cache-Control"] = "private, no-store"
    if mime != "application/pdf":
        response.headers["Content-Security-Policy"] = "default-src 'none'; img-src 'self'; sandbox"
    return response

