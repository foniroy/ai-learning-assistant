from flask import Blueprint, render_template

pages_bp = Blueprint("pages", __name__)


@pages_bp.route("/")
def index():
    """Render the main AI Learning Assistant single-page workspace."""
    return render_template("index.html")
