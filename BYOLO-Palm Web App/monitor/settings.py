import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY") or secrets.token_urlsafe(48)
DEBUG = os.environ.get("PALM_DEBUG", "1") == "1"
ALLOWED_HOSTS = [value.strip() for value in os.environ.get(
    "PALM_ALLOWED_HOSTS", "localhost,127.0.0.1,[::1]"
).split(",") if value.strip()]
INSTALLED_APPS = ["django.contrib.staticfiles", "monitor"]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]
ROOT_URLCONF = "monitor.urls"
WSGI_APPLICATION = "monitor.wsgi.application"
TEMPLATES = [{"BACKEND": "django.template.backends.django.DjangoTemplates",
              "DIRS": [BASE_DIR / "templates"], "APP_DIRS": True}]
STATIC_URL = "/static/"
STATICFILES_DIRS = [BASE_DIR / "static"]
STATIC_ROOT = BASE_DIR / "collected_static"
# Stream larger uploads to a temporary file. Inference and exports are ephemeral.
FILE_UPLOAD_MAX_MEMORY_SIZE = 2 * 1024 * 1024
DATA_UPLOAD_MAX_NUMBER_FILES = 2
DATA_UPLOAD_MAX_NUMBER_FIELDS = 8
MODEL_PATH = Path(os.environ.get("PALM_WEIGHTS", BASE_DIR / "weights" / "best.pt")).expanduser()
MODEL_DEVICE = os.environ.get("PALM_DEVICE", "cpu")
