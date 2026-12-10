from django.urls import path
from . import views

urlpatterns = [path("", views.home, name="home"), path("api/detect/", views.detect, name="detect")]

urlpatterns.append(path("api/validate/", views.validate_dataset, name="validate_dataset"))
