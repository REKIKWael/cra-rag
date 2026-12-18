from django.contrib import admin
from django.urls import include, path
from history.views import ExchangeViewSet
from rest_framework.routers import DefaultRouter

router = DefaultRouter()
router.register("exchanges", ExchangeViewSet)

urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/", include(router.urls)),
]
