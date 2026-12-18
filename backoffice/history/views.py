from rest_framework import viewsets

from .models import Exchange
from .serializers import ExchangeSerializer


class ExchangeViewSet(viewsets.ModelViewSet):
    """List the exchanges, save a new one, change its feedback. Nothing is deleted here."""

    queryset = Exchange.objects.all()
    serializer_class = ExchangeSerializer
    http_method_names = ["get", "post", "patch"]
