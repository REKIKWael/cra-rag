from django.contrib import admin

from .models import Exchange


@admin.register(Exchange)
class ExchangeAdmin(admin.ModelAdmin):
    list_display = ("question", "lang", "refusal", "feedback", "created_at")
    list_filter = ("lang", "refusal", "feedback")
    search_fields = ("question", "answer")
