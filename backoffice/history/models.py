from django.db import models


class Exchange(models.Model):
    """One question asked to cra-rag, with the answer it got."""

    class Feedback(models.TextChoices):
        NONE = "", "Pas d'avis"
        GOOD = "good", "Bonne réponse"
        BAD = "bad", "Mauvaise réponse"

    question = models.TextField()
    answer = models.TextField()
    lang = models.CharField(max_length=5)
    method = models.CharField(max_length=20)
    chat_model = models.CharField(max_length=100)
    refusal = models.BooleanField(default=False)
    citations = models.JSONField(default=list, blank=True)  # ids such as "cra:art_14"
    seconds = models.FloatField(default=0)
    feedback = models.CharField(max_length=4, choices=Feedback.choices, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]  # newest first

    def __str__(self):
        return self.question[:80]
