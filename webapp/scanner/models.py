
from django.db import models


class URLScan(models.Model):

    PREDICTION_CHOICES = [
        ("Phishing", "Phishing"),
        ("Legitimate", "Legitimate"),
    ]

    # URL submitted by the user
    submitted_url = models.URLField(max_length=2048)

    # Machine learning prediction
    prediction = models.CharField(
        max_length=20,
        choices=PREDICTION_CHOICES
    )

    # Estimated phishing probability (0 to 100)
    risk_score = models.DecimalField(
        max_digits=5,
        decimal_places=2
    )

    # Classification threshold used by the model
    threshold = models.DecimalField(
        max_digits=4,
        decimal_places=2
    )

    # Extracted URL features
    features = models.JSONField(default=dict)

    # Automatically record scan date and time
    scanned_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-scanned_at"]

    def __str__(self):
        return f"{self.submitted_url} - {self.prediction}"
