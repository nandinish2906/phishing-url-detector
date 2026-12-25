

from django.db import models


class URLScan(models.Model):

    # Existing fields retained for historical ML scan records
    PREDICTION_CHOICES = [
        ("Phishing", "Phishing"),
        ("Legitimate", "Legitimate"),
    ]

    submitted_url = models.URLField(max_length=2048)

    prediction = models.CharField(
        max_length=20,
        choices=PREDICTION_CHOICES,
        null=True,
        blank=True,
    )

    risk_score = models.DecimalField(
        max_digits=5,
        decimal_places=2,
        null=True,
        blank=True,
    )

    threshold = models.DecimalField(
        max_digits=4,
        decimal_places=2,
        null=True,
        blank=True,
    )

    # New explainable indicator engine fields
    indicator_score = models.PositiveSmallIntegerField(
        null=True,
        blank=True,
    )
    indicator_max_score = models.PositiveSmallIntegerField(
        null=True,
        blank=True,
    )

    indicator_category = models.CharField(
        max_length=100,
        blank=True,
        default="",
    )

    indicators = models.JSONField(default=list)

    # Extracted URL features
    features = models.JSONField(default=dict)

    # Automatically record scan date and time
    scanned_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-scanned_at"]

    def __str__(self):
        return f"{self.submitted_url} - {self.indicator_category or self.prediction or 'Unclassified'}"
