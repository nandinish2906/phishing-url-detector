

from django.shortcuts import render
from django.views.decorators.http import require_http_methods
from django.db.models import Avg, Count, Q

from .models import URLScan
from .ml_service import predict_url


@require_http_methods(["GET", "POST"])
def home(request):

    result = None
    error = None

    if request.method == "POST":

        submitted_url = request.POST.get("url", "").strip()

        if not submitted_url:
            error = "Please enter a URL."

        else:
            try:
                # Run static URL analysis and ML prediction
                prediction_result = predict_url(submitted_url)

                # Save scan result in the database
                scan = URLScan.objects.create(
                    submitted_url=submitted_url,
                    prediction=prediction_result["prediction"],
                    risk_score=prediction_result["risk_score"],
                    threshold=prediction_result["threshold"],
                    features=prediction_result["features"]
                )

                result = {
                    "url": scan.submitted_url,
                    "prediction": scan.prediction,
                    "risk_score": scan.risk_score,
                    "features": scan.features,
                }

            except ValueError as exception:
                error = str(exception)

    # Calculate analytics using all recorded scan events
    analytics = URLScan.objects.aggregate(
        total_scans=Count("id"),
        phishing_scans=Count(
            "id",
            filter=Q(prediction="Phishing")
        ),
        legitimate_scans=Count(
            "id",
            filter=Q(prediction="Legitimate")
        ),
        average_risk_score=Avg("risk_score")
    )

    # Show zero instead of None when there are no scans
    if analytics["average_risk_score"] is None:
        analytics["average_risk_score"] = 0

    # Get the five most recent scan events
    recent_scans = URLScan.objects.all()[:5]

    return render(
        request,
        "scanner/home.html",
        {
            "result": result,
            "error": error,
            "analytics": analytics,
            "recent_scans": recent_scans,
        }
    )


def scan_history(request):
    scans = URLScan.objects.all()[:50]

    return render(
        request,
        "scanner/history.html",
        {
            "scans": scans,
        }
    )
