
from django.shortcuts import render
from django.views.decorators.http import require_http_methods
from django.db.models import Avg, Count, Q

from .models import URLScan

from url_analyzer.feature_extractor_v2 import extract_url_features_v2
from url_analyzer.indicator_engine import analyze_url_indicators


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
                # Step 1: Extract structural URL features.
                features = extract_url_features_v2(submitted_url)

                # Step 2: Analyze features using static indicator rules.
                report = analyze_url_indicators(features)

                # Step 3: Save the scan.
                scan = URLScan.objects.create(
                    submitted_url=submitted_url,
                    indicator_score=report["score"],
                    indicator_max_score=report["max_score"],
                    indicator_category=report["category"],
                    indicators=report["indicators"],
                    features=features,
                )

                result = {
                    "url": scan.submitted_url,
                    "indicator_score": report["score"],
                    "max_score": report["max_score"],
                    "indicator_category": report["category"],
                    "indicators": report["indicators"],
                    "disclaimer": report["disclaimer"],
                    "features": features,
                }

            except ValueError as exception:
                error = str(exception)

       # Count all scan events, including historical ML records.
    # Current indicator scoring version has a maximum score of 50.
    analytics = URLScan.objects.aggregate(
        total_scans=Count("id"),

        indicator_scans=Count(
            "id",
            filter=Q(indicator_max_score=50),
        ),

        # Average only scans using the current scoring version.
        average_indicator_score=Avg(
            "indicator_score",
            filter=Q(indicator_max_score=50),
        ),

        no_indicator_scans=Count(
            "id",
            filter=Q(
                indicator_max_score=50,
                indicator_category=
                "No configured structural warning indicators found"
            ),
        ),

        limited_indicator_scans=Count(
            "id",
            filter=Q(
                indicator_max_score=50,
                indicator_category=
                "Limited structural warning indicators found"
            ),
        ),

        several_indicator_scans=Count(
            "id",
            filter=Q(
                indicator_max_score=50,
                indicator_category=
                "Several structural warning indicators found"
            ),
        ),

        multiple_indicator_scans=Count(
            "id",
            filter=Q(
                indicator_max_score=50,
                indicator_category=
                "Multiple structural warning indicators found"
            ),
        ),
    )
    if analytics["average_indicator_score"] is None:
        analytics["average_indicator_score"] = 0

    recent_scans = URLScan.objects.all()[:5]

    return render(
        request,
        "scanner/home.html",
        {
            "result": result,
            "error": error,
            "analytics": analytics,
            "recent_scans": recent_scans,
        },
    )


def scan_history(request):
    scans = URLScan.objects.all()[:50]

    return render(
        request,
        "scanner/history.html",
        {"scans": scans},
    )