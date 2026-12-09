# Weather-Cancellation Analyzer

1. What it does: Fetches daily rain and maximum temperature from the Open-Meteo ERA5 API for Goa and Manali, joins the weather data to 2024 hotel check-ins, and analyzes whether heavy-rain or extreme-temperature days are associated with higher cancellation/no-show rates. It also examines the financial value associated with different weather conditions.

2. How to run: `pip install pandas requests matplotlib`, then `python weather_cancellation.py --csv hotel_bookings.csv` (`--demo` uses synthetic weather for offline testing only).

3. What you see: A plain-English verdict and summary table print in the terminal, including cancellation/no-show rates and financial comparisons. A simple chart window opens to compare weather conditions overall and by city; add `--save` to save the chart or `--no-show` to skip the window. Generated output files can be kept in the `output` folder.

4. Design decision: Only 2 API calls are made (one per city for the required date range), and weather data is cached and joined using city plus local check-in date. Rainfall can vary by month, so the analysis also compares days within the same month to help account for seasonality. Only `Completed` bookings count as realized revenue; cancelled and no-show amounts represent hypothetical booking value, not actual revenue.

5. Limitation: There is no cancellation timestamp, so a guest may cancel long before the check-in weather is known. The analysis shows an association between check-in-day weather and booking outcomes, not proof of cause. Other factors, such as booking lead time, booking channel, and seasonality, may also influence cancellations. ERA5 has an approximate 25 km grid resolution and may smooth local weather extremes.

6. Thresholds: Heavy rain = 15.6 mm or more (`--rain-mm`); extreme temperature = a city's hottest or coldest 10% of days (`--extreme-pct`).